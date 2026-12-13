#!/usr/bin/env Rscript
# Cross-verify clinical-metareg against R 4.6.1 metafor::rma.
#
# For every case in tests/r_verify_cases.tsv we recompute tau^2, coefficients,
# Knapp-Hartung standard errors, Q_M, Q_E and R^2 with metafor (tight
# convergence, threshold = 1e-12) and compare them to the values produced by the
# Python package, asserting an absolute difference <= 1e-8.
#
# REML is additionally checked against an exact base-R optimisation of the
# restricted log-likelihood, because metafor's *default* convergence threshold
# stops slightly short of the exact optimum (tight convergence matches it).

suppressMessages(library(metafor))

TOL <- 1e-8

script_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
if (length(script_arg) == 1) {
  root <- dirname(dirname(normalizePath(sub("^--file=", "", script_arg))))
} else {
  root <- normalizePath(getwd())
}

data_dir <- file.path(root, "tests", "data")
cases_file <- file.path(root, "tests", "r_verify_cases.tsv")
emit_file <- file.path(root, "tests", "_emit_python.py")

manifest <- read.delim(
  cases_file, sep = "\t", stringsAsFactors = FALSE,
  comment.char = "", check.names = FALSE, fileEncoding = "UTF-8-BOM"
)
names(manifest) <- sub("^\ufeff", "", names(manifest))

# ---- Python values -------------------------------------------------------
py <- Sys.getenv("PYTHON", "python3")
py_out <- suppressWarnings(system2(py, shQuote(emit_file), stdout = TRUE, stderr = TRUE))
status <- attr(py_out, "status")
if (!is.null(status) && status != 0) {
  cat("Python emitter failed:\n", paste(py_out, collapse = "\n"), "\n")
  quit(status = 1)
}

lookup <- new.env(parent = emptyenv())
for (ln in py_out) {
  parts <- strsplit(ln, "\t", fixed = TRUE)[[1]]
  if (length(parts) != 4) next
  key <- paste(parts[1], parts[2], parts[3], sep = "\r")
  assign(key, suppressWarnings(as.numeric(parts[4])), envir = lookup)
}
get_py <- function(cid, q, i) {
  key <- paste(cid, q, i, sep = "\r")
  if (!exists(key, envir = lookup, inherits = FALSE)) return(NA_real_)
  get(key, envir = lookup)
}

# ---- Exact base-R REML optimum (independent of metafor) ------------------
exact_reml_tau2 <- function(y, X, v) {
  ll <- function(t2) {
    V <- diag(v + t2)
    W <- diag(1 / (v + t2))
    A <- t(X) %*% W %*% X
    P <- W - W %*% X %*% solve(A) %*% t(X) %*% W
    -0.5 * (
      determinant(V, logarithm = TRUE)$modulus +
        determinant(A, logarithm = TRUE)$modulus +
        as.numeric(t(y) %*% P %*% y)
    )
  }
  optimize(function(t2) -ll(t2), c(0, max(1, sum(v))), tol = 1e-14)$minimum
}

# ---- Main loop -----------------------------------------------------------
max_diff <- list(tau2 = 0, beta = 0, se = 0, qe = 0, qm_chi = 0, r2 = 0)
failures <- 0
n_checks <- 0
n_cases <- 0

record <- function(cid, q, i, r_val, py_val) {
  r_val <- as.numeric(r_val)
  py_val <- as.numeric(py_val)
  if (length(r_val) != 1 || length(py_val) > 1) {
    cat(sprintf("  NONSCALAR %s %s[%d]: rlen=%d pylen=%d\n",
                cid, q, i, length(r_val), length(py_val)))
    failures <<- failures + 1
    return(invisible(NULL))
  }
  if (length(py_val) == 0 || is.na(py_val)) {
    cat(sprintf("  MISSING python value: %s %s[%d]\n", cid, q, i))
    failures <<- failures + 1
    return(invisible(NULL))
  }
  d <- abs(r_val - py_val)
  if (is.finite(d) && d > max_diff[[q]]) max_diff[[q]] <<- d
  n_checks <<- n_checks + 1
  if (!is.finite(d) || d > TOL) {
    cat(sprintf("  FAIL %s %s[%d]: R=%.15g PY=%.15g diff=%.3g\n",
                cid, q, i, r_val, py_val, d))
    failures <<- failures + 1
  }
}

for (idx in seq_len(nrow(manifest))) {
  row <- manifest[idx, ]
  file <- row$file
  mods <- row$mods
  method <- row$method
  knha <- row$knha == "knha"
  n_cases <- n_cases + 1

  df <- read.csv(
    file.path(data_dir, file), stringsAsFactors = FALSE,
    check.names = FALSE, fileEncoding = "UTF-8-BOM"
  )
  names(df) <- sub("^\ufeff", "", names(df))
  tokens <- strsplit(mods, ",", fixed = TRUE)[[1]]
  mnames <- sub(":.*$", "", tokens)
  for (nm in mnames) if (is.character(df[[nm]])) df[[nm]] <- factor(df[[nm]])

  fml <- as.formula(paste("yi ~", paste(mnames, collapse = " + ")))
  r <- rma(
    fml, vi, data = df, method = method,
    test = if (knha) "knha" else "z",
    control = list(threshold = 1e-12, maxiter = 1000)
  )

  cid <- paste(file, mods, method, row$knha, sep = "|")

  beta_r <- as.numeric(coef(r))
  se_r <- as.numeric(r$se)
  qm_chi <- if (knha) as.numeric(r$QM) * as.numeric(r$QMdf)[1] else as.numeric(r$QM)
  r2_r <- if (is.null(r$R2)) NA_real_ else as.numeric(r$R2)

  record(cid, "tau2", -1, as.numeric(r$tau2), get_py(cid, "tau2", -1))
  for (i in seq_along(beta_r)) {
    record(cid, "beta", i - 1, beta_r[i], get_py(cid, "beta", i - 1))
  }
  for (i in seq_along(se_r)) {
    record(cid, "se", i - 1, se_r[i], get_py(cid, "se", i - 1))
  }
  record(cid, "qe", -1, as.numeric(r$QE), get_py(cid, "qe", -1))
  record(cid, "qm_chi", -1, qm_chi, get_py(cid, "qm_chi", -1))
  if (!is.na(r2_r)) record(cid, "r2", -1, r2_r, get_py(cid, "r2", -1))

  # REML: confirm metafor tight and Python both match the exact optimum.
  if (method == "REML") {
    X <- model.matrix(fml, data = df)
    exact <- exact_reml_tau2(df$yi, X, df$vi)
    if (abs(exact - as.numeric(r$tau2)) > 1e-8) {
      cat(sprintf("  NOTE %s: metafor tight tau2 differs from exact optimum by %.3g\n",
                  cid, abs(exact - as.numeric(r$tau2))))
    }
    py_tau2 <- get_py(cid, "tau2", -1)
    if (!is.na(py_tau2) && abs(py_tau2 - exact) > 1e-8) {
      cat(sprintf("  FAIL %s: python tau2 differs from exact REML optimum by %.3g\n",
                  cid, abs(py_tau2 - exact)))
      failures <- failures + 1
    }
  }
}

cat("\n==================================================\n")
cat(sprintf("R cross-verification: %d cases, %d quantity checks\n", n_cases, n_checks))
for (q in names(max_diff)) {
  cat(sprintf("  max |diff| %-7s = %.3g\n", q, max_diff[[q]]))
}
if (failures > 0) {
  cat(sprintf("FAILED: %d check(s) exceeded tolerance %g\n", failures, TOL))
  quit(status = 1)
}
cat(sprintf("PASS: all checks within tolerance %g\n", TOL))
quit(status = 0)
