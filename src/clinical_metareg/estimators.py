"""Meta-regression estimators: fixed-effect, DerSimonian-Laird and REML.

The routines here reproduce the quantities reported by R's ``metafor::rma()``
(``rma.uni``) for study-level meta-regression with continuous or categorical
moderators, including the Knapp-Hartung adjustment.

Model
-----
With an outcome vector ``y`` (length ``k``), sampling variances ``v`` and a
``k`` by ``p`` design matrix ``X``::

    y = X beta + u + e,   u ~ N(0, tau^2),   e ~ N(0, diag(v))

The weighted least-squares coefficient vector is
``beta = (X' W X)^-1 X' W y`` with ``W = diag(1 / (v + tau^2))``.

Estimators of ``tau^2``
-----------------------
* ``FE``   fixed-effect (``tau^2 = 0``)
* ``DL``   DerSimonian-Laird method of moments
* ``REML`` restricted maximum likelihood (one-dimensional score root)

Reported statistics
-------------------
* ``QE``      residual heterogeneity, always computed with the fixed-effect
              weights ``1 / v`` (method independent, as in metafor)
* ``QM``      omnibus moderator test (all non-intercept coefficients)
* ``I2_res``  residual I^2 ``max(0, (QE - df) / QE)`` in percent
* ``R2``      proportion of heterogeneity explained (tau^2 based for the
              mixed-effects estimators, mean-square ratio for ``FE``)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import fsum, isfinite, sqrt
from typing import Sequence

from . import linalg
from .data import Design
from .stats import chi2_sf, f_sf, normal_crit, p_two_sided_t, p_two_sided_z, t_crit

METHODS = ("FE", "DL", "REML")


class EstimatorError(ValueError):
    """Raised when a model cannot be estimated."""


@dataclass
class ModelResult:
    """Container for a fitted meta-regression model."""

    method: str
    knha: bool
    confidence: float
    test: str  # "z" or "t"
    df: int
    k: int
    p: int
    tau2: float
    beta: list[float]
    names: list[str]
    se: list[float]
    statistic: list[float]
    p_values: list[float]
    ci_low: list[float]
    ci_high: list[float]
    vcov: list[list[float]]  # covariance used for inference (knha-scaled if knha)
    vcov_model: list[list[float]]  # unscaled (X'WX)^-1
    weights: list[float]
    q_e: float
    q_e_df: int
    q_e_p: float
    q_m: float | None
    q_m_df: int
    q_m_p: float | None
    i2_res: float
    r2: float
    tau2_null: float
    log_likelihood: float | None = None
    moderator_indices: list[int] = field(default_factory=list)
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def coefficient_table(self) -> list[dict[str, float]]:
        """Per-coefficient inference rows as plain dictionaries."""
        rows: list[dict[str, float]] = []
        for i, name in enumerate(self.names):
            rows.append(
                {
                    "name": name,
                    "estimate": self.beta[i],
                    "se": self.se[i],
                    "statistic": self.statistic[i],
                    "p_value": self.p_values[i],
                    "ci_low": self.ci_low[i],
                    "ci_high": self.ci_high[i],
                }
            )
        return rows

    @property
    def q_m_stat(self) -> float | None:
        """The reported omnibus statistic (F when knha, else the Wald chi-square)."""
        if self.q_m is None:
            return None
        return self.q_m / self.q_m_df if self.knha else self.q_m

    @property
    def q_m_stat_name(self) -> str:
        return "F" if self.knha else "Q_M"


def _xtwx(x: Sequence[Sequence[float]], w: Sequence[float]) -> list[list[float]]:
    p = len(x[0]) if x else 0
    out = linalg.zeros(p, p)
    for i, row in enumerate(x):
        wi = w[i]
        if wi == 0.0:
            continue
        for a in range(p):
            xa = row[a]
            if xa == 0.0:
                continue
            wxa = wi * xa
            oa = out[a]
            for b in range(p):
                oa[b] += wxa * row[b]
    return out


def _xtwy(x: Sequence[Sequence[float]], w: Sequence[float], y: Sequence[float]) -> list[float]:
    p = len(x[0]) if x else 0
    out = [0.0] * p
    for i, row in enumerate(x):
        wiy = w[i] * y[i]
        if wiy == 0.0:
            continue
        for a in range(p):
            out[a] += row[a] * wiy
    return out


def _fitted(x: Sequence[Sequence[float]], beta: Sequence[float]) -> list[float]:
    return [fsum(row[a] * beta[a] for a in range(len(beta))) for row in x]


def _residual_q(x: Sequence[Sequence[float]], y: Sequence[float], w: Sequence[float]) -> float:
    """Weighted residual sum of squares ``sum w_i (y_i - x_i beta)^2``."""
    xt = _xtwx(x, w)
    try:
        xti = linalg.inv(xt)
    except ZeroDivisionError as exc:  # pragma: no cover - guarded by design
        raise EstimatorError("design matrix is singular") from exc
    beta = linalg.matvec(xti, _xtwy(x, w, y))
    fit = _fitted(x, beta)
    return fsum(w[i] * (y[i] - fit[i]) ** 2 for i in range(len(y)))


def _dl_tau2(x: Sequence[Sequence[float]], y: Sequence[float], v: Sequence[float]) -> float:
    """DerSimonian-Laird moment estimator for the mixed-effects meta-regression."""
    k = len(y)
    p = len(x[0])
    w = [1.0 / vi for vi in v]
    q_fe = _residual_q(x, y, w)
    df = k - p
    if df <= 0:
        raise EstimatorError("non-positive residual degrees of freedom")
    xt = _xtwx(x, w)
    xti = linalg.inv(xt)
    # tr((X'WX)^-1 X'W^2 X)
    xtw2x = linalg.zeros(p, p)
    for i, row in enumerate(x):
        w2 = w[i] * w[i]
        for a in range(p):
            if row[a] == 0.0:
                continue
            for b in range(p):
                xtw2x[a][b] += w2 * row[a] * row[b]
    tr_term = linalg.trace(linalg.matmul(xti, xtw2x))
    denom = fsum(w) - tr_term
    if denom <= 0.0:
        raise EstimatorError("non-positive DL denominator; tau^2 not estimable")
    tau2 = (q_fe - df) / denom
    return max(0.0, tau2)


def _reml_score(
    tau2: float,
    x: Sequence[Sequence[float]],
    y: Sequence[float],
    v: Sequence[float],
) -> float:
    """Derivative of the REML log-likelihood with respect to ``tau^2``."""
    k = len(y)
    p = len(x[0])
    w = [1.0 / (vi + tau2) for vi in v]
    xt = _xtwx(x, w)
    xti = linalg.inv(xt)
    beta = linalg.matvec(xti, _xtwy(x, w, y))
    fit = _fitted(x, beta)
    # tr(W)
    tr_w = fsum(w)
    # tr((X'WX)^-1 X'W^2 X)
    xtw2x = linalg.zeros(p, p)
    for i, row in enumerate(x):
        w2 = w[i] * w[i]
        for a in range(p):
            if row[a] == 0.0:
                continue
            for b in range(p):
                xtw2x[a][b] += w2 * row[a] * row[b]
    tr_term = linalg.trace(linalg.matmul(xti, xtw2x))
    # (P y)'(P y) = sum w_i^2 (y_i - x_i beta)^2
    py_sq = fsum(w[i] * w[i] * (y[i] - fit[i]) ** 2 for i in range(k))
    return 0.5 * (py_sq - tr_w + tr_term)


def _reml_tau2(x: Sequence[Sequence[float]], y: Sequence[float], v: Sequence[float]) -> float:
    """REML estimate of ``tau^2`` via a bracketed score root (bisection)."""
    score_zero = _reml_score(0.0, x, y, v)
    if score_zero <= 0.0:
        return 0.0
    lo = 0.0
    hi = max(1.0, fsum(v) / max(1, len(v)))
    # expand until the score turns negative
    for _ in range(200):
        if _reml_score(hi, x, y, v) <= 0.0:
            break
        lo = hi
        hi *= 2.0
        if hi > 1e300:  # pragma: no cover - numerical safety
            raise EstimatorError("could not bracket the REML solution")
    else:  # pragma: no cover - numerical safety
        raise EstimatorError("could not bracket the REML solution")

    # Bisection to machine precision on the score.
    best = 0.5 * (lo + hi)
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        s = _reml_score(mid, x, y, v)
        if s > 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * max(1.0, hi):
            best = 0.5 * (lo + hi)
            break
        best = 0.5 * (lo + hi)

    # Newton polish on the score (the objective is flat near the optimum, so a
    # few quadratic steps remove the residual linear-convergence error).
    t = best
    for _ in range(12):
        s = _reml_score(t, x, y, v)
        if abs(s) < 1e-14:
            break
        h = 1e-7 * max(1.0, abs(t))
        sp = (_reml_score(t + h, x, y, v) - _reml_score(t - h, x, y, v)) / (2.0 * h)
        if sp == 0.0 or not isfinite(sp):
            break
        step = s / sp
        t_new = t - step
        if t_new < 0.0:
            t_new = 0.0
        if not isfinite(t_new):
            break
        if abs(t_new - t) <= 1e-15 * max(1.0, abs(t_new)):
            t = t_new
            break
        t = t_new
    return max(0.0, t)


def _reml_loglik(
    tau2: float, x: Sequence[Sequence[float]], y: Sequence[float], v: Sequence[float]
) -> float:
    """Restricted log-likelihood (up to an additive constant)."""
    import math

    k = len(y)
    w = [1.0 / (vi + tau2) for vi in v]
    xt = _xtwx(x, w)
    xti = linalg.inv(xt)
    beta = linalg.matvec(xti, _xtwy(x, w, y))
    fit = _fitted(x, beta)
    log_det_v = fsum(math.log(vi + tau2) for vi in v)
    log_det_xtwx = math.log(abs(linalg.det(xt)))
    py_sq = fsum(w[i] * (y[i] - fit[i]) ** 2 for i in range(k))
    return -0.5 * (log_det_v + log_det_xtwx + py_sq)


def _estimate_tau2(
    method: str, x: Sequence[Sequence[float]], y: Sequence[float], v: Sequence[float]
) -> float:
    if method == "FE":
        return 0.0
    if method == "DL":
        return _dl_tau2(x, y, v)
    if method == "REML":
        return _reml_tau2(x, y, v)
    raise EstimatorError(f"unknown method: {method!r}")


def fit(
    design: Design,
    y: Sequence[float],
    v: Sequence[float],
    *,
    method: str = "REML",
    knha: bool = False,
    confidence: float = 0.95,
) -> ModelResult:
    """Fit a meta-regression model and return all inference quantities."""
    method = method.upper()
    if method not in METHODS:
        raise EstimatorError(f"method must be one of {METHODS}, got {method!r}")
    if not 0.0 < confidence < 1.0:
        raise EstimatorError("confidence must lie strictly between 0 and 1")

    x = design.x
    k = len(x)
    p = len(x[0]) if x else 0
    if len(y) != k or len(v) != k:
        raise EstimatorError("y, v and design must agree in length")
    if k <= p:
        raise EstimatorError(
            f"k={k} studies and p={p} parameters leave no residual degrees of freedom"
        )
    for vi in v:
        if not isfinite(vi) or vi <= 0.0:
            raise EstimatorError("all sampling variances must be finite and positive")

    try:
        tau2 = _estimate_tau2(method, x, y, v)
    except ZeroDivisionError as exc:
        raise EstimatorError("design matrix is singular (collinear moderators?)") from exc
    weights = [1.0 / (vi + tau2) for vi in v]

    xt = _xtwx(x, weights)
    try:
        xti = linalg.inv(xt)
    except ZeroDivisionError as exc:
        raise EstimatorError("design matrix is singular (collinear moderators?)") from exc
    beta = linalg.matvec(xti, _xtwy(x, weights, y))

    # model covariance (X'WX)^-1
    vcov_model = xti

    # residual heterogeneity with fixed-effect weights (method independent)
    w_fe = [1.0 / vi for vi in v]
    q_e = _residual_q(x, y, w_fe)
    q_e_df = k - p
    q_e_p = chi2_sf(q_e, q_e_df)

    # Knapp-Hartung scaling uses the mixed-model residual Q
    fit = _fitted(x, beta)
    if knha:
        q_e_mixed = fsum(weights[i] * (y[i] - fit[i]) ** 2 for i in range(k))
        scale = q_e_mixed / q_e_df
        vcov = linalg.scale(vcov_model, scale)
        test = "t"
        df = q_e_df
        crit = t_crit(confidence, df)
    else:
        q_e_mixed = None
        vcov = vcov_model
        test = "z"
        df = q_e_df
        crit = normal_crit(confidence)

    se = [sqrt(max(0.0, vcov[i][i])) for i in range(p)]
    statistic: list[float] = []
    p_values: list[float] = []
    ci_low: list[float] = []
    ci_high: list[float] = []
    for i in range(p):
        if se[i] > 0.0:
            stat = beta[i] / se[i]
        else:  # pragma: no cover - degenerate
            stat = 0.0
        statistic.append(stat)
        if test == "t":
            p_values.append(p_two_sided_t(stat, df))
        else:
            p_values.append(p_two_sided_z(stat))
        ci_low.append(beta[i] - crit * se[i])
        ci_high.append(beta[i] + crit * se[i])

    # omnibus moderator test over all non-intercept columns
    mod_idx = [i for i, name in enumerate(design.names) if name != "(Intercept)"]
    q_m: float | None = None
    q_m_p: float | None = None
    q_m_df = len(mod_idx)
    if q_m_df > 0:
        sub = [[vcov[a][b] for b in mod_idx] for a in mod_idx]
        try:
            inv_sub = linalg.inv(sub)
        except ZeroDivisionError:
            inv_sub = None
        if inv_sub is not None:
            bm = [beta[i] for i in mod_idx]
            q_m = linalg.quadform(bm, inv_sub)
            q_m = max(0.0, q_m)
            if test == "t":
                q_m_p = f_sf(q_m / q_m_df, q_m_df, df)
            else:
                q_m_p = chi2_sf(q_m, q_m_df)

    # residual I^2 (reported as a percentage)
    if q_e > 0.0:
        i2_res = 100.0 * max(0.0, (q_e - q_e_df) / q_e)
    else:
        i2_res = 0.0

    # proportion of heterogeneity explained
    tau2_null = _null_tau2(design, y, v, method)
    if method == "FE":
        # intercept-only FE residual Q (total heterogeneity)
        q_null = _intercept_only_q(y, v)
        if q_null > 0.0 and (k - 1) > 0:
            r2 = 100.0 * (1.0 - (q_e / q_e_df) / (q_null / (k - 1)))
        else:
            r2 = 0.0
    else:
        if tau2_null > 0.0:
            r2 = 100.0 * (tau2_null - tau2) / tau2_null
        elif tau2 == 0.0:
            r2 = 100.0
        else:
            r2 = 0.0

    log_likelihood = None
    if method == "REML":
        log_likelihood = _reml_loglik(tau2, x, y, v)

    return ModelResult(
        method=method,
        knha=knha,
        confidence=confidence,
        test=test,
        df=df,
        k=k,
        p=p,
        tau2=tau2,
        beta=beta,
        names=list(design.names),
        se=se,
        statistic=statistic,
        p_values=p_values,
        ci_low=ci_low,
        ci_high=ci_high,
        vcov=vcov,
        vcov_model=vcov_model,
        weights=weights,
        q_e=q_e,
        q_e_df=q_e_df,
        q_e_p=q_e_p,
        q_m=q_m,
        q_m_df=q_m_df,
        q_m_p=q_m_p,
        i2_res=i2_res,
        r2=r2,
        tau2_null=tau2_null,
        log_likelihood=log_likelihood,
        moderator_indices=mod_idx,
        extra={} if q_e_mixed is None else {"q_e_mixed": q_e_mixed},
    )


def _intercept_only_q(y: Sequence[float], v: Sequence[float]) -> float:
    """Residual Q of the intercept-only fixed-effect model (total heterogeneity)."""
    w = [1.0 / vi for vi in v]
    sw = fsum(w)
    mean = fsum(w[i] * y[i] for i in range(len(y))) / sw
    return fsum(w[i] * (y[i] - mean) ** 2 for i in range(len(y)))


def _null_tau2(
    design: Design, y: Sequence[float], v: Sequence[float], method: str
) -> float:
    """``tau^2`` of the intercept-only model using the same estimator."""
    if method == "FE":
        return 0.0
    x0 = [[1.0] for _ in y]
    return _estimate_tau2(method, x0, y, v)


def fit_null(
    y: Sequence[float],
    v: Sequence[float],
    *,
    method: str = "REML",
) -> float:
    """Return the intercept-only ``tau^2`` for the given estimator."""
    method = method.upper()
    if method not in METHODS:
        raise EstimatorError(f"method must be one of {METHODS}")
    x0 = [[1.0] for _ in y]
    return _estimate_tau2(method, x0, y, v)
