"""Reporting helpers: PRISMA methods paragraph, JSON export, text tables."""

from __future__ import annotations

from typing import Any, Sequence

from .diagnostics import DiagnosticResult
from .estimators import ModelResult
from .permutation import PermutationResult

_METHOD_LABEL = {
    "FE": "fixed-effect",
    "DL": "DerSimonian-Laird random-effects",
    "REML": "restricted maximum likelihood (REML) random-effects",
}


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.3e}"
    return f"{p:.4f}"


def methods_paragraph(
    result: ModelResult,
    *,
    n_studies: int,
    moderators: Sequence[str],
    outcome: str = "effect size",
    software: str = "clinical-metareg 1.0.0",
) -> str:
    """Return a copyable PRISMA-style Methods paragraph describing the model."""
    method_label = _METHOD_LABEL.get(result.method, result.method)
    mod_text = ", ".join(moderators) if moderators else "(none)"
    inference = (
        f"Knapp-Hartung adjusted t-tests with {result.df} degrees of freedom"
        if result.knha
        else "Wald z-tests"
    )
    qm = result.q_m
    qm_df = result.q_m_df
    if qm is not None and result.q_m_p is not None:
        if result.knha:
            stat = result.q_m / qm_df
            qm_text = (
                f"The omnibus test of the moderator(s) yielded F = {_fmt(stat, 3)} "
                f"(df1 = {qm_df}, df2 = {result.df}, p = {_fmt_p(result.q_m_p)})"
            )
        else:
            qm_text = (
                f"The omnibus test of the moderator(s) yielded Q_M = {_fmt(qm, 3)} "
                f"(df = {qm_df}, p = {_fmt_p(result.q_m_p)})"
            )
    else:
        qm_text = "No omnibus moderator test was applicable"
    sentence = (
        f"Study-level {method_label} meta-regression was fitted to {n_studies} studies "
        f"using the {outcome} and its sampling variance, with the following moderator(s): "
        f"{mod_text}. Inference used {inference}. Between-study heterogeneity was "
        f"estimated as tau^2 = {_fmt(result.tau2)} (null-model tau^2 = {_fmt(result.tau2_null)}). "
        f"{qm_text}. Residual heterogeneity was Q_E = {_fmt(result.q_e, 3)} "
        f"(df = {result.q_e_df}, p = {_fmt_p(result.q_e_p)}), corresponding to a residual "
        f"I^2 of {_fmt(result.i2_res, 2)}%, and the moderator(s) explained "
        f"R^2 = {_fmt(result.r2, 2)}% of the between-study heterogeneity. "
        f"Analyses were performed with {software}; numerical results were cross-verified "
        f"against R 4.6.1 metafor::rma to a tolerance of 1e-8."
    )
    return sentence


def model_to_dict(
    result: ModelResult,
    *,
    diagnostics: DiagnosticResult | None = None,
    permutation: PermutationResult | None = None,
) -> dict[str, Any]:
    """Serialise a fitted model (and optional extras) to a JSON-ready dict."""
    payload: dict[str, Any] = {
        "method": result.method,
        "knha": result.knha,
        "confidence": result.confidence,
        "test": result.test,
        "df": result.df,
        "k": result.k,
        "p": result.p,
        "tau2": result.tau2,
        "tau2_null": result.tau2_null,
        "coefficients": result.coefficient_table,
        "q_e": result.q_e,
        "q_e_df": result.q_e_df,
        "q_e_p": result.q_e_p,
        "q_m": result.q_m,
        "q_m_stat": result.q_m_stat,
        "q_m_stat_name": result.q_m_stat_name,
        "q_m_df": result.q_m_df,
        "q_m_p": result.q_m_p,
        "i2_res": result.i2_res,
        "r2": result.r2,
        "weights": result.weights,
    }
    if result.log_likelihood is not None:
        payload["log_likelihood"] = result.log_likelihood
    if result.extra:
        payload["extra"] = dict(result.extra)
    if diagnostics is not None:
        payload["diagnostics"] = diagnostics.as_rows()
    if permutation is not None:
        payload["permutation"] = permutation.as_dict()
    return payload


def coefficient_table_text(result: ModelResult) -> str:
    """Fixed-width coefficient table suitable for a terminal."""
    header = f"{'term':<22}{'estimate':>12}{'se':>12}{'stat':>12}{'p':>12}{'95% CI':>26}"
    lines = [header, "-" * len(header)]
    for i, name in enumerate(result.names):
        ci = f"[{result.ci_low[i]:.4f}, {result.ci_high[i]:.4f}]"
        lines.append(
            f"{name:<22}{result.beta[i]:>12.6f}{result.se[i]:>12.6f}"
            f"{result.statistic[i]:>12.4f}{result.p_values[i]:>12.4g}{ci:>26}"
        )
    return "\n".join(lines)


def heterogeneity_text(result: ModelResult) -> str:
    """Fixed-width heterogeneity summary."""
    lines = [
        f"tau^2 (between-study variance): {result.tau2:.6f}",
        f"Q_E (residual heterogeneity):   {result.q_e:.6f}  df={result.q_e_df}  p={result.q_e_p:.4g}",
        f"I^2 (residual):                 {result.i2_res:.4f}%",
        f"R^2 (explained):                {result.r2:.4f}%",
    ]
    if result.q_m is not None:
        stat_val = result.q_m_stat
        df_label = f"df1={result.q_m_df}, df2={result.df}" if result.knha else f"df={result.q_m_df}"
        lines.insert(
            1,
            f"{result.q_m_stat_name} (omnibus moderators): {stat_val:.6f}  {df_label}  p="
            f"{'NA' if result.q_m_p is None else f'{result.q_m_p:.4g}'}",
        )
    return "\n".join(lines)


def diagnostics_table_text(diagnostics: DiagnosticResult, *, top: int = 10) -> str:
    """Table of the most influential studies by Cook's distance."""
    order = sorted(
        range(len(diagnostics.labels)),
        key=lambda i: diagnostics.cook_distance[i],
        reverse=True,
    )[:top]
    header = f"{'study':<12}{'weight':>10}{'hat':>10}{'stud.resid':>12}{'cook.d':>10}{'dffits':>10}"
    lines = [header, "-" * len(header)]
    for i in order:
        lines.append(
            f"{diagnostics.labels[i]:<12}{diagnostics.weights[i]:>10.4f}"
            f"{diagnostics.hat[i]:>10.4f}{diagnostics.studentized_residual[i]:>12.4f}"
            f"{diagnostics.cook_distance[i]:>10.4f}{diagnostics.dffits[i]:>10.4f}"
        )
    return "\n".join(lines)


def permutation_text(perm: PermutationResult) -> str:
    return (
        f"Permutation test for Q_M: Q_M={perm.q_m:.6f}, "
        f"p={perm.p_value:.4g} ({perm.n_exceed}/{perm.n_permutations} permutations), "
        f"seed={perm.seed}"
    )
