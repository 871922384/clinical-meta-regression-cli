"""Clinical Meta-Regression, Mixed-Effects Moderator & Bubble Plot toolkit.

A pure standard-library implementation of study-level meta-regression with
fixed-effect, DerSimonian-Laird (DL) and restricted maximum likelihood (REML)
estimators, Knapp-Hartung inference, residual heterogeneity, omnibus moderator
tests, permutation testing, influence diagnostics and deterministic bubble
plots, designed for parity with R's ``metafor::rma()``.
"""

from __future__ import annotations

from .data import (
    DataError,
    Dataset,
    Design,
    ModeratorSpec,
    Study,
    build_design,
    build_intercept_only_design,
    load_csv,
    parse_moderator_spec,
    resolve_moderators,
)
from .diagnostics import DiagnosticResult, compute_diagnostics
from .estimators import (
    METHODS,
    EstimatorError,
    ModelResult,
    fit,
    fit_null,
)
from .permutation import PermutationResult, permutation_test

__version__ = "1.0.0"

__all__ = [
    "DataError",
    "Dataset",
    "Design",
    "ModeratorSpec",
    "Study",
    "build_design",
    "build_intercept_only_design",
    "load_csv",
    "parse_moderator_spec",
    "resolve_moderators",
    "DiagnosticResult",
    "compute_diagnostics",
    "METHODS",
    "EstimatorError",
    "ModelResult",
    "fit",
    "fit_null",
    "PermutationResult",
    "permutation_test",
    "__version__",
]
