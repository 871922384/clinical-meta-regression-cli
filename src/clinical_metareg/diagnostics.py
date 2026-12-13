"""Per-study influence and residual diagnostics for meta-regression."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, sqrt
from typing import Sequence

from . import linalg
from .data import Design
from .estimators import ModelResult


@dataclass
class DiagnosticResult:
    """Per-study diagnostics aligned with the rows of the design matrix."""

    labels: list[str]
    weights: list[float]
    hat: list[float]
    residual: list[float]
    studentized_residual: list[float]
    cook_distance: list[float]
    dffits: list[float]
    influence: list[float]  # absolute overall influence (|DFFITS|)

    def as_rows(self) -> list[dict[str, float]]:
        rows: list[dict[str, float]] = []
        for i, label in enumerate(self.labels):
            rows.append(
                {
                    "label": label,
                    "weight": self.weights[i],
                    "residual": self.residual[i],
                    "hat": self.hat[i],
                    "studentized_residual": self.studentized_residual[i],
                    "cook_distance": self.cook_distance[i],
                    "dffits": self.dffits[i],
                    "influence": self.influence[i],
                }
            )
        return rows


def compute_diagnostics(
    design: Design,
    y: Sequence[float],
    v: Sequence[float],
    model: ModelResult,
    *,
    labels: Sequence[str] | None = None,
) -> DiagnosticResult:
    """Compute leverage, studentized residuals, Cook's distance and DFFITS.

    The formulas follow the weighted linear-model conventions with the
    mixed-model weights ``w_i = 1 / (v_i + tau^2)``:

    * leverage ``h_i = w_i x_i' (X'WX)^-1 x_i``
    * studentized residual ``r_i = e_i / sqrt((v_i + tau^2)(1 - h_i))``
    * Cook's distance ``D_i = r_i^2 h_i / (p (1 - h_i))``
    * ``DFFITS_i = r_i sqrt(h_i / (1 - h_i))``
    """
    x = design.x
    k = len(x)
    p = len(x[0])
    if len(y) != k or len(v) != k:
        raise ValueError("y, v and design must agree in length")

    labels = list(labels) if labels is not None else [str(i + 1) for i in range(k)]
    if len(labels) != k:
        raise ValueError("labels must match the number of studies")

    weights = [1.0 / (vi + model.tau2) for vi in v]
    xt = linalg.zeros(p, p)
    for i, row in enumerate(x):
        wi = weights[i]
        for a in range(p):
            if row[a] == 0.0:
                continue
            for b in range(p):
                xt[a][b] += wi * row[a] * row[b]
    xti = linalg.inv(xt)

    beta = model.beta
    hat: list[float] = []
    residual: list[float] = []
    studentized: list[float] = []
    cook: list[float] = []
    dffits: list[float] = []
    influence: list[float] = []

    for i, row in enumerate(x):
        fit = fsum(row[a] * beta[a] for a in range(p))
        e_i = y[i] - fit
        # h_i = w_i x_i' (X'WX)^-1 x_i
        tmp = linalg.matvec(xti, list(row))
        h_i = weights[i] * fsum(row[a] * tmp[a] for a in range(p))
        h_i = min(max(h_i, 0.0), 1.0 - 1e-12)
        var_i = v[i] + model.tau2
        denom = sqrt(var_i * (1.0 - h_i))
        r_i = e_i / denom if denom > 0.0 else 0.0
        d_i = (r_i * r_i) * h_i / (p * (1.0 - h_i)) if (1.0 - h_i) > 0.0 else 0.0
        dff = r_i * sqrt(h_i / (1.0 - h_i)) if (1.0 - h_i) > 0.0 else 0.0

        hat.append(h_i)
        residual.append(e_i)
        studentized.append(r_i)
        cook.append(d_i)
        dffits.append(dff)
        influence.append(abs(dff))

    return DiagnosticResult(
        labels=labels,
        weights=weights,
        hat=hat,
        residual=residual,
        studentized_residual=studentized,
        cook_distance=cook,
        dffits=dffits,
        influence=influence,
    )
