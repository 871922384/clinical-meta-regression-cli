"""Deterministic permutation test for the omnibus moderator statistic ``Q_M``.

The test uses a Freedman-Lane style residual permutation: residuals of the
intercept-only (null) model are permuted, the full model is refitted on the
permuted outcome, and ``Q_M`` is recomputed. A fixed, self-contained 64-bit
generator guarantees identical results on every platform and Python version.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum
from typing import Sequence

from .data import Design
from .estimators import ModelResult, fit

_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


class SplitMix64:
    """A tiny deterministic 64-bit PRNG (SplitMix64)."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & _MASK

    def next_u64(self) -> int:
        self.state = (self.state + _GOLDEN) & _MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        z ^= z >> 31
        return z & _MASK

    def randbelow(self, n: int) -> int:
        if n <= 0:
            raise ValueError("randbelow requires n > 0")
        limit = (1 << 64) - ((1 << 64) % n)
        while True:
            r = self.next_u64()
            if r < limit:
                return r % n

    def shuffle(self, values: list[float]) -> None:
        for i in range(len(values) - 1, 0, -1):
            j = self.randbelow(i + 1)
            values[i], values[j] = values[j], values[i]


@dataclass
class PermutationResult:
    """Outcome of a deterministic permutation test for ``Q_M``."""

    q_m: float
    p_value: float
    n_permutations: int
    n_exceed: int
    statistic_name: str = "Q_M"
    seed: int = 0

    def as_dict(self) -> dict[str, float]:
        return {
            "q_m": self.q_m,
            "p_value": self.p_value,
            "n_permutations": self.n_permutations,
            "n_exceed": self.n_exceed,
            "seed": self.seed,
        }


def _null_mean(y: Sequence[float], v: Sequence[float]) -> float:
    w = [1.0 / vi for vi in v]
    return fsum(w[i] * y[i] for i in range(len(y))) / fsum(w)


def permutation_test(
    design: Design,
    y: Sequence[float],
    v: Sequence[float],
    *,
    method: str = "REML",
    knha: bool = False,
    n_permutations: int = 999,
    seed: int = 20240501,
) -> PermutationResult:
    """Run the deterministic permutation test for the omnibus moderator test."""
    if n_permutations < 1:
        raise ValueError("n_permutations must be at least 1")

    observed = fit(design, y, v, method=method, knha=knha)
    if observed.q_m is None:
        raise ValueError("permutation test requires at least one moderator")

    ybar = _null_mean(y, v)
    null_resid = [yi - ybar for yi in y]

    rng = SplitMix64(seed)
    exceed = 0
    q_obs = observed.q_m
    for _ in range(n_permutations):
        permuted = list(null_resid)
        rng.shuffle(permuted)
        y_perm = [ybar + r for r in permuted]
        try:
            model = fit(design, y_perm, v, method=method, knha=knha)
        except Exception:  # pragma: no cover - singular permuted design
            continue
        if model.q_m is not None and model.q_m >= q_obs - 1e-12:
            exceed += 1

    p_value = (1.0 + exceed) / (1.0 + n_permutations)
    return PermutationResult(
        q_m=q_obs,
        p_value=p_value,
        n_permutations=n_permutations,
        n_exceed=exceed,
        seed=seed,
    )


def permutation_q_m_values(
    design: Design,
    y: Sequence[float],
    v: Sequence[float],
    *,
    method: str = "REML",
    knha: bool = False,
    n_permutations: int = 999,
    seed: int = 20240501,
) -> list[float]:
    """Return the permuted ``Q_M`` statistics (useful for tests/diagnostics)."""
    observed = fit(design, y, v, method=method, knha=knha)
    if observed.q_m is None:
        raise ValueError("permutation test requires at least one moderator")
    ybar = _null_mean(y, v)
    null_resid = [yi - ybar for yi in y]
    rng = SplitMix64(seed)
    out: list[float] = []
    for _ in range(n_permutations):
        permuted = list(null_resid)
        rng.shuffle(permuted)
        y_perm = [ybar + r for r in permuted]
        try:
            model = fit(design, y_perm, v, method=method, knha=knha)
        except Exception:  # pragma: no cover
            continue
        if model.q_m is not None:
            out.append(model.q_m)
    return out
