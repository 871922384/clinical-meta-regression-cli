"""Probability distributions and special functions (pure standard library).

The implementations are accurate to roughly 1e-12 over the ranges used in
meta-analysis (small degrees of freedom, two-sided p-values, confidence
coefficients between 0.5 and 0.9999).
"""

from __future__ import annotations

import math

_EPS = 3.0e-16
_FPMIN = 1.0e-300

# Lanczos coefficients for log-gamma (g = 7, n = 9)
_LANCZOS = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def gammaln(x: float) -> float:
    """Natural logarithm of the absolute gamma function (Lanczos approximation)."""
    if x < 0.5:
        return math.log(math.pi / abs(math.sin(math.pi * x))) - gammaln(1.0 - x)
    x -= 1.0
    a = _LANCZOS[0]
    t = x + 7.5
    for i in range(1, 9):
        a += _LANCZOS[i] / (x + i)
    return 0.9189385332046727 + (x + 0.5) * math.log(t) - t + math.log(a)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return h


def betai(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        gammaln(a + b)
        - gammaln(a)
        - gammaln(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def inv_beta(p: float, a: float, b: float) -> float:
    """Inverse of the regularized incomplete beta function via bisection."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if betai(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-16 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def _gammainc_lower_series(a: float, x: float) -> float:
    gln = gammaln(a)
    ap = a
    total = 1.0 / a
    delta = total
    for _ in range(1000):
        ap += 1.0
        delta *= x / ap
        total += delta
        if abs(delta) < abs(total) * _EPS:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gammainc_upper_cf(a: float, x: float) -> float:
    gln = gammaln(a)
    b = x + 1.0 - a
    c = 1.0 / _FPMIN
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = b + an / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def gammainc_lower(a: float, x: float) -> float:
    """Regularized lower incomplete gamma ``P(a, x)``."""
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        return _gammainc_lower_series(a, x)
    return 1.0 - _gammainc_upper_cf(a, x)


def gammainc_upper(a: float, x: float) -> float:
    """Regularized upper incomplete gamma ``Q(a, x)``."""
    return 1.0 - gammainc_lower(a, x)


def normal_pdf(z: float) -> float:
    """Standard normal density."""
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def normal_cdf(z: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def normal_sf(z: float) -> float:
    """Standard normal survival function."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def normal_ppf(p: float) -> float:
    """Standard normal quantile (bisection with a normal-approx bracket)."""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p == 0.5:
        return 0.0
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


def _t_cdf_pos(t: float, df: float) -> float:
    """CDF for t >= 0 via the regularized incomplete beta function."""
    return 1.0 - 0.5 * betai(0.5 * df, 0.5, df / (df + t * t))


def t_cdf(t: float, df: float) -> float:
    """Student t cumulative distribution function."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if t == 0.0:
        return 0.5
    if t > 0:
        return _t_cdf_pos(t, df)
    return 1.0 - _t_cdf_pos(-t, df)


def t_sf(t: float, df: float) -> float:
    """Student t survival function."""
    return t_cdf(-t, df)


def t_ppf(p: float, df: float) -> float:
    """Student t quantile."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    if p == 0.5:
        return 0.0
    tail = 2.0 * min(p, 1.0 - p)
    x = inv_beta(tail, 0.5 * df, 0.5)
    value = math.sqrt(df * (1.0 - x) / x)
    return value if p > 0.5 else -value


def p_two_sided_t(t: float, df: float) -> float:
    """Two-sided p-value for a t statistic."""
    return 2.0 * t_sf(abs(t), df)


def p_two_sided_z(z: float) -> float:
    """Two-sided p-value for a z statistic."""
    return 2.0 * normal_sf(abs(z))


def chi2_cdf(x: float, df: float) -> float:
    """Chi-square cumulative distribution function."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if x <= 0.0:
        return 0.0
    return gammainc_lower(0.5 * df, 0.5 * x)


def chi2_sf(x: float, df: float) -> float:
    """Chi-square survival function."""
    if df <= 0:
        raise ValueError("degrees of freedom must be positive")
    if x <= 0.0:
        return 1.0
    return gammainc_upper(0.5 * df, 0.5 * x)


def f_cdf(x: float, df1: float, df2: float) -> float:
    """F cumulative distribution function."""
    if df1 <= 0 or df2 <= 0:
        raise ValueError("degrees of freedom must be positive")
    if x <= 0.0:
        return 0.0
    return betai(0.5 * df1, 0.5 * df2, df1 * x / (df1 * x + df2))


def f_sf(x: float, df1: float, df2: float) -> float:
    """F survival function."""
    if df1 <= 0 or df2 <= 0:
        raise ValueError("degrees of freedom must be positive")
    if x <= 0.0:
        return 1.0
    return betai(0.5 * df2, 0.5 * df1, df2 / (df2 + df1 * x))


def chi2_ppf(p: float, df: float) -> float:
    """Chi-square quantile via bisection (used by tests and diagnostics)."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return math.inf
    lo, hi = 0.0, max(10.0, 10.0 * df)
    while chi2_cdf(hi, df) < p:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if chi2_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def f_ppf(p: float, df1: float, df2: float) -> float:
    """F quantile via bisection (used by tests)."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return math.inf
    lo, hi = 0.0, 100.0
    while f_cdf(hi, df1, df2) < p:
        hi *= 2.0
        if hi > 1e15:
            break
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if f_cdf(mid, df1, df2) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def normal_crit(confidence: float) -> float:
    """Two-sided normal critical value for a confidence level (e.g. 0.95)."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    return normal_ppf(1.0 - (1.0 - confidence) / 2.0)


def t_crit(confidence: float, df: float) -> float:
    """Two-sided t critical value for a confidence level."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    return t_ppf(1.0 - (1.0 - confidence) / 2.0, df)
