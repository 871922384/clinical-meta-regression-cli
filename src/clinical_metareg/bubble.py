"""Deterministic, publication-grade meta-regression bubble plot (SVG).

A bubble plot shows study-level effect sizes against one continuous moderator.
Bubble radius is proportional to the inverse-variance weight, the solid line is
the fitted regression, the darker band is the 95% confidence band for the fitted
line and the lighter band is the 95% prediction band for a new study's true
effect. All emitted coordinates are snapped to six decimal places so identical
inputs always yield byte-identical SVG output.
"""

from __future__ import annotations

from math import fsum, sqrt
from typing import Sequence

from .data import Design
from .estimators import ModelResult
from .stats import normal_crit, t_crit

_SNAP = 6


def _f(value: float) -> str:
    """Format a coordinate snapped to six decimal places (deterministic)."""
    rounded = round(float(value), _SNAP)
    if rounded == 0.0:
        rounded = 0.0  # normalise -0.0
    return f"{rounded:.{_SNAP}f}"


def _nice_ticks(lo: float, hi: float, count: int = 6) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    raw = span / max(1, count - 1)
    import math

    mag = 10.0 ** math.floor(math.log10(raw)) if raw > 0 else 1.0
    for mult in (1, 2, 2.5, 5, 10):
        step = mult * mag
        if step >= raw:
            break
    start = math.floor(lo / step) * step
    ticks: list[float] = []
    value = start
    while value <= hi + step * 0.5:
        if value >= lo - step * 0.5:
            ticks.append(round(value, 10))
        value += step
    return ticks


def _first_continuous_column(design: Design, moderator: str | None) -> tuple[int, str]:
    if moderator is not None:
        for spec in design.specs:
            if spec.name == moderator:
                if spec.kind != "continuous":
                    raise ValueError(
                        f"moderator {moderator!r} is categorical; bubble plots need a continuous moderator"
                    )
                return design.term_indices[spec.name][0], spec.name
        raise ValueError(f"unknown moderator: {moderator!r}")
    for spec in design.specs:
        if spec.kind == "continuous":
            return design.term_indices[spec.name][0], spec.name
    raise ValueError("a bubble plot requires at least one continuous moderator")


def bubble_svg(
    design: Design,
    y: Sequence[float],
    v: Sequence[float],
    model: ModelResult,
    *,
    labels: Sequence[str] | None = None,
    moderator: str | None = None,
    width: int = 760,
    height: int = 520,
    title: str | None = None,
) -> str:
    """Return an SVG bubble plot as a string."""
    col, mod_name = _first_continuous_column(design, moderator)
    x = design.x
    k = len(x)
    p = len(x[0])
    labels = list(labels) if labels is not None else [str(i + 1) for i in range(k)]

    xs = [row[col] for row in x]
    ys = list(y)
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)

    # baseline row: other columns held at their study mean (intercept at 1)
    baseline = [fsum(row[j] for row in x) / k for j in range(p)]
    if design.intercept and p > 0:
        baseline[0] = 1.0

    crit = t_crit(model.confidence, model.df) if model.knha else normal_crit(model.confidence)
    grid = 100
    # extend the x range slightly for a clean plot
    pad_x = 0.05 * (x_hi - x_lo if x_hi > x_lo else 1.0)
    gx_lo, gx_hi = x_lo - pad_x, x_hi + pad_x
    line_x: list[float] = []
    line_y: list[float] = []
    ci_up: list[float] = []
    ci_lo: list[float] = []
    pi_up: list[float] = []
    pi_lo: list[float] = []
    for g in range(grid + 1):
        gx = gx_lo + (gx_hi - gx_lo) * g / grid
        row = list(baseline)
        row[col] = gx
        pred = fsum(row[a] * model.beta[a] for a in range(p))
        vpred = 0.0
        for a in range(p):
            if row[a] == 0.0:
                continue
            for b in range(p):
                vpred += row[a] * model.vcov[a][b] * row[b]
        vpred = max(0.0, vpred)
        se_pred = sqrt(vpred)
        se_pi = sqrt(model.tau2 + vpred)
        line_x.append(gx)
        line_y.append(pred)
        ci_up.append(pred + crit * se_pred)
        ci_lo.append(pred - crit * se_pred)
        pi_up.append(pred + crit * se_pi)
        pi_lo.append(pred - crit * se_pi)

    all_y = ys + ci_up + ci_lo + pi_up + pi_lo
    y_min, y_max = min(all_y), max(all_y)
    y_pad = 0.06 * (y_max - y_min if y_max > y_min else 1.0)
    y_min -= y_pad
    y_max += y_pad

    ml, mr, mt, mb = 78, 28, 58, 62
    plot_w = width - ml - mr
    plot_h = height - mt - mb

    def sx(val: float) -> float:
        if gx_hi == gx_lo:
            return ml + plot_w / 2.0
        return ml + (val - gx_lo) / (gx_hi - gx_lo) * plot_w

    def sy(val: float) -> float:
        if y_max == y_min:
            return mt + plot_h / 2.0
        return mt + plot_h - (val - y_min) / (y_max - y_min) * plot_h

    w_max = max(model.weights) if model.weights else 1.0
    r_max_px = 18.0
    r_min_px = 2.0

    parts: list[str] = []
    title_text = title or f"Meta-regression bubble plot: {mod_name}"
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{_escape(title_text)}">'
    )
    parts.append(
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>'
    )
    parts.append(
        f'<text x="{_f(width/2)}" y="{_f(28)}" font-family="Helvetica,Arial,sans-serif" '
        f'font-size="16" font-weight="bold" text-anchor="middle" fill="#1a1a1a">{_escape(title_text)}</text>'
    )
    # plot frame
    parts.append(
        f'<rect x="{_f(ml)}" y="{_f(mt)}" width="{_f(plot_w)}" height="{_f(plot_h)}" '
        'fill="#fbfbfd" stroke="#d0d4dc" stroke-width="1"/>'
    )

    # axes ticks
    yticks = _nice_ticks(y_min, y_max, 6)
    for t in yticks:
        if t < y_min or t > y_max:
            continue
        py = sy(t)
        parts.append(
            f'<line x1="{_f(ml)}" y1="{_f(py)}" x2="{_f(ml+plot_w)}" y2="{_f(py)}" '
            'stroke="#e6e8ee" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{_f(ml-10)}" y="{_f(py+4)}" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="11" text-anchor="end" fill="#555">{_escape(_fmt_tick(t))}</text>'
        )
    xticks = _nice_ticks(gx_lo, gx_hi, 7)
    for t in xticks:
        if t < gx_lo or t > gx_hi:
            continue
        px = sx(t)
        parts.append(
            f'<line x1="{_f(px)}" y1="{_f(mt)}" x2="{_f(px)}" y2="{_f(mt+plot_h)}" '
            'stroke="#f0f1f5" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{_f(px)}" y="{_f(mt+plot_h+18)}" font-family="Helvetica,Arial,sans-serif" '
            f'font-size="11" text-anchor="middle" fill="#555">{_escape(_fmt_tick(t))}</text>'
        )

    # prediction band (lighter)
    pi_poly = [(sx(line_x[i]), sy(pi_up[i])) for i in range(len(line_x))]
    pi_poly += [(sx(line_x[i]), sy(pi_lo[i])) for i in range(len(line_x) - 1, -1, -1)]
    parts.append(_polygon(pi_poly, "#dfe7f7", "#c9d6f0", 0.6))
    # confidence band (darker)
    ci_poly = [(sx(line_x[i]), sy(ci_up[i])) for i in range(len(line_x))]
    ci_poly += [(sx(line_x[i]), sy(ci_lo[i])) for i in range(len(line_x) - 1, -1, -1)]
    parts.append(_polygon(ci_poly, "#b9c9ea", "#8fa9d8", 0.7))

    # regression line
    pts = " ".join(f"{_f(sx(line_x[i]))},{_f(sy(line_y[i]))}" for i in range(len(line_x)))
    parts.append(
        f'<polyline points="{pts}" fill="none" stroke="#2f4b8f" stroke-width="2.2"/>'
    )

    # bubbles
    for i, row in enumerate(x):
        bx = sx(row[col])
        by = sy(ys[i])
        w = model.weights[i]
        r = max(r_min_px, r_max_px * (w / w_max if w_max > 0 else 0.0))
        parts.append(
            f'<circle cx="{_f(bx)}" cy="{_f(by)}" r="{_f(r)}" fill="#4a6fc4" '
            'fill-opacity="0.45" stroke="#24407a" stroke-width="1"/>'
        )

    # axis labels
    parts.append(
        f'<text x="{_f(ml+plot_w/2)}" y="{_f(height-16)}" font-family="Helvetica,Arial,sans-serif" '
        f'font-size="13" text-anchor="middle" fill="#1a1a1a">{_escape(mod_name)}</text>'
    )
    parts.append(
        f'<text transform="translate(20,{_f(mt+plot_h/2)}) rotate(-90)" '
        'font-family="Helvetica,Arial,sans-serif" font-size="13" text-anchor="middle" '
        'fill="#1a1a1a">Effect size</text>'
    )

    # legend
    lx = ml + 12
    ly = mt + 14
    parts.append(f'<line x1="{_f(lx)}" y1="{_f(ly)}" x2="{_f(lx+26)}" y2="{_f(ly)}" stroke="#2f4b8f" stroke-width="2.2"/>')
    parts.append(f'<text x="{_f(lx+32)}" y="{_f(ly+4)}" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#333">Regression</text>')
    parts.append(f'<rect x="{_f(lx)}" y="{_f(ly+12)}" width="26" height="9" fill="#b9c9ea" fill-opacity="0.7"/>')
    parts.append(f'<text x="{_f(lx+32)}" y="{_f(ly+21)}" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#333">95% CI band</text>')
    parts.append(f'<rect x="{_f(lx)}" y="{_f(ly+27)}" width="26" height="9" fill="#dfe7f7" fill-opacity="0.6"/>')
    parts.append(f'<text x="{_f(lx+32)}" y="{_f(ly+36)}" font-family="Helvetica,Arial,sans-serif" font-size="11" fill="#333">95% prediction band</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _polygon(points: Sequence[tuple[float, float]], fill: str, stroke: str, opacity: float) -> str:
    pts = " ".join(f"{_f(px)},{_f(py)}" for px, py in points)
    return (
        f'<polygon points="{pts}" fill="{fill}" fill-opacity="{opacity}" '
        f'stroke="{stroke}" stroke-width="0.8"/>'
    )


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _fmt_tick(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value))}"
    return f"{value:.2f}".rstrip("0").rstrip(".")
