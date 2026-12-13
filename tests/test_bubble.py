"""Tests for the deterministic SVG bubble plot."""

from __future__ import annotations

import re

import pytest

from clinical_metareg.bubble import bubble_svg
from clinical_metareg.data import ModeratorSpec, build_design
from clinical_metareg.estimators import fit

from helpers import categorical_design


def _model(ds, method="DL"):
    design = build_design(ds, [ModeratorSpec("x", "continuous")])
    return design, fit(design, ds.y, ds.v, method=method)


def test_svg_starts_and_ends(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model, labels=hetero.labels)
    assert svg.startswith("<svg")
    assert svg.rstrip().endswith("</svg>")


def test_svg_viewbox(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model, width=800, height=600)
    assert 'viewBox="0 0 800 600"' in svg
    assert 'width="800"' in svg and 'height="600"' in svg


def test_svg_has_circle_per_study(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model, labels=hetero.labels)
    assert svg.count("<circle") == hetero.k


def test_svg_deterministic(hetero):
    design, model = _model(hetero)
    a = bubble_svg(design, hetero.y, hetero.v, model, labels=hetero.labels)
    b = bubble_svg(design, hetero.y, hetero.v, model, labels=hetero.labels)
    assert a == b


def test_svg_has_polyline(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model)
    assert "<polyline" in svg


def test_svg_has_two_bands(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model)
    assert svg.count("<polygon") == 2


def test_svg_legend_mentions_bands(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model)
    assert "95% CI band" in svg
    assert "95% prediction band" in svg


def test_svg_moderator_label(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model)
    assert ">x<" in svg


def test_svg_title_default(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model)
    assert "Meta-regression bubble plot" in svg


def test_svg_title_override(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model, title="Custom Title")
    assert "Custom Title" in svg


def test_svg_title_escaping(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model, title="a < b & c > d")
    assert "a &lt; b &amp; c &gt; d" in svg


def test_six_decimal_snapping(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model)
    # every coordinate attribute must carry at most 6 decimals
    nums = re.findall(r'(?:cx|cy|x|y|x1|y1|x2|y2|r)="(-?\d+\.\d+)"', svg)
    assert nums
    for value in nums:
        decimals = value.split(".")[1]
        assert len(decimals) <= 6


def test_circle_radii_track_weights(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model)
    radii = [float(r) for r in re.findall(r'<circle[^>]*r="([0-9.]+)"', svg)]
    assert len(radii) == hetero.k
    # rank correlation: largest weight -> largest radius
    order_r = sorted(range(hetero.k), key=lambda i: radii[i])
    order_w = sorted(range(hetero.k), key=lambda i: model.weights[i])
    assert order_r == order_w


def test_categorical_only_raises():
    ds, design = categorical_design()
    model = fit(design, ds.y, ds.v, method="REML")
    with pytest.raises(ValueError):
        bubble_svg(design, ds.y, ds.v, model)


def test_unknown_moderator_raises(hetero):
    design, model = _model(hetero)
    with pytest.raises(ValueError):
        bubble_svg(design, hetero.y, hetero.v, model, moderator="nope")


def test_moderator_by_name(hetero):
    design, model = _model(hetero)
    svg = bubble_svg(design, hetero.y, hetero.v, model, moderator="x")
    assert svg.startswith("<svg")


def test_moderator_categorical_named_raises():
    ds, design = categorical_design()
    model = fit(design, ds.y, ds.v, method="REML")
    with pytest.raises(ValueError):
        bubble_svg(design, ds.y, ds.v, model, moderator="grp")


def test_reml_knha_bubble(hetero):
    design = build_design(hetero, [ModeratorSpec("x", "continuous")])
    model = fit(design, hetero.y, hetero.v, method="REML", knha=True)
    svg = bubble_svg(design, hetero.y, hetero.v, model, labels=hetero.labels)
    assert svg.count("<circle") == hetero.k
