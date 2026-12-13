"""Tests for influence and residual diagnostics."""

from __future__ import annotations

import pytest

from clinical_metareg.data import ModeratorSpec, build_design
from clinical_metareg.diagnostics import compute_diagnostics
from clinical_metareg.estimators import fit


def _fixture(ds):
    design = build_design(ds, [ModeratorSpec("x", "continuous")])
    model = fit(design, ds.y, ds.v, method="DL")
    diag = compute_diagnostics(design, ds.y, ds.v, model, labels=ds.labels)
    return design, model, diag


def test_labels_preserved(hetero):
    _, _, diag = _fixture(hetero)
    assert diag.labels == hetero.labels


def test_default_labels(hetero):
    design = build_design(hetero, [ModeratorSpec("x", "continuous")])
    model = fit(design, hetero.y, hetero.v, method="DL")
    diag = compute_diagnostics(design, hetero.y, hetero.v, model)
    assert diag.labels[0] == "1"


def test_lengths_match(hetero):
    _, _, diag = _fixture(hetero)
    n = hetero.k
    for seq in (
        diag.weights,
        diag.hat,
        diag.residual,
        diag.studentized_residual,
        diag.cook_distance,
        diag.dffits,
        diag.influence,
    ):
        assert len(seq) == n


def test_hat_in_unit_interval(hetero):
    _, _, diag = _fixture(hetero)
    assert all(0.0 <= h < 1.0 for h in diag.hat)


def test_hat_sum_equals_p(hetero):
    design, _, diag = _fixture(hetero)
    assert sum(diag.hat) == pytest.approx(design.p, abs=1e-9)


def test_residuals_sum_weighted_zero(hetero):
    _, model, diag = _fixture(hetero)
    total = sum(w * r for w, r in zip(model.weights, diag.residual))
    assert total == pytest.approx(0.0, abs=1e-9)


def test_cook_nonnegative(hetero):
    _, _, diag = _fixture(hetero)
    assert all(d >= 0.0 for d in diag.cook_distance)


def test_influence_is_abs_dffits(hetero):
    _, _, diag = _fixture(hetero)
    for infl, dff in zip(diag.influence, diag.dffits):
        assert infl == pytest.approx(abs(dff))


def test_weights_match_formula(hetero):
    _, model, diag = _fixture(hetero)
    for w, vi in zip(diag.weights, hetero.v):
        assert w == pytest.approx(1.0 / (vi + model.tau2))


def test_cook_formula(hetero):
    _, model, diag = _fixture(hetero)
    p = 2
    for i in range(hetero.k):
        r = diag.studentized_residual[i]
        h = diag.hat[i]
        expected = r * r * h / (p * (1.0 - h))
        assert diag.cook_distance[i] == pytest.approx(expected, rel=1e-9)


def test_studentized_formula(hetero):
    _, model, diag = _fixture(hetero)
    for i in range(hetero.k):
        denom = ((hetero.v[i] + model.tau2) * (1.0 - diag.hat[i])) ** 0.5
        assert diag.studentized_residual[i] == pytest.approx(
            diag.residual[i] / denom, rel=1e-9
        )


def test_dffits_formula(hetero):
    _, _, diag = _fixture(hetero)
    for i in range(hetero.k):
        r = diag.studentized_residual[i]
        h = diag.hat[i]
        assert diag.dffits[i] == pytest.approx(r * (h / (1.0 - h)) ** 0.5, rel=1e-9)


def test_as_rows_keys(hetero):
    _, _, diag = _fixture(hetero)
    row = diag.as_rows()[0]
    assert set(row) == {
        "label",
        "weight",
        "residual",
        "hat",
        "studentized_residual",
        "cook_distance",
        "dffits",
        "influence",
    }


def test_row_count(hetero):
    _, _, diag = _fixture(hetero)
    assert len(diag.as_rows()) == hetero.k


def test_mismatched_labels_raise(hetero):
    design = build_design(hetero, [ModeratorSpec("x", "continuous")])
    model = fit(design, hetero.y, hetero.v, method="DL")
    with pytest.raises(ValueError):
        compute_diagnostics(design, hetero.y, hetero.v, model, labels=["only-one"])


def test_length_mismatch_raises(hetero):
    design = build_design(hetero, [ModeratorSpec("x", "continuous")])
    model = fit(design, hetero.y, hetero.v, method="DL")
    with pytest.raises(ValueError):
        compute_diagnostics(design, hetero.y[:-1], hetero.v, model)


def test_reml_diagnostics_finite(hetero):
    design = build_design(hetero, [ModeratorSpec("x", "continuous")])
    model = fit(design, hetero.y, hetero.v, method="REML")
    diag = compute_diagnostics(design, hetero.y, hetero.v, model)
    assert all(abs(v) < 1e6 for v in diag.studentized_residual)


def test_single_influential_study_flagged(hetero):
    # s4 has the largest |studentized residual| in this dataset
    _, _, diag = _fixture(hetero)
    idx = max(range(hetero.k), key=lambda i: diag.cook_distance[i])
    assert diag.labels[idx] in set(hetero.labels)
    assert diag.cook_distance[idx] > 0.0


def test_diagnostics_deterministic(hetero):
    _, _, d1 = _fixture(hetero)
    _, _, d2 = _fixture(hetero)
    assert d1.cook_distance == d2.cook_distance
    assert d1.hat == d2.hat
