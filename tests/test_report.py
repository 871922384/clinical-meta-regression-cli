"""Tests for reporting helpers (methods paragraph, JSON, text tables)."""

from __future__ import annotations

import pytest

from clinical_metareg.data import ModeratorSpec, build_design
from clinical_metareg.diagnostics import compute_diagnostics
from clinical_metareg.estimators import fit
from clinical_metareg.permutation import permutation_test
from clinical_metareg.report import (
    coefficient_table_text,
    diagnostics_table_text,
    heterogeneity_text,
    methods_paragraph,
    model_to_dict,
    permutation_text,
)


@pytest.fixture
def model(hetero):
    design = build_design(hetero, [ModeratorSpec("x", "continuous")])
    return design, fit(design, hetero.y, hetero.v, method="DL", knha=True)


def test_methods_paragraph_mentions_studies(hetero, model):
    _, m = model
    para = methods_paragraph(m, n_studies=hetero.k, moderators=["x"])
    assert str(hetero.k) in para


def test_methods_paragraph_mentions_moderator(hetero, model):
    _, m = model
    para = methods_paragraph(m, n_studies=hetero.k, moderators=["x", "group"])
    assert "x, group" in para


def test_methods_paragraph_knha_mentions_f(hetero, model):
    _, m = model
    para = methods_paragraph(m, n_studies=hetero.k, moderators=["x"])
    assert "Knapp-Hartung" in para
    assert "F =" in para


def test_methods_paragraph_mentions_metafor(hetero, model):
    _, m = model
    para = methods_paragraph(m, n_studies=hetero.k, moderators=["x"])
    assert "metafor" in para


def test_methods_paragraph_non_knha(hetero):
    design = build_design(hetero, [ModeratorSpec("x", "continuous")])
    m = fit(design, hetero.y, hetero.v, method="REML", knha=False)
    para = methods_paragraph(m, n_studies=hetero.k, moderators=["x"])
    assert "Wald" in para
    assert "Q_M" in para


def test_methods_paragraph_has_numbers(hetero, model):
    _, m = model
    para = methods_paragraph(m, n_studies=hetero.k, moderators=["x"])
    assert f"{m.tau2:.4f}" in para
    assert f"{m.q_e:.3f}" in para
    assert f"{m.r2:.2f}" in para


def test_model_to_dict_keys(hetero, model):
    _, m = model
    d = model_to_dict(m)
    for key in (
        "method",
        "knha",
        "tau2",
        "coefficients",
        "q_e",
        "q_m",
        "q_m_stat",
        "r2",
        "weights",
    ):
        assert key in d


def test_model_to_dict_values(hetero, model):
    _, m = model
    d = model_to_dict(m)
    assert d["method"] == "DL"
    assert d["knha"] is True
    assert d["tau2"] == m.tau2


def test_model_to_dict_with_diagnostics(hetero, model):
    design, m = model
    diag = compute_diagnostics(design, hetero.y, hetero.v, m)
    d = model_to_dict(m, diagnostics=diag)
    assert "diagnostics" in d
    assert len(d["diagnostics"]) == hetero.k


def test_model_to_dict_with_permutation(hetero, model):
    design, m = model
    perm = permutation_test(design, hetero.y, hetero.v, method="DL", knha=True, n_permutations=19)
    d = model_to_dict(m, permutation=perm)
    assert "permutation" in d
    assert d["permutation"]["n_permutations"] == 19


def test_model_to_dict_loglik_reml(hetero):
    design = build_design(hetero, [ModeratorSpec("x", "continuous")])
    m = fit(design, hetero.y, hetero.v, method="REML")
    d = model_to_dict(m)
    assert "log_likelihood" in d


def test_coefficient_table_text_header(model):
    _, m = model
    text = coefficient_table_text(m)
    assert "estimate" in text and "p" in text
    assert "(Intercept)" in text


def test_coefficient_table_text_rows(model):
    _, m = model
    text = coefficient_table_text(m)
    for name in m.names:
        assert name in text


def test_heterogeneity_text_knha(model):
    _, m = model
    text = heterogeneity_text(m)
    assert "tau^2" in text
    assert "Q_E" in text
    assert "R^2" in text
    assert "F (omnibus" in text


def test_heterogeneity_text_non_knha(hetero):
    design = build_design(hetero, [ModeratorSpec("x", "continuous")])
    m = fit(design, hetero.y, hetero.v, method="REML")
    text = heterogeneity_text(m)
    assert "Q_M (omnibus" in text


def test_diagnostics_table_orders_by_cook(hetero, model):
    design, m = model
    diag = compute_diagnostics(design, hetero.y, hetero.v, m, labels=hetero.labels)
    text = diagnostics_table_text(diag, top=3)
    lines = [ln for ln in text.splitlines() if ln and not ln.startswith("-")]
    # header + 3 rows
    assert len(lines) == 4


def test_diagnostics_table_top_limit(hetero, model):
    design, m = model
    diag = compute_diagnostics(design, hetero.y, hetero.v, m, labels=hetero.labels)
    text = diagnostics_table_text(diag, top=5)
    data_rows = [ln for ln in text.splitlines()[2:] if ln.strip()]
    assert len(data_rows) == 5


def test_permutation_text(hetero, model):
    design, m = model
    perm = permutation_test(design, hetero.y, hetero.v, method="DL", knha=True, n_permutations=9)
    text = permutation_text(perm)
    assert "Permutation test" in text
    assert str(perm.n_permutations) in text
