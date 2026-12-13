"""Tests for the FE / DL / REML meta-regression estimators."""

from __future__ import annotations

import math

import pytest

from clinical_metareg.data import ModeratorSpec, build_design, build_intercept_only_design
from clinical_metareg.estimators import EstimatorError, fit, fit_null

from helpers import categorical_design, cont_spec, multi_design, twocont_design

# Reference values computed with R 4.6.1 metafor::rma on
# tests/data/continuous_hetero.csv (REML at the exact optimum).
REF = {
    "FE": {
        "tau2": 0.0,
        "beta": [0.0878340068202803, 0.884616522269973],
        "se": [0.0730361089437325, 0.116798913701438],
        "qe": 13.4525646821283,
        "qm": 57.363083175761,
        "r2": 79.5421241092687,
    },
    "DL": {
        "tau2": 0.00100102585007664,
        "beta": [0.0873094737823411, 0.887531241567075],
        "se": [0.0746559419400003, 0.11914036704858],
        "qe": 13.4525646821283,
        "qm": 55.4944346398642,
        "r2": 99.1319637187449,
        "tau2_null": 0.115320738509831,
    },
    "REML": {
        "tau2": 0.00445903680856572,  # exact base-R REML optimum
    },
}

DL_KNHA = {
    "se": [0.0744598387456335, 0.118827413974128],
    "stat": [1.17257135192844, 7.46907815195167],
    "p": [0.26200716367046, 4.70340441151387e-06],
    "qm_chi2": 55.7871284399618,
    "qm_f": 55.7871284399618,  # df=1
}


def _design(ds, specs=None):
    specs = specs or [ModeratorSpec("x", "continuous")]
    return build_design(ds, specs)


def _fit_hetero(ds, method, knha=False):
    return fit(_design(ds), ds.y, ds.v, method=method, knha=knha)


@pytest.mark.parametrize("method", ["FE", "DL"])
def test_reference_tau2(hetero, method):
    r = _fit_hetero(hetero, method)
    assert r.tau2 == pytest.approx(REF[method]["tau2"], abs=1e-12)


def test_reml_tau2_matches_exact_optimum(hetero):
    r = _fit_hetero(hetero, "REML")
    assert r.tau2 == pytest.approx(REF["REML"]["tau2"], abs=1e-8)


@pytest.mark.parametrize("method", ["FE", "DL"])
def test_reference_beta(hetero, method):
    r = _fit_hetero(hetero, method)
    for got, exp in zip(r.beta, REF[method]["beta"]):
        assert got == pytest.approx(exp, abs=1e-8)


@pytest.mark.parametrize("method", ["FE", "DL"])
def test_reference_se(hetero, method):
    r = _fit_hetero(hetero, method)
    for got, exp in zip(r.se, REF[method]["se"]):
        assert got == pytest.approx(exp, abs=1e-8)


@pytest.mark.parametrize("method", ["FE", "DL"])
def test_reference_qe(hetero, method):
    r = _fit_hetero(hetero, method)
    assert r.q_e == pytest.approx(REF[method]["qe"], abs=1e-8)


@pytest.mark.parametrize("method", ["FE", "DL"])
def test_reference_qm(hetero, method):
    r = _fit_hetero(hetero, method)
    assert r.q_m == pytest.approx(REF[method]["qm"], abs=1e-7)


@pytest.mark.parametrize("method", ["FE", "DL"])
def test_reference_r2(hetero, method):
    r = _fit_hetero(hetero, method)
    assert r.r2 == pytest.approx(REF[method]["r2"], abs=1e-7)


def test_reference_tau2_null_dl(hetero):
    r = _fit_hetero(hetero, "DL")
    assert r.tau2_null == pytest.approx(REF["DL"]["tau2_null"], abs=1e-8)


def test_qe_constant_across_methods(hetero):
    values = [_fit_hetero(hetero, m).q_e for m in ("FE", "DL", "REML")]
    assert values[0] == pytest.approx(values[1], abs=1e-12)
    assert values[1] == pytest.approx(values[2], abs=1e-12)


@pytest.mark.parametrize("i", [0, 1])
def test_dl_knha_se(hetero, i):
    r = _fit_hetero(hetero, "DL", knha=True)
    assert r.se[i] == pytest.approx(DL_KNHA["se"][i], abs=1e-8)


@pytest.mark.parametrize("i", [0, 1])
def test_dl_knha_statistic(hetero, i):
    r = _fit_hetero(hetero, "DL", knha=True)
    assert r.statistic[i] == pytest.approx(DL_KNHA["stat"][i], abs=1e-7)


@pytest.mark.parametrize("i", [0, 1])
def test_dl_knha_pvalue(hetero, i):
    r = _fit_hetero(hetero, "DL", knha=True)
    assert r.p_values[i] == pytest.approx(DL_KNHA["p"][i], rel=1e-7, abs=1e-12)


def test_dl_knha_qm(hetero):
    r = _fit_hetero(hetero, "DL", knha=True)
    assert r.q_m == pytest.approx(DL_KNHA["qm_chi2"], abs=1e-7)


def test_knha_uses_t_and_df(hetero):
    r = _fit_hetero(hetero, "DL", knha=True)
    assert r.test == "t"
    assert r.df == hetero.k - 2


def test_non_knha_uses_z(hetero):
    r = _fit_hetero(hetero, "DL", knha=False)
    assert r.test == "z"


def test_knha_qm_f_equals_chi2_over_df(multi):
    ds, design = multi_design()
    r = fit(design, ds.y, ds.v, method="REML", knha=True)
    assert r.q_m_df == 2
    assert r.q_m_stat == pytest.approx(r.q_m / 2, rel=1e-12)
    assert r.q_m_stat_name == "F"


def test_qm_stat_name_non_knha(multi):
    ds, design = multi_design()
    r = fit(design, ds.y, ds.v, method="REML", knha=False)
    assert r.q_m_stat_name == "Q_M"
    assert r.q_m_stat == pytest.approx(r.q_m)


@pytest.mark.parametrize("method", ["FE", "DL", "REML"])
@pytest.mark.parametrize("knha", [False, True])
def test_ci_ordering(hetero, method, knha):
    r = _fit_hetero(hetero, method, knha=knha)
    for lo, b, hi in zip(r.ci_low, r.beta, r.ci_high):
        assert lo < b < hi


@pytest.mark.parametrize("method", ["FE", "DL", "REML"])
@pytest.mark.parametrize("knha", [False, True])
def test_weights_match_formula(hetero, method, knha):
    r = _fit_hetero(hetero, method, knha=knha)
    for w, vi in zip(r.weights, hetero.v):
        assert w == pytest.approx(1.0 / (vi + r.tau2))


@pytest.mark.parametrize("method", ["FE", "DL", "REML"])
def test_pvalues_in_unit_interval(hetero, method):
    r = _fit_hetero(hetero, method)
    assert all(0.0 <= p <= 1.0 for p in r.p_values)


@pytest.mark.parametrize("method", ["FE", "DL", "REML"])
def test_vcov_symmetric_positive(hetero, method):
    r = _fit_hetero(hetero, method)
    p = r.p
    for a in range(p):
        assert r.vcov[a][a] > 0.0
        for b in range(p):
            assert r.vcov[a][b] == pytest.approx(r.vcov[b][a], abs=1e-12)


def test_reml_loglik_finite(hetero):
    r = _fit_hetero(hetero, "REML")
    assert r.log_likelihood is not None
    assert math.isfinite(r.log_likelihood)


def test_fit_null_reml_positive(hetero):
    t2 = fit_null(hetero.y, hetero.v, method="REML")
    assert t2 == pytest.approx(0.121871023293353, abs=1e-6)


def test_fit_null_dl(hetero):
    t2 = fit_null(hetero.y, hetero.v, method="DL")
    assert t2 == pytest.approx(0.115320738509831, abs=1e-8)


def test_fit_null_fe_zero(hetero):
    assert fit_null(hetero.y, hetero.v, method="FE") == 0.0


def test_unknown_method_raises(hetero):
    with pytest.raises(EstimatorError):
        _fit_hetero(hetero, "XYZ")


def test_bad_confidence_raises(hetero):
    with pytest.raises(EstimatorError):
        fit(_design(hetero), hetero.y, hetero.v, method="REML", confidence=1.5)


def test_non_positive_variance_raises(hetero):
    v = list(hetero.v)
    v[0] = 0.0
    with pytest.raises(EstimatorError):
        fit(_design(hetero), hetero.y, v, method="REML")


def test_length_mismatch_raises(hetero):
    with pytest.raises(EstimatorError):
        fit(_design(hetero), hetero.y[:-1], hetero.v, method="REML")


def test_too_few_observations_for_parameters():
    from clinical_metareg.data import Design

    # k=2, p=2 -> no residual df; the fit guard raises even though
    # build_design would already reject this via its own check.
    design = Design(x=[[1.0, 1.0], [1.0, 2.0]], names=["(Intercept)", "x"], specs=[])
    with pytest.raises(EstimatorError):
        fit(design, [0.1, 0.2], [0.02, 0.03], method="REML")


def test_collinear_moderators_raise():
    from helpers import make_dataset

    ds = make_dataset(
        [
            ("a", 0.1, 0.02, {"x1": "1", "x2": "1"}),
            ("b", 0.2, 0.03, {"x1": "2", "x2": "2"}),
            ("c", 0.3, 0.02, {"x1": "3", "x2": "3"}),
            ("d", 0.4, 0.03, {"x1": "4", "x2": "4"}),
        ]
    )
    design = build_design(ds, [ModeratorSpec("x1", "continuous"), ModeratorSpec("x2", "continuous")])
    with pytest.raises(EstimatorError):
        fit(design, ds.y, ds.v, method="REML")


def test_lowhet_tau2_zero(lowhet):
    design = _design(lowhet)
    for method in ("DL", "REML"):
        r = fit(design, lowhet.y, lowhet.v, method=method)
        assert r.tau2 == 0.0


def test_lowhet_rounds_to_fe(lowhet):
    design = _design(lowhet)
    fe = fit(design, lowhet.y, lowhet.v, method="FE")
    dl = fit(design, lowhet.y, lowhet.v, method="DL")
    for a, b in zip(fe.beta, dl.beta):
        assert a == pytest.approx(b, abs=1e-9)


def test_categorical_model_fits():
    ds, design = categorical_design()
    assert design.names == ["(Intercept)", "grp[B]", "grp[C]"]
    r = fit(design, ds.y, ds.v, method="REML")
    assert len(r.beta) == 3
    assert r.q_m_df == 2
    assert all(se > 0 for se in r.se)


def test_multi_moderator_model_fits():
    ds, design = multi_design()
    r = fit(design, ds.y, ds.v, method="REML", knha=True)
    assert design.names == ["(Intercept)", "x", "grp[B]"]
    assert r.q_m_df == 2
    assert r.df == ds.k - 3


def test_two_continuous_model_fits():
    ds, design = twocont_design()
    r = fit(design, ds.y, ds.v, method="DL")
    assert design.names == ["(Intercept)", "x1", "x2"]
    assert r.q_m_df == 2
    assert r.tau2 >= 0.0


@pytest.mark.parametrize("method", ["FE", "DL", "REML"])
def test_tau2_nonnegative(hetero, method):
    assert _fit_hetero(hetero, method).tau2 >= 0.0


@pytest.mark.parametrize("method", ["FE", "DL", "REML"])
def test_coefficient_table_shape(hetero, method):
    r = _fit_hetero(hetero, method)
    table = r.coefficient_table
    assert len(table) == r.p
    assert set(table[0]) == {"name", "estimate", "se", "statistic", "p_value", "ci_low", "ci_high"}


def test_method_uppercased(hetero):
    r = fit(_design(hetero), hetero.y, hetero.v, method="reml")
    assert r.method == "REML"


def test_qe_df(hetero):
    r = _fit_hetero(hetero, "REML")
    assert r.q_e_df == hetero.k - 2


def test_i2_res_range(hetero):
    r = _fit_hetero(hetero, "DL")
    assert 0.0 <= r.i2_res <= 100.0
