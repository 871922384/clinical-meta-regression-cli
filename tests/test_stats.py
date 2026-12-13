"""Tests for probability distributions and special functions."""

from __future__ import annotations

import math

import pytest

from clinical_metareg import stats


def test_gammaln_integer():
    assert stats.gammaln(1.0) == pytest.approx(0.0, abs=1e-12)
    assert stats.gammaln(5.0) == pytest.approx(math.log(24.0), rel=1e-12)


def test_gammaln_half():
    assert stats.gammaln(0.5) == pytest.approx(math.log(math.sqrt(math.pi)), rel=1e-12)


def test_gammaln_reflection():
    # Reflection: Gamma(x) Gamma(1-x) = pi / sin(pi x)
    x = 0.3
    lhs = stats.gammaln(x) + stats.gammaln(1.0 - x)
    rhs = math.log(math.pi / math.sin(math.pi * x))
    assert lhs == pytest.approx(rhs, rel=1e-10)


def test_betai_half_when_symmetric():
    assert stats.betai(2.0, 2.0, 0.5) == pytest.approx(0.5, abs=1e-12)


def test_betai_bounds():
    assert stats.betai(2.0, 3.0, 0.0) == 0.0
    assert stats.betai(2.0, 3.0, 1.0) == 1.0


def test_betai_monotonic():
    prev = 0.0
    for x in [0.1, 0.2, 0.3, 0.4, 0.6, 0.8]:
        val = stats.betai(2.0, 3.0, x)
        assert val >= prev
        prev = val


def test_inv_beta_roundtrip():
    x = 0.37
    a, b = 2.5, 3.5
    p = stats.betai(a, b, x)
    assert stats.inv_beta(p, a, b) == pytest.approx(x, rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("p", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_inv_beta_bounds(p):
    assert 0.0 <= stats.inv_beta(p, 2.0, 3.0) <= 1.0


def test_gammainc_lower_bounds():
    assert stats.gammainc_lower(2.0, 0.0) == 0.0


def test_gammainc_complementary():
    a, x = 3.0, 2.5
    assert stats.gammainc_lower(a, x) + stats.gammainc_upper(a, x) == pytest.approx(1.0)


def test_gammainc_exponential():
    # P(1, x) = 1 - exp(-x)
    assert stats.gammainc_lower(1.0, 2.0) == pytest.approx(1.0 - math.exp(-2.0), rel=1e-10)


def test_normal_pdf_peak():
    assert stats.normal_pdf(0.0) == pytest.approx(1.0 / math.sqrt(2 * math.pi))


def test_normal_cdf_half():
    assert stats.normal_cdf(0.0) == 0.5


def test_normal_cdf_known():
    assert stats.normal_cdf(1.959963984540054) == pytest.approx(0.975, abs=1e-10)


def test_normal_sf_complementary():
    assert stats.normal_sf(1.3) == pytest.approx(1.0 - stats.normal_cdf(1.3))


def test_normal_ppf_median():
    assert stats.normal_ppf(0.5) == 0.0


def test_normal_ppf_known():
    assert stats.normal_ppf(0.975) == pytest.approx(1.959963984540054, abs=1e-9)


def test_normal_ppf_infinities():
    assert stats.normal_ppf(0.0) == -math.inf
    assert stats.normal_ppf(1.0) == math.inf


@pytest.mark.parametrize("p", [0.001, 0.01, 0.1, 0.5, 0.9, 0.99])
def test_normal_roundtrip(p):
    assert stats.normal_cdf(stats.normal_ppf(p)) == pytest.approx(p, abs=1e-10)


def test_t_cdf_median():
    assert stats.t_cdf(0.0, 5) == 0.5


def test_t_cdf_known():
    # P(T <= 2, df=10) ~ 0.963306
    assert stats.t_cdf(2.0, 10) == pytest.approx(0.963306, abs=1e-5)


def test_t_cdf_symmetry():
    assert stats.t_cdf(-1.5, 8) == pytest.approx(1.0 - stats.t_cdf(1.5, 8), rel=1e-12)


def test_t_sf_complementary():
    assert stats.t_sf(1.2, 7) == pytest.approx(1.0 - stats.t_cdf(1.2, 7))


def test_t_ppf_known():
    assert stats.t_ppf(0.975, 10) == pytest.approx(2.2281388519862744, abs=1e-9)


def test_t_ppf_cauchy_is_t1():
    assert stats.t_ppf(0.975, 1) == pytest.approx(12.7062047361747, rel=1e-9)


def test_t_ppf_median():
    assert stats.t_ppf(0.5, 12) == 0.0


def test_t_cdf_bad_df():
    with pytest.raises(ValueError):
        stats.t_cdf(1.0, 0)


def test_t_ppf_bad_df():
    with pytest.raises(ValueError):
        stats.t_ppf(0.5, -1)


@pytest.mark.parametrize("p", [0.1, 0.25, 0.75, 0.9, 0.975])
def test_t_roundtrip(p):
    assert stats.t_cdf(stats.t_ppf(p, 9), 9) == pytest.approx(p, abs=1e-9)


def test_p_two_sided_t_known():
    assert stats.p_two_sided_t(2.2281388519862744, 10) == pytest.approx(0.05, abs=1e-10)


def test_p_two_sided_t_symmetric():
    assert stats.p_two_sided_t(-3.0, 6) == pytest.approx(stats.p_two_sided_t(3.0, 6))


def test_p_two_sided_z_known():
    assert stats.p_two_sided_z(1.959963984540054) == pytest.approx(0.05, abs=1e-10)


def test_chi2_cdf_known():
    assert stats.chi2_cdf(3.841458820694124, 1) == pytest.approx(0.95, abs=1e-9)


def test_chi2_sf_complementary():
    assert stats.chi2_sf(3.0, 4) == pytest.approx(1.0 - stats.chi2_cdf(3.0, 4), rel=1e-9)


def test_chi2_sf_zero():
    assert stats.chi2_sf(0.0, 3) == 1.0


def test_chi2_cdf_zero():
    assert stats.chi2_cdf(0.0, 3) == 0.0


def test_chi2_bad_df():
    with pytest.raises(ValueError):
        stats.chi2_cdf(1.0, 0)


def test_chi2_ppf_known():
    assert stats.chi2_ppf(0.95, 1) == pytest.approx(3.841458820694124, abs=1e-7)


def test_chi2_ppf_bounds():
    assert stats.chi2_ppf(0.0, 3) == 0.0
    assert stats.chi2_ppf(1.0, 3) == math.inf


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9, 0.99])
def test_chi2_roundtrip(p):
    assert stats.chi2_cdf(stats.chi2_ppf(p, 5), 5) == pytest.approx(p, rel=1e-6)


def test_f_cdf_known():
    # 0.95 quantile of F(2, 10) is ~4.102821
    assert stats.f_cdf(4.102821, 2, 10) == pytest.approx(0.95, abs=1e-5)


def test_f_sf_complementary():
    assert stats.f_sf(2.0, 3, 8) == pytest.approx(1.0 - stats.f_cdf(2.0, 3, 8), rel=1e-10)


def test_f_sf_zero():
    assert stats.f_sf(0.0, 2, 5) == 1.0


def test_f_cdf_zero():
    assert stats.f_cdf(0.0, 2, 5) == 0.0


def test_f_bad_df():
    with pytest.raises(ValueError):
        stats.f_cdf(1.0, 0, 5)


def test_f_ppf_known():
    assert stats.f_ppf(0.95, 1, 10) == pytest.approx(4.964602744, abs=1e-6)


@pytest.mark.parametrize("p", [0.1, 0.5, 0.9, 0.95])
def test_f_roundtrip(p):
    assert stats.f_cdf(stats.f_ppf(p, 3, 12), 3, 12) == pytest.approx(p, rel=1e-6)


def test_normal_crit_95():
    assert stats.normal_crit(0.95) == pytest.approx(1.959963984540054, abs=1e-9)


def test_normal_crit_bad():
    with pytest.raises(ValueError):
        stats.normal_crit(1.0)


def test_t_crit_95_10():
    assert stats.t_crit(0.95, 10) == pytest.approx(2.2281388519862744, abs=1e-9)


def test_t_crit_bad():
    with pytest.raises(ValueError):
        stats.t_crit(0.0, 10)
