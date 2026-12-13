"""Python-only parity lock against reference values from R metafor.

These numbers were produced by R 4.6.1 metafor::rma with tight convergence
(threshold = 1e-12). They let the test-suite guard numerical parity even when R
is not installed; ``tests/r_verify.R`` performs the same comparison live.
"""

from __future__ import annotations

import pytest

from clinical_metareg.data import build_design, resolve_moderators
from clinical_metareg.estimators import fit

from helpers import load_dataset

TOL = 1e-8

# file -> (moderators, method, knha, tau2, beta, se, qe, qm_chi2, r2)
REFERENCE = [
    (
        "categorical.csv",
        ["grp:categorical"],
        "DL",
        False,
        0.0,
        [0.206623376623377, 0.388932178932179, 0.794530469530469],
        [0.0624187783932359, 0.0913266025895431, 0.0922577287358003],
        3.44584068709074,
        74.264978724206,
        100.0,
    ),
    (
        "multi.csv",
        ["x", "grp:categorical"],
        "DL",
        False,
        0.0,
        [0.147022014643749, 0.484963015773353, 0.35087917284512],
        [0.0787250831614907, 0.230229360914854, 0.174189196339506],
        9.39493181051987,
        61.4207160473692,
        100.0,
    ),
    (
        "multi.csv",
        ["x", "grp:categorical"],
        "REML",
        True,
        0.0,
        [0.147022014643749, 0.484963015773353, 0.35087917284512],
        [0.0696577305767337, 0.203712135312234, 0.154126532748211],
        9.39493181051987,
        78.4517234859683,
        100.0,
    ),
    (
        "twocont.csv",
        ["x1", "x2"],
        "DL",
        False,
        0.0,
        [0.439901739922515, 0.744026440091819, -0.332511666061576],
        [0.151211613019998, 0.128208663880301, 0.12504894386713],
        6.38200621742438,
        64.433641640465,
        100.0,
    ),
    (
        "continuous_lowhet.csv",
        ["x"],
        "DL",
        False,
        0.0,
        [0.527362982111035, -0.260123218446211],
        [0.13404501751351, 0.0943329274903975],
        6.11617361794831,
        7.60381624085503,
        100.0,
    ),
]


def _fit_case(file, mods, method, knha):
    names = [m.split(":")[0] for m in mods]
    ds = load_dataset(file, names)
    specs = resolve_moderators(ds, mods)
    design = build_design(ds, specs)
    return fit(design, ds.y, ds.v, method=method, knha=knha)


@pytest.mark.parametrize("case", REFERENCE, ids=lambda c: f"{c[0]}-{c[2]}-{'kh' if c[3] else 'z'}")
def test_tau2_parity(case):
    r = _fit_case(case[0], case[1], case[2], case[3])
    assert r.tau2 == pytest.approx(case[4], abs=TOL)


@pytest.mark.parametrize("case", REFERENCE, ids=lambda c: f"{c[0]}-{c[2]}-{'kh' if c[3] else 'z'}")
def test_beta_parity(case):
    r = _fit_case(case[0], case[1], case[2], case[3])
    assert len(r.beta) == len(case[5])
    for got, exp in zip(r.beta, case[5]):
        assert got == pytest.approx(exp, abs=TOL)


@pytest.mark.parametrize("case", REFERENCE, ids=lambda c: f"{c[0]}-{c[2]}-{'kh' if c[3] else 'z'}")
def test_se_parity(case):
    r = _fit_case(case[0], case[1], case[2], case[3])
    for got, exp in zip(r.se, case[6]):
        assert got == pytest.approx(exp, abs=TOL)


@pytest.mark.parametrize("case", REFERENCE, ids=lambda c: f"{c[0]}-{c[2]}-{'kh' if c[3] else 'z'}")
def test_qe_parity(case):
    r = _fit_case(case[0], case[1], case[2], case[3])
    assert r.q_e == pytest.approx(case[7], abs=TOL)


@pytest.mark.parametrize("case", REFERENCE, ids=lambda c: f"{c[0]}-{c[2]}-{'kh' if c[3] else 'z'}")
def test_qm_parity(case):
    r = _fit_case(case[0], case[1], case[2], case[3])
    assert r.q_m == pytest.approx(case[8], abs=1e-7)


@pytest.mark.parametrize("case", REFERENCE, ids=lambda c: f"{c[0]}-{c[2]}-{'kh' if c[3] else 'z'}")
def test_r2_parity(case):
    r = _fit_case(case[0], case[1], case[2], case[3])
    assert r.r2 == pytest.approx(case[9], abs=1e-7)


def test_multi_knha_f_statistic():
    r = _fit_case("multi.csv", ["x", "grp:categorical"], "REML", True)
    # F = chi-square / df, reported by metafor as the QM field under knha
    assert r.q_m_stat == pytest.approx(78.4517234859683 / 2, abs=1e-7)
