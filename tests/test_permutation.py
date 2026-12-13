"""Tests for the deterministic permutation test."""

from __future__ import annotations

import pytest

from clinical_metareg.data import ModeratorSpec, build_design, build_intercept_only_design
from clinical_metareg.permutation import (
    SplitMix64,
    permutation_q_m_values,
    permutation_test,
)


def _setup(ds):
    design = build_design(ds, [ModeratorSpec("x", "continuous")])
    return design


def test_permutation_deterministic(hetero):
    design = _setup(hetero)
    a = permutation_test(design, hetero.y, hetero.v, n_permutations=99)
    b = permutation_test(design, hetero.y, hetero.v, n_permutations=99)
    assert a.p_value == b.p_value
    assert a.n_exceed == b.n_exceed
    assert a.q_m == b.q_m


def test_permutation_p_in_range(hetero):
    design = _setup(hetero)
    res = permutation_test(design, hetero.y, hetero.v, n_permutations=99)
    assert 0.0 < res.p_value <= 1.0


def test_permutation_p_formula(hetero):
    design = _setup(hetero)
    res = permutation_test(design, hetero.y, hetero.v, n_permutations=99)
    assert res.p_value == pytest.approx((1 + res.n_exceed) / (1 + 99))


def test_permutation_exceed_bounded(hetero):
    design = _setup(hetero)
    res = permutation_test(design, hetero.y, hetero.v, n_permutations=49)
    assert 0 <= res.n_exceed <= 49


def test_permutation_default_seed_recorded(hetero):
    design = _setup(hetero)
    res = permutation_test(design, hetero.y, hetero.v, n_permutations=19)
    assert res.seed == 20240501


def test_permutation_q_m_matches_model(hetero):
    from clinical_metareg.estimators import fit

    design = _setup(hetero)
    model = fit(design, hetero.y, hetero.v, method="REML")
    res = permutation_test(design, hetero.y, hetero.v, method="REML", n_permutations=19)
    assert res.q_m == pytest.approx(model.q_m)


def test_permutation_as_dict(hetero):
    design = _setup(hetero)
    res = permutation_test(design, hetero.y, hetero.v, n_permutations=19)
    d = res.as_dict()
    assert set(d) == {"q_m", "p_value", "n_permutations", "n_exceed", "seed"}


def test_permutation_requires_moderator(hetero):
    design = build_intercept_only_design(hetero)
    with pytest.raises(ValueError):
        permutation_test(design, hetero.y, hetero.v, n_permutations=9)


def test_permutation_bad_count(hetero):
    design = _setup(hetero)
    with pytest.raises(ValueError):
        permutation_test(design, hetero.y, hetero.v, n_permutations=0)


def test_permutation_q_m_values_length(hetero):
    design = _setup(hetero)
    values = permutation_q_m_values(design, hetero.y, hetero.v, n_permutations=29)
    assert len(values) == 29
    assert all(v >= 0.0 for v in values)


def test_strong_moderator_small_p(hetero):
    design = _setup(hetero)
    res = permutation_test(design, hetero.y, hetero.v, n_permutations=199)
    # the moderator is strong in this dataset -> observed Q_M is extreme
    assert res.p_value < 0.05


def test_no_moderator_values_error(hetero):
    design = build_intercept_only_design(hetero)
    with pytest.raises(ValueError):
        permutation_q_m_values(design, hetero.y, hetero.v, n_permutations=9)


def test_splitmix_deterministic():
    a = SplitMix64(123)
    b = SplitMix64(123)
    assert [a.next_u64() for _ in range(10)] == [b.next_u64() for _ in range(10)]


def test_splitmix_randbelow_range():
    rng = SplitMix64(7)
    for _ in range(100):
        v = rng.randbelow(17)
        assert 0 <= v < 17


def test_splitmix_randbelow_zero_raises():
    rng = SplitMix64(1)
    with pytest.raises(ValueError):
        rng.randbelow(0)


def test_splitmix_shuffle_is_permutation():
    rng = SplitMix64(42)
    values = [float(i) for i in range(20)]
    rng.shuffle(values)
    assert sorted(values) == [float(i) for i in range(20)]


def test_splitmix_shuffle_deterministic():
    r1 = SplitMix64(99)
    r2 = SplitMix64(99)
    a = list(range(30))
    b = list(range(30))
    r1.shuffle(a)
    r2.shuffle(b)
    assert a == b


def test_splitmix_different_seeds_differ():
    a = SplitMix64(1)
    b = SplitMix64(2)
    assert [a.next_u64() for _ in range(5)] != [b.next_u64() for _ in range(5)]
