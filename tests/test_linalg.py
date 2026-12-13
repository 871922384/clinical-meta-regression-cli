"""Tests for the pure-Python dense linear algebra module."""

from __future__ import annotations

import math

import pytest

from clinical_metareg import linalg


def test_zeros_shape_and_values():
    m = linalg.zeros(3, 4)
    assert len(m) == 3 and len(m[0]) == 4
    assert all(v == 0.0 for row in m for v in row)


def test_zeros_zero_dimensions():
    assert linalg.zeros(0, 5) == []
    assert linalg.zeros(5, 0) == [[], [], [], [], []]


def test_eye_identity():
    m = linalg.eye(3)
    assert m == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def test_eye_zero():
    assert linalg.eye(0) == []


def test_transpose_basic():
    a = [[1, 2, 3], [4, 5, 6]]
    assert linalg.transpose(a) == [[1, 4], [2, 5], [3, 6]]


def test_transpose_empty():
    assert linalg.transpose([]) == []


def test_transpose_involution():
    a = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    assert linalg.transpose(linalg.transpose(a)) == a


def test_matmul_identity():
    a = [[1.0, 2.0], [3.0, 4.0]]
    assert linalg.matmul(a, linalg.eye(2)) == a


def test_matmul_known_product():
    a = [[1, 2], [3, 4]]
    b = [[5, 6], [7, 8]]
    assert linalg.matmul(a, b) == [[19, 22], [43, 50]]


def test_matmul_dimension_mismatch_raises():
    with pytest.raises(ValueError):
        linalg.matmul([[1, 2]], [[1, 2]])


def test_matmul_empty_raises():
    with pytest.raises(ValueError):
        linalg.matmul([], [[1.0]])


def test_matvec_known():
    a = [[1, 2], [3, 4]]
    assert linalg.matvec(a, [1, 1]) == [3, 7]


def test_matvec_dimension_mismatch():
    with pytest.raises(ValueError):
        linalg.matvec([[1, 2]], [1, 2, 3])


def test_dot_known():
    assert linalg.dot([1, 2, 3], [4, 5, 6]) == 32


def test_dot_length_mismatch():
    with pytest.raises(ValueError):
        linalg.dot([1, 2], [1, 2, 3])


def test_quadform_identity():
    assert linalg.quadform([1, 2], linalg.eye(2)) == 5


def test_trace():
    assert linalg.trace([[1, 2], [3, 4]]) == 5


def test_add_and_sub():
    a = [[1.0, 2.0], [3.0, 4.0]]
    b = [[5.0, 6.0], [7.0, 8.0]]
    assert linalg.add(a, b) == [[6, 8], [10, 12]]
    assert linalg.sub(b, a) == [[4, 4], [4, 4]]


def test_scale():
    assert linalg.scale([[1.0, 2.0]], 2.5) == [[2.5, 5.0]]


def test_det_identity():
    assert linalg.det(linalg.eye(4)) == pytest.approx(1.0)


def test_det_2x2():
    assert linalg.det([[1, 2], [3, 4]]) == pytest.approx(-2.0)


def test_det_singular():
    assert linalg.det([[1, 2], [2, 4]]) == pytest.approx(0.0)


def test_det_empty():
    assert linalg.det([]) == 1.0


def test_det_3x3():
    a = [[2, -3, 1], [2, 0, -1], [1, 4, 5]]
    assert linalg.det(a) == pytest.approx(49.0)


def test_solve_identity():
    a = [[2.0, 0.0], [0.0, 4.0]]
    sol = linalg.solve(a, [[2.0], [8.0]])
    assert sol[0][0] == pytest.approx(1.0)
    assert sol[1][0] == pytest.approx(2.0)


def test_solve_vec_matches_solve():
    a = [[3.0, 1.0], [1.0, 2.0]]
    b = [9.0, 8.0]
    x = linalg.solve_vec(a, b)
    # verify A x = b
    assert a[0][0] * x[0] + a[0][1] * x[1] == pytest.approx(9.0)
    assert a[1][0] * x[0] + a[1][1] * x[1] == pytest.approx(8.0)


def test_solve_singular_raises():
    with pytest.raises(ZeroDivisionError):
        linalg.solve([[1.0, 2.0], [2.0, 4.0]], [[1.0], [2.0]])


def test_solve_bad_rhs_shape():
    with pytest.raises(ValueError):
        linalg.solve([[1.0]], [[1.0], [2.0]])


def test_inv_product_is_identity():
    a = [[4.0, 7.0], [2.0, 6.0]]
    prod = linalg.matmul(a, linalg.inv(a))
    assert prod[0][0] == pytest.approx(1.0)
    assert prod[0][1] == pytest.approx(0.0, abs=1e-12)
    assert prod[1][0] == pytest.approx(0.0, abs=1e-12)
    assert prod[1][1] == pytest.approx(1.0)


def test_from_columns():
    assert linalg.from_columns([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]


def test_from_columns_empty():
    assert linalg.from_columns([]) == []


def test_max_abs():
    assert linalg.max_abs([[-1.0, 2.0], [-5.0, 0.0]]) == 5.0


def test_max_abs_empty():
    assert linalg.max_abs([]) == 0.0


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_inv_roundtrip_randomish(n):
    # deterministic, moderately conditioned matrix
    a = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            a[i][j] = 2.0 if i == j else 0.1 / (abs(i - j) + 1)
    inv = linalg.inv(a)
    prod = linalg.matmul(a, inv)
    for i in range(n):
        for j in range(n):
            expected = 1.0 if i == j else 0.0
            assert prod[i][j] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("value", [0.0, -1.0, 3.5, 1e6])
def test_scale_identity(value):
    a = [[value]]
    assert linalg.scale(a, 1.0) == a
