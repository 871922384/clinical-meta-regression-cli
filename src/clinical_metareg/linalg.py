"""Small dense linear-algebra routines implemented with the standard library.

Matrices are represented as lists of row lists (``list[list[float]]``).
Only the operations needed by the meta-regression engine are provided.
"""

from __future__ import annotations

from math import fsum


def zeros(n_rows: int, n_cols: int) -> list[list[float]]:
    """Return an ``n_rows`` by ``n_cols`` matrix of zeros."""
    return [[0.0] * n_cols for _ in range(n_rows)]


def eye(n: int) -> list[list[float]]:
    """Return the ``n`` by ``n`` identity matrix."""
    out = zeros(n, n)
    for i in range(n):
        out[i][i] = 1.0
    return out


def transpose(a: list[list[float]]) -> list[list[float]]:
    """Return the transpose of ``a``."""
    if not a:
        return []
    return [list(row) for row in zip(*a)]


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Matrix product ``a @ b``."""
    if not a or not b:
        raise ValueError("matmul requires non-empty matrices")
    n, m = len(a), len(a[0])
    m2, p = len(b), len(b[0])
    if m != m2:
        raise ValueError("incompatible matrix dimensions in matmul")
    out = zeros(n, p)
    for i in range(n):
        ai = a[i]
        oi = out[i]
        for k in range(m):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(p):
                oi[j] += aik * bk[j]
    return out


def matvec(a: list[list[float]], x: list[float]) -> list[float]:
    """Matrix-vector product ``a @ x``."""
    if len(a[0]) != len(x):
        raise ValueError("incompatible dimensions in matvec")
    return [fsum(ai[j] * x[j] for j in range(len(x))) for ai in a]


def dot(x: list[float], y: list[float]) -> float:
    """Euclidean dot product."""
    if len(x) != len(y):
        raise ValueError("vectors must have equal length")
    return fsum(xi * yi for xi, yi in zip(x, y))


def quadform(x: list[float], a: list[list[float]]) -> float:
    """Compute ``x' a x`` for a square matrix ``a``."""
    return dot(x, matvec(a, x))


def trace(a: list[list[float]]) -> float:
    """Trace of a square matrix."""
    return fsum(a[i][i] for i in range(len(a)))


def add(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Element-wise sum of two equally shaped matrices."""
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def sub(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Element-wise difference of two equally shaped matrices."""
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def scale(a: list[list[float]], factor: float) -> list[list[float]]:
    """Multiply every element of ``a`` by ``factor``."""
    return [[factor * value for value in row] for row in a]


def det(a: list[list[float]]) -> float:
    """Determinant via LU elimination with partial pivoting."""
    n = len(a)
    if n == 0:
        return 1.0
    lu = [list(row) for row in a]
    sign = 1.0
    result = 1.0
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(lu[r][col]))
        if lu[pivot][col] == 0.0:
            return 0.0
        if pivot != col:
            lu[col], lu[pivot] = lu[pivot], lu[col]
            sign = -sign
        pv = lu[col][col]
        result *= pv
        for row in range(col + 1, n):
            factor = lu[row][col] / pv
            if factor == 0.0:
                continue
            lr = lu[row]
            lc = lu[col]
            for j in range(col, n):
                lr[j] -= factor * lc[j]
    return sign * result


def solve(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Solve ``a X = b`` using Gauss-Jordan elimination with pivoting."""
    n = len(a)
    if n == 0:
        return []
    m = len(b[0])
    if len(b) != n:
        raise ValueError("right-hand side has incompatible shape")
    aug = [list(a[i]) + list(b[i]) for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-300:
            raise ZeroDivisionError("matrix is singular")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col] / pv
            if factor == 0.0:
                continue
            ar = aug[row]
            ac = aug[col]
            for j in range(col, n + m):
                ar[j] -= factor * ac[j]
    out = zeros(n, m)
    for i in range(n):
        pv = aug[i][i]
        for j in range(m):
            out[i][j] = aug[i][n + j] / pv
    return out


def inv(a: list[list[float]]) -> list[list[float]]:
    """Invert a square matrix."""
    return solve(a, eye(len(a)))


def solve_vec(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``a x = b`` for a vector right-hand side."""
    return [row[0] for row in solve(a, [[value] for value in b])]


def from_columns(columns: list[list[float]]) -> list[list[float]]:
    """Build a row-major matrix from a list of columns."""
    if not columns:
        return []
    return [list(row) for row in zip(*columns)]


def max_abs(a: list[list[float]]) -> float:
    """Largest absolute entry of a matrix."""
    return max((abs(value) for row in a for value in row), default=0.0)
