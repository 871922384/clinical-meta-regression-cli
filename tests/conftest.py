"""Shared fixtures and helpers for the test-suite."""

from __future__ import annotations

import pathlib
import sys

import pytest

_TESTS_DIR = pathlib.Path(__file__).parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from helpers import (  # noqa: E402
    DATA_DIR,
    categorical_design,
    hetero_dataset,
    load_dataset,
    lowhet_dataset,
    make_dataset,
    multi_design,
    twocont_design,
)


@pytest.fixture
def hetero():
    return hetero_dataset()


@pytest.fixture
def lowhet():
    return lowhet_dataset()


@pytest.fixture
def categorical():
    return load_dataset("categorical.csv", ["grp"])


@pytest.fixture
def multi():
    return load_dataset("multi.csv", ["x", "grp"])


@pytest.fixture
def twocont():
    return load_dataset("twocont.csv", ["x1", "x2"])


@pytest.fixture
def data_dir():
    return DATA_DIR


@pytest.fixture
def make_ds():
    return make_dataset
