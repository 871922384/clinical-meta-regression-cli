"""Tests for dataset loading and design-matrix construction."""

from __future__ import annotations

import pytest

from clinical_metareg.data import (
    DataError,
    Dataset,
    ModeratorSpec,
    Study,
    build_design,
    build_intercept_only_design,
    load_csv,
    parse_moderator_spec,
    resolve_moderators,
)

from helpers import make_dataset


def _write(tmp_path, text, name="d.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_load_csv_reads_values(data_dir):
    ds = load_csv(
        str(data_dir / "continuous_hetero.csv"),
        label_column="study",
        moderators=["x"],
    )
    assert ds.k == 15
    assert ds.labels[0] == "s1"
    assert ds.y[0] == pytest.approx(0.10)
    assert ds.v[0] == pytest.approx(0.02)
    assert ds.studies[0].moderators["x"] == "0.0"


def test_load_csv_default_labels(data_dir):
    ds = load_csv(str(data_dir / "continuous_hetero.csv"), moderators=["x"])
    assert ds.labels[0] == "1"
    assert ds.labels[14] == "15"


def test_load_csv_missing_file():
    with pytest.raises(DataError):
        load_csv("/nonexistent/file.csv", moderators=["x"])


def test_load_csv_missing_column(tmp_path):
    path = _write(tmp_path, "a,b\n1,2\n3,4\n5,6\n")
    with pytest.raises(DataError):
        load_csv(path, yi_column="yi", vi_column="vi")


def test_load_csv_non_numeric(tmp_path):
    text = "yi,vi,x\n0.1,0.02,1\nabc,0.03,2\n0.2,0.02,3\n"
    path = _write(tmp_path, text)
    with pytest.raises(DataError):
        load_csv(path, moderators=["x"])


def test_load_csv_non_positive_variance(tmp_path):
    text = "yi,vi,x\n0.1,0.0,1\n0.2,0.03,2\n0.3,0.02,3\n"
    path = _write(tmp_path, text)
    with pytest.raises(DataError):
        load_csv(path, moderators=["x"])


def test_load_csv_missing_label(tmp_path):
    text = "study,yi,vi,x\n,0.1,0.02,1\ns2,0.2,0.03,2\ns3,0.3,0.02,3\n"
    path = _write(tmp_path, text)
    with pytest.raises(DataError):
        load_csv(path, label_column="study", moderators=["x"])


def test_load_csv_skips_blank_lines(tmp_path):
    text = "yi,vi,x\n0.1,0.02,1\n\n0.2,0.03,2\n0.3,0.02,3\n"
    path = _write(tmp_path, text)
    ds = load_csv(path, moderators=["x"])
    assert ds.k == 3


def test_load_csv_too_few_studies(tmp_path):
    text = "yi,vi,x\n0.1,0.02,1\n0.2,0.03,2\n"
    path = _write(tmp_path, text)
    with pytest.raises(DataError):
        load_csv(path, moderators=["x"])


def test_load_csv_handles_bom(tmp_path):
    text = "\ufeffyi,vi,x\n0.1,0.02,1\n0.2,0.03,2\n0.3,0.02,3\n"
    path = _write(tmp_path, text)
    ds = load_csv(path, moderators=["x"])
    assert ds.k == 3


def test_load_csv_trims_header_whitespace(tmp_path):
    text = " yi , vi , x \n0.1,0.02,1\n0.2,0.03,2\n0.3,0.02,3\n"
    path = _write(tmp_path, text)
    ds = load_csv(path, moderators=["x"])
    assert ds.k == 3


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("x", ("x", None)),
        ("x:continuous", ("x", "continuous")),
        ("x:categorical", ("x", "categorical")),
        ("x:CONTINUOUS", ("x", "continuous")),
        ("a:b:continuous", ("a:b", "continuous")),
    ],
)
def test_parse_moderator_spec(raw, expected):
    assert parse_moderator_spec(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "x:foo", ":continuous"])
def test_parse_moderator_spec_errors(raw):
    with pytest.raises(DataError):
        parse_moderator_spec(raw)


def test_resolve_moderators_auto_continuous():
    ds = make_dataset(
        [("a", 0.1, 0.02, {"x": "1.0"}), ("b", 0.2, 0.03, {"x": "2.0"}), ("c", 0.3, 0.02, {"x": "3.0"})]
    )
    specs = resolve_moderators(ds, ["x"])
    assert specs[0].kind == "continuous"


def test_resolve_moderators_auto_categorical():
    ds = make_dataset(
        [("a", 0.1, 0.02, {"g": "A"}), ("b", 0.2, 0.03, {"g": "B"}), ("c", 0.3, 0.02, {"g": "A"})]
    )
    specs = resolve_moderators(ds, ["g"])
    assert specs[0].kind == "categorical"
    assert specs[0].levels == ("A", "B")


def test_resolve_moderators_missing_value():
    ds = make_dataset(
        [("a", 0.1, 0.02, {"x": "1.0"}), ("b", 0.2, 0.03, {"x": ""}), ("c", 0.3, 0.02, {"x": "3.0"})]
    )
    with pytest.raises(DataError):
        resolve_moderators(ds, ["x"])


def test_resolve_moderators_duplicate():
    ds = make_dataset(
        [("a", 0.1, 0.02, {"x": "1.0"}), ("b", 0.2, 0.03, {"x": "2.0"}), ("c", 0.3, 0.02, {"x": "3.0"})]
    )
    with pytest.raises(DataError):
        resolve_moderators(ds, ["x", "x"])


def test_resolve_moderators_single_level_categorical():
    ds = make_dataset(
        [("a", 0.1, 0.02, {"g": "A"}), ("b", 0.2, 0.03, {"g": "A"}), ("c", 0.3, 0.02, {"g": "A"})]
    )
    with pytest.raises(DataError):
        resolve_moderators(ds, ["g:categorical"])


def test_resolve_moderators_column_not_loaded():
    ds = make_dataset(
        [("a", 0.1, 0.02, {}), ("b", 0.2, 0.03, {}), ("c", 0.3, 0.02, {})]
    )
    with pytest.raises(DataError):
        resolve_moderators(ds, ["x"])


def test_resolve_moderators_empty():
    ds = make_dataset([("a", 0.1, 0.02, {"x": "1"})])
    with pytest.raises(DataError):
        resolve_moderators(ds, [])


def test_build_design_continuous():
    ds = make_dataset(
        [("a", 0.1, 0.02, {"x": "1.0"}), ("b", 0.2, 0.03, {"x": "2.0"}), ("c", 0.3, 0.02, {"x": "3.0"})]
    )
    design = build_design(ds, [ModeratorSpec("x", "continuous")])
    assert design.names == ["(Intercept)", "x"]
    assert design.x == [[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]
    assert design.k == 3 and design.p == 2
    assert design.term_indices["x"] == [1]


def test_build_design_categorical_reference_coding():
    ds = make_dataset(
        [
            ("a", 0.1, 0.02, {"g": "A"}),
            ("b", 0.2, 0.03, {"g": "B"}),
            ("c", 0.3, 0.02, {"g": "C"}),
            ("d", 0.4, 0.03, {"g": "A"}),
        ]
    )
    spec = ModeratorSpec("g", "categorical", levels=("A", "B", "C"))
    design = build_design(ds, [spec])
    # reference level A -> no column; B, C get dummy columns
    assert design.names == ["(Intercept)", "g[B]", "g[C]"]
    assert design.x[0] == [1.0, 0.0, 0.0]
    assert design.x[1] == [1.0, 1.0, 0.0]
    assert design.x[2] == [1.0, 0.0, 1.0]


def test_build_design_multiple_moderators():
    ds = make_dataset(
        [
            ("a", 0.1, 0.02, {"x": "1.0", "g": "A"}),
            ("b", 0.2, 0.03, {"x": "2.0", "g": "B"}),
            ("c", 0.3, 0.02, {"x": "3.0", "g": "A"}),
            ("d", 0.4, 0.03, {"x": "4.0", "g": "B"}),
        ]
    )
    specs = [
        ModeratorSpec("x", "continuous"),
        ModeratorSpec("g", "categorical", levels=("A", "B")),
    ]
    design = build_design(ds, specs)
    assert design.names == ["(Intercept)", "x", "g[B]"]
    assert design.term_indices["g"] == [2]


def test_build_design_no_intercept():
    ds = make_dataset(
        [("a", 0.1, 0.02, {"x": "1.0"}), ("b", 0.2, 0.03, {"x": "2.0"}), ("c", 0.3, 0.02, {"x": "3.0"})]
    )
    design = build_design(ds, [ModeratorSpec("x", "continuous")], intercept=False)
    assert design.names == ["x"]
    assert design.x == [[1.0], [2.0], [3.0]]


def test_build_design_too_few_studies():
    ds = make_dataset(
        [("a", 0.1, 0.02, {"x": "1.0"}), ("b", 0.2, 0.03, {"x": "2.0"})]
    )
    with pytest.raises(DataError):
        build_design(ds, [ModeratorSpec("x", "continuous")])


def test_build_design_empty_specs():
    ds = make_dataset([("a", 0.1, 0.02, {"x": "1"})])
    with pytest.raises(DataError):
        build_design(ds, [])


def test_build_intercept_only_design():
    ds = make_dataset(
        [("a", 0.1, 0.02, {}), ("b", 0.2, 0.03, {}), ("c", 0.3, 0.02, {})]
    )
    design = build_intercept_only_design(ds)
    assert design.names == ["(Intercept)"]
    assert design.x == [[1.0], [1.0], [1.0]]


def test_dataset_properties():
    ds = Dataset(
        studies=[
            Study("a", 0.1, 0.02, {"x": "1"}),
            Study("b", 0.2, 0.03, {"x": "2"}),
        ]
    )
    assert ds.y == [0.1, 0.2]
    assert ds.v == [0.02, 0.03]
    assert ds.labels == ["a", "b"]
    assert ds.k == 2
