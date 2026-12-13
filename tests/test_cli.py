"""End-to-end tests for the command-line interface."""

from __future__ import annotations

import json

import pytest

from clinical_metareg import __version__
from clinical_metareg.cli import main


def _data(data_dir, name="continuous_hetero.csv"):
    return str(data_dir / name)


def test_analyze_runs(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x", "--method", "REML"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Meta-regression" in out
    assert "tau^2" in out


def test_analyze_knha_label(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x", "--knha"])
    assert rc == 0
    assert "Knapp-Hartung" in capsys.readouterr().out


def test_analyze_json_output(data_dir, tmp_path, capsys):
    out = tmp_path / "res.json"
    rc = main(
        ["analyze", "--data", _data(data_dir), "--mod", "x", "--method", "DL", "--json", str(out)]
    )
    assert rc == 0
    payload = json.loads(out.read_text())
    assert payload["method"] == "DL"
    assert "coefficients" in payload


def test_analyze_bubble_output(data_dir, tmp_path, capsys):
    out = tmp_path / "bubble.svg"
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x", "--bubble", str(out)])
    assert rc == 0
    assert out.read_text().startswith("<svg")


def test_analyze_methods_output(data_dir, tmp_path, capsys):
    out = tmp_path / "methods.md"
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x", "--methods", str(out)])
    assert rc == 0
    assert "meta-regression" in out.read_text().lower()


def test_analyze_diagnostics(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x", "--diagnostics"])
    assert rc == 0
    assert "Influence diagnostics" in capsys.readouterr().out


def test_analyze_permutations(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x", "--permutations", "15"])
    assert rc == 0
    assert "Permutation test" in capsys.readouterr().out


def test_analyze_label_column(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x", "--label", "study"])
    assert rc == 0


def test_analyze_multiple_mods(data_dir, capsys):
    rc = main(
        ["analyze", "--data", _data(data_dir, "multi.csv"), "--mod", "x", "--mod", "grp:categorical"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "grp[B]" in out


def test_analyze_categorical_only(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir, "categorical.csv"), "--mod", "grp:categorical"])
    assert rc == 0
    assert "grp[A]" not in capsys.readouterr().out  # reference level omitted


def test_analyze_missing_mod_errors(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir)])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_analyze_missing_file_errors(capsys):
    rc = main(["analyze", "--data", "/nope.csv", "--mod", "x"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_analyze_missing_column_errors(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "doesnotexist"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_analyze_bad_moderator_kind(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x:weird"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_analyze_invalid_method_exits(data_dir):
    with pytest.raises(SystemExit):
        main(["analyze", "--data", _data(data_dir), "--mod", "x", "--method", "NOPE"])


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert __version__ in out


def test_bubble_subcommand(data_dir, tmp_path, capsys):
    out = tmp_path / "b.svg"
    rc = main(["bubble", "--data", _data(data_dir), "--mod", "x", "--output", str(out)])
    assert rc == 0
    assert out.read_text().startswith("<svg")


def test_bubble_subcommand_title(data_dir, tmp_path):
    out = tmp_path / "b.svg"
    rc = main(
        ["bubble", "--data", _data(data_dir), "--mod", "x", "--output", str(out), "--title", "Hello"]
    )
    assert rc == 0
    assert "Hello" in out.read_text()


def test_bubble_subcommand_categorical_errors(data_dir, tmp_path, capsys):
    out = tmp_path / "b.svg"
    rc = main(
        ["bubble", "--data", _data(data_dir, "categorical.csv"), "--mod", "grp:categorical", "--output", str(out)]
    )
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_methods_subcommand_stdout(data_dir, capsys):
    rc = main(["methods", "--data", _data(data_dir), "--mod", "x"])
    assert rc == 0
    assert "meta-regression" in capsys.readouterr().out.lower()


def test_methods_subcommand_output(data_dir, tmp_path, capsys):
    out = tmp_path / "m.md"
    rc = main(["methods", "--data", _data(data_dir), "--mod", "x", "-o", str(out)])
    assert rc == 0
    assert out.exists()


def test_analyze_all_outputs(data_dir, tmp_path, capsys):
    j = tmp_path / "r.json"
    b = tmp_path / "b.svg"
    m = tmp_path / "m.md"
    rc = main(
        [
            "analyze",
            "--data",
            _data(data_dir),
            "--mod",
            "x",
            "--json",
            str(j),
            "--bubble",
            str(b),
            "--methods",
            str(m),
            "--diagnostics",
            "--permutations",
            "9",
        ]
    )
    assert rc == 0
    assert j.exists() and b.exists() and m.exists()


def test_analyze_confidence(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x", "--confidence", "0.9"])
    assert rc == 0


def test_analyze_method_choices_lowercase(data_dir, capsys):
    rc = main(["analyze", "--data", _data(data_dir), "--mod", "x", "--method", "dl"])
    assert rc == 0
    assert "DL" in capsys.readouterr().out
