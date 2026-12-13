"""Helper functions shared across test modules."""

from __future__ import annotations

import pathlib

from clinical_metareg.data import (
    Dataset,
    ModeratorSpec,
    Study,
    build_design,
    load_csv,
    resolve_moderators,
)

DATA_DIR = pathlib.Path(__file__).parent / "data"


def load_dataset(name: str, moderators, label: str = "study") -> Dataset:
    return load_csv(
        str(DATA_DIR / name),
        label_column=label,
        moderators=list(moderators),
    )


def hetero_dataset() -> Dataset:
    return load_dataset("continuous_hetero.csv", ["x"])


def lowhet_dataset() -> Dataset:
    return load_dataset("continuous_lowhet.csv", ["x"])


def categorical_design():
    ds = load_dataset("categorical.csv", ["grp"])
    specs = resolve_moderators(ds, ["grp:categorical"])
    return ds, build_design(ds, specs)


def multi_design():
    ds = load_dataset("multi.csv", ["x", "grp"])
    specs = resolve_moderators(ds, ["x", "grp:categorical"])
    return ds, build_design(ds, specs)


def twocont_design():
    ds = load_dataset("twocont.csv", ["x1", "x2"])
    specs = resolve_moderators(ds, ["x1", "x2"])
    return ds, build_design(ds, specs)


def make_dataset(rows):
    """Build a Dataset from ``(label, yi, vi, {moderator: value})`` tuples."""
    studies = [
        Study(label, float(yi), float(vi), dict(mods))
        for (label, yi, vi, mods) in rows
    ]
    return Dataset(studies=studies)


def design_from(rows, specs):
    ds = make_dataset(rows)
    return ds, build_design(ds, specs)


def cont_spec(name: str = "x") -> ModeratorSpec:
    return ModeratorSpec(name=name, kind="continuous")


def cat_spec(name: str, levels) -> ModeratorSpec:
    return ModeratorSpec(name=name, kind="categorical", levels=tuple(levels))
