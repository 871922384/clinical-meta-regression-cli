"""Dataset loading and design-matrix construction for meta-regression."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence


class DataError(ValueError):
    """Raised when an input dataset or moderator specification is invalid."""


@dataclass(frozen=True)
class Study:
    """One study-level observation."""

    label: str
    yi: float
    vi: float
    moderators: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModeratorSpec:
    """A moderator to include in the design matrix."""

    name: str
    kind: str  # "continuous" or "categorical"
    levels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ("continuous", "categorical"):
            raise DataError(f"unknown moderator kind: {self.kind!r}")


@dataclass
class Design:
    """Design matrix plus bookkeeping."""

    x: list[list[float]]
    names: list[str]
    specs: list[ModeratorSpec]
    intercept: bool = True
    term_indices: dict[str, list[int]] = field(default_factory=dict)

    @property
    def k(self) -> int:
        return len(self.x)

    @property
    def p(self) -> int:
        return len(self.names)


@dataclass
class Dataset:
    """Validated study-level dataset."""

    studies: list[Study]
    yi_column: str = "yi"
    vi_column: str = "vi"

    @property
    def y(self) -> list[float]:
        return [study.yi for study in self.studies]

    @property
    def v(self) -> list[float]:
        return [study.vi for study in self.studies]

    @property
    def labels(self) -> list[str]:
        return [study.label for study in self.studies]

    @property
    def k(self) -> int:
        return len(self.studies)


def _parse_float(value: str, description: str) -> float:
    text = (value or "").strip()
    if not text:
        raise DataError(f"missing value for {description}")
    try:
        number = float(text)
    except ValueError as exc:
        raise DataError(f"non-numeric value {value!r} for {description}") from exc
    if not math.isfinite(number):
        raise DataError(f"non-finite value {value!r} for {description}")
    return number


def load_csv(
    path: str,
    *,
    yi_column: str = "yi",
    vi_column: str = "vi",
    label_column: str | None = None,
    moderators: Iterable[str] = (),
) -> Dataset:
    """Load a CSV file with study-level effect sizes and sampling variances.

    ``moderators`` names are only used to validate that the requested columns
    exist; the actual coding is resolved later by :func:`build_design`.
    """
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise DataError("input file has no header row")
            fields = [name.strip() for name in reader.fieldnames]
            reader.fieldnames = fields
            missing = [
                column
                for column in (yi_column, vi_column, *moderators)
                if column not in fields
            ]
            if missing:
                raise DataError("missing required column(s): " + ", ".join(sorted(set(missing))))
            studies: list[Study] = []
            for row_number, row in enumerate(reader, start=2):
                if row is None or not any((value or "").strip() for value in row.values()):
                    continue
                yi = _parse_float(row.get(yi_column, ""), f"{yi_column} on line {row_number}")
                vi = _parse_float(row.get(vi_column, ""), f"{vi_column} on line {row_number}")
                if vi <= 0.0:
                    raise DataError(f"sampling variance must be positive on line {row_number}")
                if label_column is not None:
                    label = (row.get(label_column) or "").strip()
                    if not label:
                        raise DataError(f"empty study label on line {row_number}")
                else:
                    label = str(len(studies) + 1)
                values = {name: (row.get(name) or "").strip() for name in moderators}
                studies.append(Study(label=label, yi=yi, vi=vi, moderators=values))
    except FileNotFoundError as exc:
        raise DataError(f"input file not found: {path}") from exc

    if len(studies) < 3:
        raise DataError("at least three studies are required")
    return Dataset(studies=studies, yi_column=yi_column, vi_column=vi_column)


def parse_moderator_spec(raw: str) -> tuple[str, str | None]:
    """Split ``name:kind`` CLI syntax into its parts.

    ``kind`` may be ``continuous``, ``categorical`` or omitted.
    """
    text = raw.strip()
    if not text:
        raise DataError("empty moderator specification")
    if ":" in text:
        name, kind = text.rsplit(":", 1)
        kind = kind.strip().lower()
        if kind not in ("continuous", "categorical"):
            raise DataError(
                f"unknown moderator kind {kind!r} (expected 'continuous' or 'categorical')"
            )
        if not name.strip():
            raise DataError("empty moderator name")
        return name.strip(), kind
    return text, None


def _looks_numeric(values: Sequence[str]) -> bool:
    for value in values:
        try:
            number = float(value)
        except ValueError:
            return False
        if not math.isfinite(number):
            return False
    return True


def resolve_moderators(
    dataset: Dataset, raw_specs: Sequence[str]
) -> list[ModeratorSpec]:
    """Resolve CLI moderator specifications against the loaded dataset."""
    if not raw_specs:
        raise DataError("at least one moderator is required")
    seen: set[str] = set()
    specs: list[ModeratorSpec] = []
    for raw in raw_specs:
        name, kind = parse_moderator_spec(raw)
        if name in seen:
            raise DataError(f"duplicate moderator: {name}")
        seen.add(name)
        values = []
        for study in dataset.studies:
            if name not in study.moderators:
                raise DataError(f"moderator column not loaded: {name}")
            value = study.moderators[name]
            if value == "":
                raise DataError(
                    f"missing value for moderator {name!r} in study {study.label}"
                )
            values.append(value)
        if kind is None:
            kind = "continuous" if _looks_numeric(values) else "categorical"
        if kind == "continuous":
            for study in dataset.studies:
                _parse_float(study.moderators[name], f"moderator {name!r}")
            specs.append(ModeratorSpec(name=name, kind="continuous"))
        else:
            levels = tuple(sorted(set(values)))
            if len(levels) < 2:
                raise DataError(f"categorical moderator {name!r} needs at least two levels")
            specs.append(ModeratorSpec(name=name, kind="categorical", levels=levels))
    return specs


def build_design(
    dataset: Dataset, specs: Sequence[ModeratorSpec], *, intercept: bool = True
) -> Design:
    """Build the row-major design matrix.

    Continuous moderators contribute one column. Categorical moderators use
    reference coding: the alphabetically first level is the reference and the
    remaining levels each contribute one column (R's default factor coding).
    """
    if not specs:
        raise DataError("at least one moderator is required")
    names: list[str] = []
    if intercept:
        names.append("(Intercept)")
    term_indices: dict[str, list[int]] = {}
    for spec in specs:
        idx: list[int] = []
        if spec.kind == "continuous":
            idx.append(len(names))
            names.append(spec.name)
        else:
            for level in spec.levels[1:]:
                idx.append(len(names))
                names.append(f"{spec.name}[{level}]")
        term_indices[spec.name] = idx

    rows: list[list[float]] = []
    for study in dataset.studies:
        row: list[float] = [1.0] if intercept else []
        for spec in specs:
            raw = study.moderators.get(spec.name, "")
            if spec.kind == "continuous":
                row.append(_parse_float(raw, f"moderator {spec.name!r}"))
            else:
                # Reference coding: reference level contributes no column.
                for level in spec.levels[1:]:
                    row.append(1.0 if raw == level else 0.0)
        rows.append(row)

    k, p = len(rows), len(names)
    if k <= p:
        raise DataError(
            f"the model has k={k} studies and p={p} parameters; "
            "residual degrees of freedom must be positive"
        )
    return Design(x=rows, names=names, specs=list(specs), intercept=intercept, term_indices=term_indices)


def build_intercept_only_design(dataset: Dataset) -> Design:
    """Design matrix for the null (intercept-only) model."""
    return Design(
        x=[[1.0] for _ in dataset.studies],
        names=["(Intercept)"],
        specs=[],
        intercept=True,
        term_indices={},
    )
