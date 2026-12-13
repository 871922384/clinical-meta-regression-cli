"""Emit Python meta-regression results for the R cross-verification script.

Reads ``tests/r_verify_cases.tsv`` and prints one tab-separated record per
quantity so that ``tests/r_verify.R`` (which has no JSON dependency) can parse
the values without any third-party package.
"""

from __future__ import annotations

import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
for candidate in (_ROOT / "src", _ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from clinical_metareg.data import build_design, load_csv, resolve_moderators  # noqa: E402
from clinical_metareg.estimators import fit  # noqa: E402

DATA_DIR = _ROOT / "tests" / "data"
CASES = _ROOT / "tests" / "r_verify_cases.tsv"


def main() -> int:
    lines = CASES.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].split("\t")
    for raw in lines[1:]:
        if not raw.strip():
            continue
        row = dict(zip(header, raw.split("\t")))
        file = row["file"]
        mods = row["mods"]
        method = row["method"]
        knha = row["knha"] == "knha"
        specs_raw = mods.split(",")
        names = [spec.split(":")[0] for spec in specs_raw]

        dataset = load_csv(
            str(DATA_DIR / file),
            label_column="study" if "study" in _columns(DATA_DIR / file) else None,
            moderators=names,
        )
        specs = resolve_moderators(dataset, specs_raw)
        design = build_design(dataset, specs)
        model = fit(design, dataset.y, dataset.v, method=method, knha=knha)

        case_id = f"{file}|{mods}|{method}|{row['knha']}"
        _emit(case_id, "tau2", -1, model.tau2)
        for i, value in enumerate(model.beta):
            _emit(case_id, "beta", i, value)
        for i, value in enumerate(model.se):
            _emit(case_id, "se", i, value)
        _emit(case_id, "qe", -1, model.q_e)
        _emit(case_id, "qm_chi", -1, model.q_m if model.q_m is not None else float("nan"))
        _emit(case_id, "r2", -1, model.r2)
        if method == "REML":
            _emit(case_id, "loglik", -1, model.log_likelihood or 0.0)
    return 0


def _columns(path: pathlib.Path) -> set[str]:
    with open(path, encoding="utf-8-sig") as handle:
        first = handle.readline()
    return {name.strip() for name in first.strip().split(",")}


def _emit(case_id: str, quantity: str, index: int, value: float) -> None:
    print(f"{case_id}\t{quantity}\t{index}\t{float(value)!r}")


if __name__ == "__main__":
    raise SystemExit(main())
