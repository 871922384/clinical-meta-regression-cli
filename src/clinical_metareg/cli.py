"""Command-line interface for clinical-metareg."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .bubble import bubble_svg
from .data import (
    DataError,
    build_design,
    load_csv,
    parse_moderator_spec,
    resolve_moderators,
)
from .diagnostics import compute_diagnostics
from .estimators import EstimatorError, fit
from .permutation import permutation_test
from .report import (
    coefficient_table_text,
    diagnostics_table_text,
    heterogeneity_text,
    methods_paragraph,
    model_to_dict,
    permutation_text,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-metareg",
        description=(
            "Meta-regression, mixed-effects moderator and bubble-plot CLI "
            "(FE / DL / REML, Knapp-Hartung, deterministic permutation tests)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"clinical-metareg {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", "-d", required=True, help="CSV file with study-level data")
        p.add_argument("--yi", default="yi", help="outcome column (default: yi)")
        p.add_argument("--vi", default="vi", help="sampling-variance column (default: vi)")
        p.add_argument("--label", default=None, help="optional study-label column")
        p.add_argument(
            "--mod",
            "-m",
            action="append",
            default=[],
            metavar="NAME[:KIND]",
            help="moderator column, optionally ':continuous' or ':categorical'",
        )
        p.add_argument(
            "--method",
            default="REML",
            choices=["FE", "DL", "REML", "fe", "dl", "reml"],
            help="tau^2 estimator (default: REML)",
        )
        p.add_argument("--knha", action="store_true", help="Knapp-Hartung adjustment")
        p.add_argument("--confidence", type=float, default=0.95, help="confidence level")

    p_analyze = sub.add_parser("analyze", help="fit a meta-regression model")
    add_common(p_analyze)
    p_analyze.add_argument("--json", default=None, help="write full results as JSON")
    p_analyze.add_argument("--bubble", default=None, help="write bubble plot SVG")
    p_analyze.add_argument("--bubble-moderator", default=None, help="moderator to plot")
    p_analyze.add_argument("--methods", default=None, help="write PRISMA methods paragraph")
    p_analyze.add_argument(
        "--permutations", type=int, default=0, help="number of permutations for Q_M (0=off)"
    )
    p_analyze.add_argument("--seed", type=int, default=20240501, help="permutation seed")
    p_analyze.add_argument("--diagnostics", action="store_true", help="print influence diagnostics")
    p_analyze.add_argument("--top", type=int, default=10, help="diagnostics rows to print")

    p_bubble = sub.add_parser("bubble", help="write only a bubble-plot SVG")
    add_common(p_bubble)
    p_bubble.add_argument("--output", "-o", required=True, help="output SVG path")
    p_bubble.add_argument("--bubble-moderator", default=None, help="moderator to plot")
    p_bubble.add_argument("--title", default=None, help="plot title")

    p_methods = sub.add_parser("methods", help="print a PRISMA methods paragraph")
    add_common(p_methods)
    p_methods.add_argument("--output", "-o", default=None, help="optional output file")

    return parser


def _prepare(args: argparse.Namespace):
    if not args.mod:
        raise DataError("at least one --mod is required")
    names = [parse_moderator_spec(raw)[0] for raw in args.mod]
    dataset = load_csv(
        args.data,
        yi_column=args.yi,
        vi_column=args.vi,
        label_column=args.label,
        moderators=names,
    )
    specs = resolve_moderators(dataset, args.mod)
    design = build_design(dataset, specs)
    return dataset, specs, design


def _run_analyze(args: argparse.Namespace) -> int:
    dataset, specs, design = _prepare(args)
    model = fit(
        design,
        dataset.y,
        dataset.v,
        method=args.method.upper(),
        knha=args.knha,
        confidence=args.confidence,
    )
    diagnostics = compute_diagnostics(
        design, dataset.y, dataset.v, model, labels=dataset.labels
    )

    print(f"Meta-regression ({model.method}{', Knapp-Hartung' if model.knha else ''})")
    print(f"Studies: {dataset.k}   Parameters: {model.p}   Residual df: {model.q_e_df}")
    print()
    print(coefficient_table_text(model))
    print()
    print(heterogeneity_text(model))

    perm = None
    if args.permutations and args.permutations > 0:
        perm = permutation_test(
            design,
            dataset.y,
            dataset.v,
            method=model.method,
            knha=model.knha,
            n_permutations=args.permutations,
            seed=args.seed,
        )
        print()
        print(permutation_text(perm))

    if args.diagnostics:
        print()
        print("Influence diagnostics (top by Cook's distance):")
        print(diagnostics_table_text(diagnostics, top=args.top))

    if args.bubble:
        svg = bubble_svg(
            design,
            dataset.y,
            dataset.v,
            model,
            labels=dataset.labels,
            moderator=args.bubble_moderator,
        )
        _write(args.bubble, svg)
        print(f"\nWrote bubble plot: {args.bubble}")

    if args.methods:
        mod_names = [spec.name for spec in specs]
        para = methods_paragraph(
            model, n_studies=dataset.k, moderators=mod_names, outcome=args.yi
        )
        _write(args.methods, para + "\n")
        print(f"Wrote methods paragraph: {args.methods}")

    if args.json:
        payload = model_to_dict(model, diagnostics=diagnostics, permutation=perm)
        _write(args.json, json.dumps(payload, indent=2, sort_keys=False) + "\n")
        print(f"Wrote JSON results: {args.json}")

    return 0


def _run_bubble(args: argparse.Namespace) -> int:
    dataset, _specs, design = _prepare(args)
    model = fit(
        design,
        dataset.y,
        dataset.v,
        method=args.method.upper(),
        knha=args.knha,
        confidence=args.confidence,
    )
    svg = bubble_svg(
        design,
        dataset.y,
        dataset.v,
        model,
        labels=dataset.labels,
        moderator=args.bubble_moderator,
        title=args.title,
    )
    _write(args.output, svg)
    print(f"Wrote bubble plot: {args.output}")
    return 0


def _run_methods(args: argparse.Namespace) -> int:
    dataset, specs, design = _prepare(args)
    model = fit(
        design,
        dataset.y,
        dataset.v,
        method=args.method.upper(),
        knha=args.knha,
        confidence=args.confidence,
    )
    para = methods_paragraph(
        model,
        n_studies=dataset.k,
        moderators=[spec.name for spec in specs],
        outcome=args.yi,
    )
    if args.output:
        _write(args.output, para + "\n")
        print(f"Wrote methods paragraph: {args.output}")
    else:
        print(para)
    return 0


def _write(path: str, text: str) -> None:
    Path(path).write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            return _run_analyze(args)
        if args.command == "bubble":
            return _run_bubble(args)
        if args.command == "methods":
            return _run_methods(args)
    except (DataError, EstimatorError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error("unknown command")  # pragma: no cover
    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
