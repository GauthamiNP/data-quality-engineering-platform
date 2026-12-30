"""Command line: profile, clean and validate files without the app."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .clean import PRESETS, build_plan, plan_from_dicts
from .config import Settings
from .export import bundle
from .ingest import load_path
from .metrics import show
from .pipeline import assess, run
from .rules import load_rules, rules_to_yaml, suggest_rules
from .validate import ENGINES, validate


def main(argv: list[str] | None = None) -> int:
    """Exit codes: 0 fine, 1 a rule of severity 'error' failed, 2 the command could not run."""
    args = _parser().parse_args(argv)
    try:
        return int(args.run(args))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dqp", description=__doc__)
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(name: str, handler: object, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument("file", help="CSV or JSON file")
        sub.add_argument(
            "--dates",
            choices=["leave", "day_first", "month_first"],
            default="leave",
            help="how to read dates like 03/04/2024 when the column does not settle it",
        )
        sub.set_defaults(run=handler)
        return sub

    command("profile", _profile, "Show column types, the quality score and the problems found.")
    cleaning = command("clean", _clean, "Repair a file and write the results to a folder.")
    how = cleaning.add_mutually_exclusive_group()
    how.add_argument("--preset", choices=list(PRESETS), default="recommended")
    how.add_argument("--plan", help="a cleaning_plan.json saved from an earlier run")
    cleaning.add_argument("--rules", help="YAML rules to check before and after")
    cleaning.add_argument("--out", default="dqp_output", help="output folder")
    checking = command("validate", _validate, "Check a file against rules. Exits 1 on failure.")
    checking.add_argument("--rules", required=True, help="YAML rules file")
    for sub in (cleaning, checking):
        sub.add_argument("--engine", choices=list(ENGINES), default="great_expectations")
    command("suggest-rules", _suggest, "Print draft rules as YAML for you to review.")
    return parser


def _settings(args: argparse.Namespace) -> Settings:
    return Settings(ambiguous_dates=args.dates)


def _profile(args: argparse.Namespace) -> int:
    dataset = load_path(args.file)
    result = assess(dataset.frame, _settings(args))
    s = result.scorecard
    print(f"{dataset.name}: {s.rows:,} rows, {s.columns} columns, quality {show(s.overall)}/100")
    for note in dataset.notes:
        print(f"  note: {note}")
    print("\nColumns")
    for p in result.profiles.values():
        print(f"  {p.name:<24} {p.type.kind:<9} {p.role:<11} {p.missing_pct:5.1f}% missing")
    print("\nProblems")
    for i in result.issues:
        print(f"  [{i.severity:<6}] {i.label}: {i.column or 'whole row'}. {i.explanation}")
    if not result.issues:
        print("  none found")
    return 0


def _clean(args: argparse.Namespace) -> int:
    dataset = load_path(args.file)
    settings = _settings(args)
    before = assess(dataset.frame, settings)
    if args.plan:
        saved = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        steps = saved.get("steps") if isinstance(saved, dict) else None
        if not isinstance(steps, list):
            raise ValueError("The plan file needs a 'steps' list.")
        plan = plan_from_dicts(steps)
    else:
        plan = build_plan(before.issues, before.profiles, args.preset)
    rules = load_rules(args.rules) if args.rules else []
    result = run(dataset, before, plan, rules, settings, args.engine)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, content in bundle(result).items():
        (out / name).write_bytes(content)
    b, a = before.scorecard, result.after.scorecard
    print(f"Quality {show(b.overall)} -> {show(a.overall)}")
    print(
        f"{result.cleaned.changes.height:,} cell changes, "
        f"{result.cleaned.removed_rows.height:,} rows removed"
    )
    print(f"Results are in {out}/")
    return _report(result.rules_after) if rules else 0


def _validate(args: argparse.Namespace) -> int:
    dataset = load_path(args.file)
    settings = _settings(args)
    return _report(validate(dataset.frame, load_rules(args.rules), None, settings, args.engine))


def _report(results: list) -> int:
    for r in results:
        detail = r.message or f"{len(r.failed_rows):,} of {r.checked:,} fail"
        print(f"  {r.status.upper():<6} [{r.rule.severity}] {r.rule.describe()} ({detail})")
    return int(any(r.status != "passed" and r.rule.severity == "error" for r in results))


def _suggest(args: argparse.Namespace) -> int:
    dataset = load_path(args.file)
    print(rules_to_yaml(suggest_rules(assess(dataset.frame, _settings(args)).profiles)), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
