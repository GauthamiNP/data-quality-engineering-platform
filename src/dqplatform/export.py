"""Write cleaned data, the change log and the audit report."""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
from jinja2 import Environment, PackageLoader, StrictUndefined

from . import __version__
from .clean import STRATEGIES, plan_to_dicts
from .config import ROW, Settings
from .detect import LABELS
from .ingest import data_columns
from .metrics import MEANING, WEIGHTS, show
from .pipeline import Assessment, Run
from .rules import rules_to_yaml
from .typing_rules import parse
from .validate import ENGINES, RuleResult

MAX_SAMPLE = 200


def typed_frame(assessment: Assessment, settings: Settings) -> pl.DataFrame:
    """Give each column its real type, but only where every value fits. Nothing is lost here:
    a column with a value that does not fit stays text."""
    columns = []
    for name in data_columns(assessment.frame):
        ctype = assessment.profiles[name].type
        if ctype.kind in ("text", "empty"):
            columns.append(assessment.frame[name])
            continue
        parsed = assessment.frame.select(parse(name, ctype))[name]
        lossless = parsed.null_count() == assessment.frame[name].null_count()
        columns.append(parsed if lossless else assessment.frame[name])
    return pl.DataFrame(columns)


def to_csv(assessment: Assessment) -> bytes:
    """CSV keeps the text exactly as audited, with no reformatting on the way out."""
    return assessment.frame.drop(ROW).write_csv().encode()


def to_json(assessment: Assessment, settings: Settings) -> bytes:
    typed = typed_frame(assessment, settings)
    rows = typed.with_columns(
        pl.col(pl.Date).dt.strftime("%Y-%m-%d"),
        pl.col(pl.Datetime).dt.strftime("%Y-%m-%dT%H:%M:%S%.f"),
    ).to_dicts()
    return json.dumps(rows, ensure_ascii=False, indent=2).encode()


def to_parquet(assessment: Assessment, settings: Settings) -> bytes:
    buffer = io.BytesIO()
    typed_frame(assessment, settings).write_parquet(buffer)
    return buffer.getvalue()


def removed_rows_csv(run: Run) -> bytes:
    frame = run.cleaned.removed_rows
    return (
        frame.select(pl.col(ROW).alias("source_row"), "reason", *data_columns(run.before.frame))
        .write_csv()
        .encode()
    )


def audit_dict(run: Run, created: datetime | None = None) -> dict[str, Any]:
    """The machine-readable audit report."""
    created = created or datetime.now(UTC)
    return {
        "report_version": 1,
        "tool_version": __version__,
        "created_utc": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "name": run.dataset.name,
            "format": run.dataset.format,
            "sha256": run.dataset.sha256,
            "size_bytes": run.dataset.size_bytes,
            "notes": run.dataset.notes,
        },
        "settings": asdict(run.settings),
        "scores": {
            "weights": WEIGHTS,
            "before": _rounded(asdict(run.before.scorecard)),
            "after": _rounded(asdict(run.after.scorecard)),
        },
        "issues_before": [_issue_dict(i) for i in run.before.issues],
        "issues_after": [_issue_dict(i) for i in run.after.issues],
        "plan": plan_to_dicts(run.cleaned.plan),
        "actions": [asdict(a) for a in run.cleaned.actions],
        "totals": {
            "cells_changed": run.cleaned.changes.height,
            "cells_filled_with_estimates": run.cleaned.filled_cells,
            "rows_removed": run.cleaned.removed_rows.height,
            "columns_removed": sum(a.columns_removed for a in run.cleaned.actions),
        },
        "validation": {
            "engine": ENGINES[run.engine],
            "before": [_rule_dict(r) for r in run.rules_before],
            "after": [_rule_dict(r) for r in run.rules_after],
        },
    }


def _issue_dict(issue: Any) -> dict[str, Any]:
    return {
        "kind": issue.kind,
        "label": issue.label,
        "column": issue.column,
        "severity": issue.severity,
        "count": issue.count,
        "percent_of_rows": round(issue.pct, 2),
        "explanation": issue.explanation,
        "impact": issue.impact,
        "examples": issue.examples,
        "first_rows": issue.rows[:20],
    }


def _rule_dict(result: RuleResult) -> dict[str, Any]:
    return {
        "rule": result.rule.to_dict(),
        "description": result.rule.describe(),
        "severity": result.rule.severity,
        "status": result.status,
        "checked": result.checked,
        "failed": len(result.failed_rows),
        "pass_rate": _floor(result.pass_rate),
        "first_failed_rows": result.failed_rows[:20],
        "examples": result.examples,
        "message": result.message,
    }


def _floor(value: float) -> float:
    """Round down, so that 99.996% never reads as a perfect 100."""
    return int(value * 100 + 1e-9) / 100


def _rounded(values: dict[str, Any]) -> dict[str, Any]:
    return {k: _floor(v) if isinstance(v, float) else v for k, v in values.items()}


def audit_html(run: Run, created: datetime | None = None) -> bytes:
    environment = Environment(
        loader=PackageLoader("dqplatform"),
        autoescape=True,  # file names and cell values come from strangers
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    environment.filters["pct"] = show
    changes = run.cleaned.changes
    page = environment.get_template("report.html.j2").render(
        a=audit_dict(run, created),
        meaning=MEANING,
        strategies=STRATEGIES,
        labels=LABELS,
        changes=changes.head(MAX_SAMPLE).to_dicts(),
        change_total=changes.height,
        rule_pairs=list(zip(run.rules_before, run.rules_after, strict=True)),
    )
    return page.encode()


def bundle(run: Run) -> dict[str, bytes]:
    """Every output file by name."""
    stem = Path(run.dataset.name).stem or "data"
    created = datetime.now(UTC)
    files = {
        f"{stem}_cleaned.csv": to_csv(run.after),
        f"{stem}_cleaned.json": to_json(run.after, run.settings),
        f"{stem}_cleaned.parquet": to_parquet(run.after, run.settings),
        "audit_report.html": audit_html(run, created),
        "audit_report.json": json.dumps(
            audit_dict(run, created), ensure_ascii=False, indent=2
        ).encode(),
        "change_log.csv": run.cleaned.changes.write_csv().encode(),
        "removed_rows.csv": removed_rows_csv(run),
        "cleaning_plan.json": json.dumps(
            {"steps": plan_to_dicts(run.cleaned.plan)}, ensure_ascii=False, indent=2
        ).encode(),
    }
    if run.rules_before:
        files["rules.yaml"] = rules_to_yaml([r.rule for r in run.rules_before]).encode()
    return files


def to_zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()
