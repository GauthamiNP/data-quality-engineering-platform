"""Turn issues into scores that can be compared before and after cleaning."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from .config import ROW
from .detect import Issue
from .ingest import data_columns

WEIGHTS = {"completeness": 0.30, "validity": 0.30, "consistency": 0.20, "uniqueness": 0.20}
MEANING = {
    "completeness": "cells that hold a real value",
    "validity": "values that fit their column's type and format",
    "consistency": "values written like the rest of their column",
    "uniqueness": "rows that are not repeats",
}
_VALIDITY = {"type_mismatch", "invalid_format"}
_CONSISTENCY = {"whitespace", "mixed_format", "label_variants", "possible_typos"}


@dataclass(frozen=True)
class Scorecard:
    rows: int
    columns: int
    missing_cells: int
    invalid_cells: int
    inconsistent_cells: int
    repeated_rows: int
    completeness: float
    validity: float
    consistency: float
    uniqueness: float
    overall: float


def score(frame: pl.DataFrame, issues: list[Issue]) -> Scorecard:
    """Score a frame from its issues.

    A cell with two consistency problems counts once. Outliers do not lower the score, because an
    extreme value is not necessarily a wrong one.
    """
    rows, columns = frame.height, len(data_columns(frame))
    cells = rows * columns
    empty_columns = sum(i.kind == "empty_column" for i in issues)
    missing = sum(i.count for i in issues if i.kind in ("missing", "empty_column"))
    missing += sum(i.count for i in issues if i.kind == "empty_rows") * (columns - empty_columns)
    present = cells - missing
    invalid = _distinct_cells(issues, _VALIDITY)
    inconsistent = _distinct_cells(issues, _CONSISTENCY)
    repeats = {r for i in issues if i.kind == "duplicate_rows" for r in i.rows}
    for issue in issues:
        if issue.kind == "duplicate_ids" and issue.column:
            # every row after the first with the same identifier is a repeat
            shared = frame.filter(pl.col(ROW).is_in(issue.rows))
            key = pl.col(issue.column).str.strip_chars()
            repeats |= set(shared.filter(~key.is_first_distinct())[ROW].to_list())

    parts = {
        "completeness": _share(present, cells),
        "validity": _share(present - invalid, present),
        "consistency": _share(present - inconsistent, present),
        "uniqueness": _share(rows - len(repeats), rows),
    }
    return Scorecard(
        rows=rows,
        columns=columns,
        missing_cells=missing,
        invalid_cells=invalid,
        inconsistent_cells=inconsistent,
        repeated_rows=len(repeats),
        overall=sum(WEIGHTS[k] * v for k, v in parts.items()),
        **parts,
    )


def show(value: float) -> str:
    """One decimal, rounded down, so that a nearly perfect score never reads as 100."""
    return f"{int(value * 10 + 1e-9) / 10:.1f}"


def _distinct_cells(issues: list[Issue], kinds: set[str]) -> int:
    return len({(i.column, r) for i in issues if i.kind in kinds for r in i.rows})


def _share(good: int, total: int) -> float:
    return 100 * good / total if total else 0.0
