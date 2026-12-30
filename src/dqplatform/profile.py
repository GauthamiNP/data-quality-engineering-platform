"""Describe a dataset column by column."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

import polars as pl

from .config import Settings
from .ingest import data_columns
from .typing_rules import (
    EMAIL,
    NUMERIC,
    TEMPORAL,
    URL,
    ColumnType,
    infer_type,
    is_missing,
    parse,
    stripped,
)

Role = Literal["identifier", "category", "email", "url", "measure", "time", "flag", "text", "empty"]
_ID_CAMEL = re.compile(r"[a-z](Id|ID)$")


@dataclass
class ColumnProfile:
    name: str
    type: ColumnType
    role: Role
    rows: int
    missing: int
    unique: int
    top_values: list[tuple[str, int]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def missing_pct(self) -> float:
        return 100 * self.missing / self.rows if self.rows else 0.0


def looks_like_id(name: str) -> bool:
    return bool(_ID_CAMEL.search(name)) or bool(
        re.search(r"(^|[\s_.-])(id|uuid|guid|key)$", name, re.IGNORECASE)
    )


def profile_column(
    frame: pl.DataFrame, column: str, settings: Settings, ctype: ColumnType | None = None
) -> ColumnProfile:
    ctype = ctype or infer_type(frame, column, settings)
    values = frame.filter(~is_missing(column, settings)).select(stripped(column))
    present = values.height
    counts = values[column].value_counts(sort=True) if present else None
    unique = counts.height if counts is not None else 0
    top = [(str(v), int(n)) for v, n in counts.head(10).iter_rows()] if counts is not None else []

    stats: dict[str, Any] = {}
    if present and ctype.kind in NUMERIC:
        s = values.select(parse(column, ctype))[column].drop_nulls().cast(pl.Float64)
        if len(s):
            stats = {
                "min": s.min(),
                "q1": s.quantile(0.25, "linear"),
                "median": s.median(),
                "mean": s.mean(),
                "q3": s.quantile(0.75, "linear"),
                "max": s.max(),
                "std": s.std(),
            }
    elif present and ctype.kind in TEMPORAL:
        s = values.select(parse(column, ctype))[column].drop_nulls()
        if len(s):
            stats = {"earliest": str(s.min()), "latest": str(s.max())}
    elif present:
        lengths = values[column].str.len_chars()
        stats = {"shortest": lengths.min(), "longest": lengths.max()}

    return ColumnProfile(
        name=column,
        type=ctype,
        role=_role(column, ctype, values, unique),
        rows=frame.height,
        missing=frame.height - present,
        unique=unique,
        top_values=top,
        stats=stats,
    )


def _role(column: str, ctype: ColumnType, values: pl.DataFrame, unique: int) -> Role:
    present = values.height
    if not present:
        return "empty"
    if looks_like_id(column) and unique / present >= 0.95:
        return "identifier"
    if ctype.kind in NUMERIC:
        return "measure"
    if ctype.kind in TEMPORAL:
        return "time"
    if ctype.kind == "boolean":
        return "flag"
    text = values[column]
    if text.str.contains(EMAIL).sum() / present >= 0.7:
        return "email"
    if text.str.contains(URL).sum() / present >= 0.7:
        return "url"
    if unique <= 200 and unique / present <= 0.2:
        return "category"
    return "text"


def profile_dataset(
    frame: pl.DataFrame,
    settings: Settings | None = None,
    types: dict[str, ColumnType] | None = None,
) -> dict[str, ColumnProfile]:
    """Profile every column. Pass ``types`` to hold types fixed when comparing two versions."""
    settings = settings or Settings()
    types = types or {}
    return {c: profile_column(frame, c, settings, types.get(c)) for c in data_columns(frame)}
