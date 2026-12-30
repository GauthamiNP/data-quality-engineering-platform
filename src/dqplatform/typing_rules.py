"""Work out what each text column holds, and parse it.

All parsing is expressed as Polars expressions so that it stays vectorised on large files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import polars as pl

from .config import Settings

Kind = Literal["integer", "float", "boolean", "date", "datetime", "text", "empty"]
NUMERIC = ("integer", "float")
TEMPORAL = ("date", "datetime")

CURRENCIES = "$€£₹¥"
_PLAIN = r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$"
# 1,234,567.89 and the Indian grouping 12,34,567.89
_GROUPED = r"(\d{1,3}(,\d{2,3})*,\d{3}|\d+)(\.\d+)?"
_LEADING_ZERO = r"^[+-]?0\d+$"
_LONG_DIGITS = r"\d{16,}"

_YMD = r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}$"
_NUMERIC_DATE = r"^\d{1,2}[-/.]\d{1,2}[-/.]\d{4}$"
_DAY_NAME = r"^\d{1,2}[ -][A-Za-z]{3,9}[ -]\d{4}$"
_NAME_DAY = r"^[A-Za-z]{3,9} \d{1,2} \d{4}$"
_DATETIME = r"^(.+?)[T ]+(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s*(Z|[+-]\d{2}:?\d{2})?$"

EMAIL = r"^[A-Za-z0-9._%+'-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$"
URL = r"^https?://[^\s/$.?#][^\s]*$"

BOOLEAN_STYLES = {
    "true/false": ("true", "false"),
    "yes/no": ("yes", "no"),
    "y/n": ("y", "n"),
    "t/f": ("t", "f"),
}
_TRUE = [pair[0] for pair in BOOLEAN_STYLES.values()]
_FALSE = [pair[1] for pair in BOOLEAN_STYLES.values()]


@dataclass(frozen=True)
class ColumnType:
    """The inferred type, plus what is needed to parse the column the same way again."""

    kind: Kind
    currency: str | None = None
    day_first: bool = True
    # True when every numeric date could be read either way, such as 03/04/2024.
    ambiguous_dates: bool = False


def stripped(column: str) -> pl.Expr:
    return pl.col(column).str.strip_chars()


def is_missing(column: str, settings: Settings) -> pl.Expr:
    """Null, blank, or a placeholder such as N/A."""
    text = stripped(column)
    return (
        text.is_null() | (text == "") | text.str.to_lowercase().is_in(settings.tokens())
    ).fill_null(True)


def is_placeholder(column: str, settings: Settings) -> pl.Expr:
    """Present in the file, but standing in for a missing value."""
    return pl.col(column).is_not_null() & is_missing(column, settings)


def is_plain_number(column: str) -> pl.Expr:
    return stripped(column).str.contains(_PLAIN).fill_null(False)


def parse_number(column: str, ctype: ColumnType) -> pl.Expr:
    text = stripped(column)
    symbol = f"(?:{re.escape(ctype.currency)})?" if ctype.currency else ""
    formatted = rf"^[+-]?\s?{symbol}\s?[+-]?{_GROUPED}\s?{symbol}$"
    bare = text.str.replace_all(rf"[,\s{re.escape(CURRENCIES)}]", "")
    value = (
        pl.when(text.str.contains(_PLAIN))
        .then(text)
        .when(text.str.contains(formatted))
        .then(bare)
        .otherwise(None)
        .cast(pl.Float64, strict=False)
    )
    value = pl.when(value.is_finite()).then(value).otherwise(None)
    if ctype.kind == "integer":
        value = pl.when(value == value.round(0)).then(value).otherwise(None).cast(pl.Int64)
    return value


def parse_boolean(column: str) -> pl.Expr:
    text = stripped(column).str.to_lowercase()
    return (
        pl.when(text.is_in(_TRUE)).then(True).when(text.is_in(_FALSE)).then(False).otherwise(None)
    )


def _parse_date(text: pl.Expr, day_first: bool) -> pl.Expr:
    tidy = text.str.replace_all(r"[/.]", "-")
    words = text.str.replace_all(r"[,-]", " ").str.replace_all(r"\s+", " ")
    words = words.str.replace(r"(?i)\bsept\b", "Sep")
    order = "%d-%m-%Y" if day_first else "%m-%d-%Y"

    def gated(value: pl.Expr, pattern: str, fmt: str) -> pl.Expr:
        return (
            pl.when(value.str.contains(pattern))
            .then(value)
            .otherwise(None)
            .str.to_date(fmt, strict=False)
        )

    return pl.coalesce(
        gated(tidy, _YMD, "%Y-%m-%d"),
        gated(tidy, _NUMERIC_DATE, order),
        gated(words, _DAY_NAME, "%d %b %Y"),
        gated(words, _DAY_NAME, "%d %B %Y"),
        gated(words, _NAME_DAY, "%b %d %Y"),
        gated(words, _NAME_DAY, "%B %d %Y"),
    )


def _date_part(column: str) -> pl.Expr:
    text = stripped(column)
    return pl.coalesce(text.str.extract(_DATETIME, 1), text)


def _time_part(column: str) -> pl.Expr:
    return stripped(column).str.extract(_DATETIME, 2)


def parse_temporal(column: str, ctype: ColumnType) -> pl.Expr:
    """Dates stay dates. Timestamps carrying an offset are converted to UTC."""
    date = _parse_date(_date_part(column), ctype.day_first)
    time = _time_part(column)
    if ctype.kind == "date":
        return pl.when(time.is_null()).then(date).otherwise(None)
    pieces = time.str.split(":")
    hours = pieces.list.get(0, null_on_oob=True).cast(pl.Int64, strict=False)
    minutes = pieces.list.get(1, null_on_oob=True).cast(pl.Int64, strict=False)
    seconds = pieces.list.get(2, null_on_oob=True).cast(pl.Float64, strict=False).fill_null(0.0)
    offset = stripped(column).str.extract(_DATETIME, 3).str.replace("Z", "+00:00")
    digits = offset.str.replace_all(r"\D", "")
    offset_minutes = (
        digits.str.slice(0, 2).cast(pl.Int64, strict=False) * 60
        + digits.str.slice(2, 2).cast(pl.Int64, strict=False)
    ) * pl.when(offset.str.starts_with("-")).then(-1).otherwise(1)
    clock = (
        pl.duration(hours=hours, minutes=minutes)
        + (seconds * 1_000_000).round(0).cast(pl.Int64).cast(pl.Duration("us"))
        - pl.duration(minutes=offset_minutes.fill_null(0))
    )
    valid_clock = (hours < 24) & (minutes < 60) & (seconds < 60)
    base = date.cast(pl.Datetime("us"))
    return pl.when(time.is_null()).then(base).when(valid_clock).then(base + clock).otherwise(None)


def temporal_style(column: str) -> pl.Expr:
    """Name the written layout of a date, used to spot mixed layouts."""
    date = _date_part(column)
    style = (
        pl.when(date.str.contains(r"^\d{4}-\d{2}-\d{2}$"))
        .then(pl.lit("YYYY-MM-DD"))
        .when(date.str.contains(_YMD))
        .then(pl.lit("YYYY/M/D"))
        .when(date.str.contains(r"^\d{1,2}/\d{1,2}/\d{4}$"))
        .then(pl.lit("N/N/YYYY"))
        .when(date.str.contains(r"^\d{1,2}-\d{1,2}-\d{4}$"))
        .then(pl.lit("N-N-YYYY"))
        .when(date.str.contains(_NUMERIC_DATE))
        .then(pl.lit("N.N.YYYY"))
        .otherwise(pl.lit("month in words"))
    )
    offset = stripped(column).str.extract(_DATETIME, 3)
    return (
        style
        + pl.when(_time_part(column).is_null()).then(pl.lit("")).otherwise(pl.lit(" + time"))
        + pl.when(offset.is_null()).then(pl.lit("")).otherwise(pl.lit(" + offset"))
    )


def parse(column: str, ctype: ColumnType) -> pl.Expr:
    """Parse a column as its type. Values that do not fit become null."""
    if ctype.kind in NUMERIC:
        value = parse_number(column, ctype)
    elif ctype.kind == "boolean":
        value = parse_boolean(column)
    elif ctype.kind in TEMPORAL:
        value = parse_temporal(column, ctype)
    else:
        value = pl.col(column)
    return value.alias(column)


def infer_type(frame: pl.DataFrame, column: str, settings: Settings) -> ColumnType:
    values = frame.filter(~is_missing(column, settings)).select(column)
    total = values.height
    if total == 0:
        return ColumnType("empty")

    def share(expr: pl.Expr) -> float:
        return values.select(expr.is_not_null().sum()).item() / total

    if share(parse_boolean(column)) >= settings.type_threshold:
        return ColumnType("boolean")

    text = values.select(stripped(column))[column]
    keeps_digits = (
        text.str.contains(_LEADING_ZERO).any()
        or text.str.replace_all(r"[,.]", "").str.contains(_LONG_DIGITS).any()
    )
    if not keeps_digits:  # zip codes and card numbers must not become numbers
        found = text.str.extract(f"([{CURRENCIES}])").drop_nulls().unique().to_list()
        currency = found[0] if len(found) == 1 else None
        number = ColumnType("float", currency=currency)
        if share(parse_number(column, number)) >= settings.type_threshold:
            parsed = values.filter(parse_number(column, number).is_not_null())
            decimals = parsed.select(stripped(column).str.contains(r"[.eE]").any()).item()
            return ColumnType("float" if decimals else "integer", currency=currency)

    day_first, ambiguous = _date_order(values, column, settings)
    stamp = ColumnType("datetime", day_first=day_first, ambiguous_dates=ambiguous)
    if share(parse_temporal(column, stamp)) >= settings.type_threshold:
        has_time = values.select(_time_part(column).is_not_null().any()).item()
        kind: Kind = "datetime" if has_time else "date"
        return ColumnType(kind, day_first=day_first, ambiguous_dates=ambiguous)
    return ColumnType("text")


def _date_order(values: pl.DataFrame, column: str, settings: Settings) -> tuple[bool, bool]:
    """Decide day/month order from values where only one reading is possible."""
    numeric = values.select(_date_part(column).alias("d")).filter(
        pl.col("d").str.contains(_NUMERIC_DATE)
    )["d"]
    if numeric.is_empty():
        return True, False
    first = numeric.str.extract(r"^(\d+)", 1).cast(pl.Int64)
    second = numeric.str.extract(r"^\d+[-/.](\d+)", 1).cast(pl.Int64)
    day_votes = int((first > 12).sum())
    month_votes = int((second > 12).sum())
    if day_votes == month_votes:
        if settings.ambiguous_dates == "leave":
            return True, True
        return settings.ambiguous_dates == "day_first", False
    return day_votes > month_votes, False
