"""Find quality problems and explain them in plain language."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

import polars as pl

from .config import ROW, Settings
from .ingest import data_columns
from .profile import ColumnProfile, profile_dataset
from .typing_rules import (
    BOOLEAN_STYLES,
    EMAIL,
    NUMERIC,
    TEMPORAL,
    URL,
    is_missing,
    is_placeholder,
    is_plain_number,
    parse,
    stripped,
    temporal_style,
)

Severity = Literal["high", "medium", "low"]

LABELS = {
    "empty_rows": "Empty rows",
    "empty_column": "Empty column",
    "whitespace": "Stray whitespace",
    "placeholder": "Disguised missing values",
    "mixed_format": "Mixed formats",
    "label_variants": "Inconsistent labels",
    "possible_typos": "Possible typos",
    "type_mismatch": "Wrong data type",
    "invalid_format": "Malformed values",
    "duplicate_rows": "Duplicate rows",
    "duplicate_ids": "Repeated identifiers",
    "outliers": "Outliers",
    "missing": "Missing values",
    "constant": "Constant column",
}
TABLE = None  # the ``column`` of an issue that concerns whole rows


@dataclass
class Issue:
    kind: str
    column: str | None
    severity: Severity
    rows: list[int]
    total: int
    explanation: str
    impact: str
    examples: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.rows) != 1:
            self.explanation = self.explanation.replace("(s)", "s")

    @property
    def label(self) -> str:
        return LABELS[self.kind]

    @property
    def count(self) -> int:
        return len(self.rows)

    @property
    def pct(self) -> float:
        return 100 * self.count / self.total if self.total else 0.0

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.column or ''}"


# --- finders shared with the cleaner, so that detection and repair always agree ---------------


def empty_row_mask(frame: pl.DataFrame, settings: Settings) -> pl.Expr:
    return pl.all_horizontal([is_missing(c, settings) for c in data_columns(frame)])


def whitespace_mask(column: str) -> pl.Expr:
    text = pl.col(column)
    padded = (text != text.str.strip_chars()) & (text.str.strip_chars() != "")
    return (padded | text.str.strip_chars().str.contains(r"\s{2,}")).fill_null(False)


def format_mask(frame: pl.DataFrame, profile: ColumnProfile, settings: Settings) -> pl.Expr:
    """Cells that parse correctly but are not written like the rest of the column."""
    column, ctype = profile.name, profile.type
    never = pl.lit(False)
    parsed = ~is_missing(column, settings) & parse(column, ctype).is_not_null()
    if ctype.kind in NUMERIC:
        return parsed & ~is_plain_number(column)
    if ctype.kind == "boolean":
        text = stripped(column)
        styles = frame.filter(parsed).select(text.unique())[column].to_list()
        plain = [set(pair) for pair in BOOLEAN_STYLES.values()]
        plain += [{v.upper() for v in p} for p in plain] + [{v.title() for v in p} for p in plain]
        if any(set(styles) <= pair for pair in plain):
            return never
        return parsed & ~text.is_in(["true", "false"])
    if ctype.kind in TEMPORAL:
        layouts = frame.filter(parsed).select(temporal_style(column).alias("s"))["s"]
        if layouts.n_unique() <= 1:
            return never
        iso = "YYYY-MM-DD" if ctype.kind == "date" else "YYYY-MM-DD + time"
        return parsed & (temporal_style(column) != iso)
    return never


def label_map(frame: pl.DataFrame, profile: ColumnProfile, settings: Settings) -> dict[str, str]:
    """Map each spelling variant to the most frequent spelling of the same label."""
    if profile.type.kind != "text" or profile.role not in ("category", "text"):
        return {}
    present = profile.rows - profile.missing
    if not present or profile.unique > 2000 or profile.unique / present > 0.5:
        return {}
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for value, n in _label_counts(frame, profile.name, settings):
        groups[_fold(value)].append((value, n))
    mapping = {}
    for key, spellings in groups.items():
        if key and len(spellings) > 1:
            winner = max(spellings, key=lambda s: (s[1], not s[0].isupper(), s[0]))[0]
            mapping.update({value: winner for value, _ in spellings if value != winner})
    return mapping


def typo_map(frame: pl.DataFrame, profile: ColumnProfile, settings: Settings) -> dict[str, str]:
    """Map rare labels to a frequent label they nearly match."""
    if profile.role != "category" or profile.type.kind != "text":
        return {}
    totals: dict[str, int] = defaultdict(int)
    spelling: dict[str, tuple[str, int]] = {}
    members: dict[str, list[str]] = defaultdict(list)
    for value, n in _label_counts(frame, profile.name, settings):
        key = _fold(value)
        totals[key] += n
        members[key].append(value)
        if n > spelling.get(key, ("", 0))[1]:
            spelling[key] = (value, n)
    mapping: dict[str, str] = {}
    for rare, n in totals.items():
        if len(rare) < 5 or any(ch.isdigit() for ch in rare):
            continue
        best, best_score = None, settings.typo_similarity
        for common, m in totals.items():
            if m < 10 * n or common == rare:
                continue
            score = SequenceMatcher(None, rare, common).ratio()
            if score >= best_score:
                best, best_score = common, score
        if best:
            mapping.update({value: spelling[best][0] for value in members[rare]})
    return mapping


def _label_counts(frame: pl.DataFrame, column: str, settings: Settings) -> list[tuple[str, int]]:
    tidy = stripped(column).str.replace_all(r"\s+", " ")
    counts = (
        frame.filter(~is_missing(column, settings)).select(tidy)[column].value_counts(sort=True)
    )
    return sorted(((v, n) for v, n in counts.iter_rows()), key=lambda p: (-p[1], p[0]))


def _fold(value: str) -> str:
    folded = value.casefold().replace(".", "").replace("'", "").replace("\u2019", "")
    return " ".join(folded.replace("-", " ").replace("_", " ").split())


def type_mismatch_mask(profile: ColumnProfile, settings: Settings) -> pl.Expr:
    if profile.type.kind in ("text", "empty"):
        return pl.lit(False)
    return ~is_missing(profile.name, settings) & parse(profile.name, profile.type).is_null()


def invalid_format_mask(profile: ColumnProfile, settings: Settings) -> pl.Expr:
    pattern = {"email": EMAIL, "url": URL}.get(profile.role)
    if pattern is None:
        return pl.lit(False)
    column = profile.name
    return ~is_missing(column, settings) & ~stripped(column).str.contains(pattern)


def comparable(frame: pl.DataFrame, settings: Settings) -> pl.DataFrame:
    """Rows as they should be compared: trimmed, with every missing value alike."""
    return frame.select(
        ROW,
        *[
            pl.when(is_missing(c, settings)).then(None).otherwise(stripped(c)).alias(c)
            for c in data_columns(frame)
        ],
    )


def duplicate_rows(frame: pl.DataFrame, settings: Settings) -> list[int]:
    """Row numbers that repeat an earlier row. Empty rows are reported separately."""
    columns = data_columns(frame)
    view = comparable(frame.filter(~empty_row_mask(frame, settings)), settings)
    return view.filter(~pl.struct(columns).is_first_distinct())[ROW].to_list()


def duplicate_ids(frame: pl.DataFrame, column: str, settings: Settings) -> list[int]:
    """Rows sharing an identifier while differing elsewhere."""
    repeats = duplicate_rows(frame, settings)
    view = comparable(frame, settings).filter(
        ~pl.col(ROW).is_in(repeats) & pl.col(column).is_not_null()
    )
    return view.filter(pl.col(column).is_duplicated())[ROW].to_list()


def outlier_bounds(
    frame: pl.DataFrame, profile: ColumnProfile, settings: Settings
) -> tuple[float, float] | None:
    if profile.type.kind not in NUMERIC or profile.role == "identifier":
        return None
    s = frame.filter(~is_missing(profile.name, settings)).select(parse(profile.name, profile.type))
    values = s[profile.name].drop_nulls().cast(pl.Float64)
    if len(values) < 20 or values.n_unique() < 5:
        return None
    q1, q3 = values.quantile(0.25, "linear"), values.quantile(0.75, "linear")
    if q1 is None or q3 is None or q3 <= q1:
        return None
    spread = settings.iqr_multiplier * (q3 - q1)
    return q1 - spread, q3 + spread


def outlier_mask(profile: ColumnProfile, bounds: tuple[float, float], s: Settings) -> pl.Expr:
    value = parse(profile.name, profile.type)
    outside = (value < bounds[0]) | (value > bounds[1])
    return ~is_missing(profile.name, s) & outside.fill_null(False)


# --- the report --------------------------------------------------------------------------------


def detect_issues(
    frame: pl.DataFrame,
    profiles: dict[str, ColumnProfile] | None = None,
    settings: Settings | None = None,
) -> list[Issue]:
    settings = settings or Settings()
    profiles = profiles or profile_dataset(frame, settings)
    issues = _row_issues(frame, settings)
    empty = next((i.rows for i in issues if i.kind == "empty_rows"), [])
    for name in data_columns(frame):
        issues += _column_issues(frame, profiles[name], settings, empty)
    rank = {"high": 0, "medium": 1, "low": 2}
    return sorted(issues, key=lambda i: (rank[i.severity], -i.count, i.kind, i.column or ""))


def _row_issues(frame: pl.DataFrame, settings: Settings) -> list[Issue]:
    issues = []
    n = frame.height
    empty = frame.filter(empty_row_mask(frame, settings))[ROW].to_list()
    if empty:
        issues.append(
            Issue(
                "empty_rows", TABLE, "low", empty, n,
                f"{len(empty)} row(s) hold no data at all.",
                "They inflate row counts and lower completeness for every column.",
                [f"row {r}" for r in empty[:5]],
            )
        )  # fmt: skip
    repeats = duplicate_rows(frame, settings)
    if repeats:
        share = 100 * len(repeats) / n
        issues.append(
            Issue(
                "duplicate_rows", TABLE, "high" if share >= 5 else "medium", repeats, n,
                f"{len(repeats)} row(s) are exact copies of an earlier row, "
                f"ignoring surrounding spaces.",
                "Copies are counted twice in totals and averages.",
                [f"row {r}" for r in repeats[:5]],
            )
        )  # fmt: skip
    return issues


def _column_issues(
    frame: pl.DataFrame, p: ColumnProfile, settings: Settings, empty: list[int]
) -> list[Issue]:
    c, n = p.name, frame.height
    if p.role == "empty":
        return [
            Issue(
                "empty_column", c, "medium", frame[ROW].to_list(), n,
                f"'{c}' has no values in any row.",
                "It carries no information and usually means a field was lost upstream.",
            )
        ]  # fmt: skip

    issues: list[Issue] = []

    def add(
        kind: str,
        mask: pl.Expr,
        severity: Severity | None,
        explanation: str,
        impact: str,
        **details: Any,
    ) -> None:
        hit = frame.filter(mask)
        if hit.is_empty():
            return
        examples = hit[c].drop_nulls().unique(maintain_order=True).head(5).to_list()
        count = hit.height
        level = severity or _severity(100 * count / n)
        issues.append(
            Issue(kind, c, level, hit[ROW].to_list(), n,
                  explanation.format(n=count), impact, examples, details)
        )  # fmt: skip

    # Rows with nothing in them have their own issue, so they are not repeated for every column.
    gap = is_missing(c, settings) & ~pl.col(ROW).is_in(empty)
    placeholders = frame.select((is_placeholder(c, settings) & gap).sum()).item()
    split = f" {placeholders} of them are placeholders or blanks such as 'N/A'."
    add(
        "missing", gap, None,
        "{n} value(s) are missing." + (split if placeholders else ""),
        "Rows without a value drop out of calculations and can bias the result.",
    )  # fmt: skip
    add(
        "placeholder", is_placeholder(c, settings), "medium",
        "{n} cell(s) hold a stand-in for 'no value' instead of being empty.",
        "Tools count these as real values, so the gap goes unnoticed.",
    )  # fmt: skip
    add(
        "whitespace", whitespace_mask(c) & ~is_missing(c, settings), "low",
        "{n} value(s) have leading, trailing or repeated spaces.",
        "Joins and group-bys treat 'Pune' and 'Pune ' as different values.",
    )  # fmt: skip
    add(
        "type_mismatch", type_mismatch_mask(p, settings), "high",
        "{n} value(s) cannot be read as " + _KIND_WORDS[p.type.kind] + ", unlike the rest of "
        "the column.",
        "One such value is enough to make most tools load the whole column as text.",
        expected=p.type.kind,
    )  # fmt: skip
    if p.type.kind != "text":
        add("mixed_format", format_mask(frame, p, settings), "medium", *_format_words(frame, p),
            ambiguous=p.type.ambiguous_dates)  # fmt: skip
    add(
        "invalid_format", invalid_format_mask(p, settings), "medium",
        "{n} value(s) are not valid " + {"email": "email addresses", "url": "web addresses"}.get(
            p.role, "values") + ".",
        "Messages to these addresses will fail, and matching on them is unreliable.",
    )  # fmt: skip

    tidy = stripped(c).str.replace_all(r"\s+", " ")
    variants = label_map(frame, p, settings)
    if variants:
        pairs = [f"{a} → {b}" for a, b in list(variants.items())[:5]]
        add(
            "label_variants", tidy.is_in(list(variants)).fill_null(False), "medium",
            "{n} value(s) spell an existing label differently, by case or punctuation.",
            "Each spelling becomes its own group, which splits totals.",
            mapping=variants,
        )  # fmt: skip
        issues[-1].examples = pairs
    typos = typo_map(frame, p, settings)
    if typos:
        add(
            "possible_typos", tidy.is_in(list(typos)).fill_null(False), "low",
            "{n} value(s) are rare and nearly match a common label.",
            "They may be typing errors. Check the pairs, since similar names can both be real.",
            mapping=typos,
        )  # fmt: skip
        issues[-1].examples = [f"{a} → {b}" for a, b in list(typos.items())[:5]]

    if p.role == "identifier":
        shared = duplicate_ids(frame, c, settings)
        add(
            "duplicate_ids", pl.col(ROW).is_in(shared), "high",
            "{n} row(s) share an identifier with another row but differ elsewhere.",
            "An identifier should point to one record. Joining on it will multiply rows.",
        )  # fmt: skip
    bounds = outlier_bounds(frame, p, settings)
    if bounds:
        add(
            "outliers", outlier_mask(p, bounds, settings), "low",
            f"{{n}} value(s) fall outside the expected range {bounds[0]:,.4g} to "
            f"{bounds[1]:,.4g}, which spans {settings.iqr_multiplier:g} interquartile ranges "
            "either side of the middle half.",
            "They pull averages strongly. They may be errors or real extremes, so look first.",
            low=bounds[0], high=bounds[1],
        )  # fmt: skip
    if p.unique == 1 and p.rows - p.missing > 1:
        add(
            "constant", ~is_missing(c, settings), "low",
            "Every value present is the same.",
            "The column cannot explain any difference between rows.",
        )  # fmt: skip
    return issues


_KIND_WORDS = {
    "integer": "a whole number",
    "float": "a number",
    "boolean": "a yes/no value",
    "date": "a date",
    "datetime": "a date and time",
    "text": "text",
    "empty": "a value",
}


def _format_words(frame: pl.DataFrame, p: ColumnProfile) -> tuple[str, str]:
    if p.type.kind in NUMERIC:
        symbol = f" or the {p.type.currency} symbol" if p.type.currency else ""
        return (
            f"{{n}} number(s) are written with thousands separators{symbol}.",
            "Most tools read these as text, so sums silently skip them.",
        )
    if p.type.kind == "boolean":
        return (
            "{n} value(s) use a different yes/no style than true/false.",
            "Filters on one style miss the others.",
        )
    text = "{n} date(s) are not written as YYYY-MM-DD, and the column mixes layouts."
    if p.type.ambiguous_dates:
        text += " Some, like 03/04/2024, can be read as day-first or month-first."
    return text, "Mixed layouts sort wrongly and can swap day and month."


def _severity(pct: float) -> Severity:
    return "high" if pct >= 30 else "medium" if pct >= 5 else "low"
