"""Repair a dataset by a chosen plan, recording every change."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import polars as pl

from . import detect
from .config import ROW, Settings
from .detect import Issue
from .ingest import data_columns
from .profile import ColumnProfile, profile_dataset
from .typing_rules import NUMERIC, ColumnType, is_missing, is_placeholder, parse, stripped

KEEP = "keep"

# strategy -> what the person sees. The first entry of each kind is always "keep".
STRATEGIES: dict[str, dict[str, str]] = {
    "empty_rows": {KEEP: "Leave as is", "drop_rows": "Remove the rows"},
    "empty_column": {KEEP: "Leave as is", "drop_column": "Remove the column"},
    "whitespace": {KEEP: "Leave as is", "trim": "Trim and collapse spaces"},
    "placeholder": {KEEP: "Leave as is", "blank": "Convert to empty"},
    "mixed_format": {KEEP: "Leave as is", "standardize": "Rewrite in one format"},
    "label_variants": {
        KEEP: "Leave as is",
        "most_common": "Use the most common spelling",
        "title": "Use Title Case",
        "lower": "Use lower case",
        "upper": "Use UPPER CASE",
    },
    "possible_typos": {KEEP: "Leave as is", "merge": "Replace with the common label"},
    "type_mismatch": {
        KEEP: "Leave as is",
        "blank": "Convert to empty",
        "drop_rows": "Remove the rows",
    },
    "invalid_format": {
        KEEP: "Leave as is",
        "blank": "Convert to empty",
        "drop_rows": "Remove the rows",
    },
    "duplicate_rows": {
        KEEP: "Leave as is",
        "keep_first": "Keep the first copy",
        "keep_last": "Keep the last copy",
    },
    "duplicate_ids": {
        KEEP: "Leave as is",
        "keep_first": "Keep the first row per identifier",
        "keep_last": "Keep the last row per identifier",
        "keep_fullest": "Keep the row with fewest gaps",
    },
    "outliers": {
        KEEP: "Leave as is",
        "cap": "Cap at the expected range",
        "blank": "Convert to empty",
        "drop_rows": "Remove the rows",
    },
    "missing": {
        KEEP: "Leave as is",
        "drop_rows": "Remove the rows",
        "mean": "Fill with the average",
        "median": "Fill with the median",
        "mode": "Fill with the most common value",
        "constant": "Fill with a value you give",
        "ffill": "Copy the previous row's value",
        "bfill": "Copy the next row's value",
        "drop_column": "Remove the column",
    },
    "constant": {KEEP: "Leave as is", "drop_column": "Remove the column"},
}
# Repairs run in this order whatever order they were chosen in. Text is tidied before values are
# compared, and gaps are filled last so that fills are computed from clean values.
ORDER = list(detect.LABELS)

PRESETS = {
    "recommended": "Fix what has one clear answer. Gaps, outliers and likely typos stay visible.",
    "thorough": "Also merge likely typos, cap outliers and fill gaps with typical values.",
    "none": "Change nothing until you choose a repair.",
}


@dataclass(frozen=True)
class Step:
    kind: str
    column: str | None
    strategy: str
    value: str | None = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.column or ''}"


@dataclass
class Action:
    """What one step did."""

    kind: str
    column: str | None
    strategy: str
    description: str
    cells_changed: int = 0
    rows_removed: int = 0
    columns_removed: int = 0

    @property
    def changed_anything(self) -> bool:
        return bool(self.cells_changed or self.rows_removed or self.columns_removed)


@dataclass
class CleanResult:
    frame: pl.DataFrame
    actions: list[Action]
    changes: pl.DataFrame  # one record per changed cell
    removed_rows: pl.DataFrame  # full original content of every removed row, with the reason
    filled_cells: int = 0
    plan: list[Step] = field(default_factory=list)


def strategies_for(issue: Issue, profile: ColumnProfile | None = None) -> dict[str, str]:
    options = dict(STRATEGIES[issue.kind])
    if issue.kind == "missing" and profile and profile.type.kind not in NUMERIC:
        options.pop("mean")
        options.pop("median")
    return options


def suggest(issue: Issue, profile: ColumnProfile | None = None, preset: str = "recommended") -> str:
    """The strategy a preset picks for an issue."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {', '.join(PRESETS)}.")
    if preset == "none":
        return KEEP
    if issue.kind == "mixed_format" and issue.details.get("ambiguous"):
        return KEEP  # guessing day/month order would silently corrupt dates
    choice = {
        "empty_rows": "drop_rows",
        "empty_column": "drop_column",
        "whitespace": "trim",
        "placeholder": "blank",
        "mixed_format": "standardize",
        "label_variants": "most_common",
        "type_mismatch": "blank",
        "duplicate_rows": "keep_first",
    }.get(issue.kind, KEEP)
    if preset == "thorough":
        if issue.kind == "possible_typos":
            return "merge"
        if issue.kind == "outliers":
            return "cap"
        if issue.kind == "invalid_format":
            return "blank"
        if issue.kind == "missing" and profile:
            if profile.type.kind in NUMERIC and profile.role != "identifier":
                return "median"
            if profile.role in ("category", "flag"):
                return "mode"
    return choice


def build_plan(
    issues: list[Issue], profiles: dict[str, ColumnProfile], preset: str = "recommended"
) -> list[Step]:
    plan = []
    for issue in issues:
        strategy = suggest(issue, profiles.get(issue.column or ""), preset)
        if strategy != KEEP:
            plan.append(Step(issue.kind, issue.column, strategy))
    return sort_plan(plan)


def sort_plan(plan: list[Step]) -> list[Step]:
    return sorted(plan, key=lambda s: ORDER.index(s.kind))


def plan_to_dicts(plan: list[Step]) -> list[dict[str, Any]]:
    return [{k: v for k, v in asdict(s).items() if v is not None} for s in plan]


def plan_from_dicts(items: list[dict[str, Any]]) -> list[Step]:
    plan = []
    for item in items:
        try:
            value = item.get("value")
            step = Step(
                item["kind"], item.get("column"), item["strategy"],
                None if value is None else str(value),
            )  # fmt: skip
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(f"Not a valid cleaning step: {item!r}") from exc
        _check_step(step)
        plan.append(step)
    return sort_plan(plan)


def _check_step(step: Step) -> None:
    if step.kind not in STRATEGIES:
        raise ValueError(f"Unknown issue kind '{step.kind}'.")
    if step.strategy not in STRATEGIES[step.kind]:
        allowed = ", ".join(STRATEGIES[step.kind])
        raise ValueError(f"'{step.strategy}' cannot repair '{step.kind}'. Choose from {allowed}.")
    if step.column is None and step.kind not in ("empty_rows", "duplicate_rows"):
        raise ValueError(f"A '{step.kind}' step needs a column.")


def clean(
    frame: pl.DataFrame,
    plan: list[Step],
    profiles: dict[str, ColumnProfile] | None = None,
    settings: Settings | None = None,
) -> CleanResult:
    """Apply a plan. Types are fixed up front, so one repair cannot change how the next reads."""
    settings = settings or Settings()
    profiles = profiles or profile_dataset(frame, settings)
    original = frame
    actions: list[Action] = []
    changes: list[pl.DataFrame] = []
    removed: list[pl.DataFrame] = []
    filled = 0

    for step in sort_plan(plan):
        _check_step(step)
        if step.strategy == KEEP:
            continue
        if step.column is not None and step.column not in frame.columns:
            if step.column not in original.columns:
                raise ValueError(f"The plan names a column that is not in the data: {step.column}")
            continue  # an earlier step removed it
        profile = _current_profile(frame, step, profiles, settings)
        after, description = _APPLY[step.kind](frame, step, profile, settings)
        action = Action(step.kind, step.column, step.strategy, description)

        gone = frame.join(after, on=ROW, how="anti", maintain_order="left")[ROW]
        if len(gone):
            action.rows_removed = len(gone)
            reason = pl.lit(f"{detect.LABELS[step.kind]}: {step.column or 'whole row'}")
            removed.append(
                original.filter(pl.col(ROW).is_in(gone.to_list())).with_columns(
                    reason.alias("reason")
                )
            )
        action.columns_removed = frame.width - after.width
        diff = _diff(frame, after, step)
        action.cells_changed = diff.height
        if diff.height:
            changes.append(diff)
            if step.kind == "missing":
                filled += diff.height
        actions.append(action)
        frame = after

    empty_removed = original.head(0).with_columns(pl.lit("").alias("reason"))
    return CleanResult(
        frame=frame,
        actions=actions,
        changes=pl.concat(changes) if changes else pl.DataFrame(schema=_CHANGE_SCHEMA),
        removed_rows=pl.concat(removed).sort(ROW) if removed else empty_removed,
        filled_cells=filled,
        plan=sort_plan(plan),
    )


_CHANGE_SCHEMA = {
    "row": pl.Int64,
    "column": pl.String,
    "before": pl.String,
    "after": pl.String,
    "reason": pl.String,
    "strategy": pl.String,
}


def _diff(before: pl.DataFrame, after: pl.DataFrame, step: Step) -> pl.DataFrame:
    """Compare two versions cell by cell, so the log reflects the data and not the intent."""
    old = before.join(after.select(ROW), on=ROW, how="semi", maintain_order="left")
    if old[ROW].to_list() != after[ROW].to_list():
        raise AssertionError("A repair changed the row order")
    parts = []
    for column in data_columns(after):
        differs = old[column].ne_missing(after[column])
        if differs.any():
            parts.append(
                pl.DataFrame(
                    {
                        "row": after[ROW].filter(differs),
                        "column": pl.repeat(column, int(differs.sum()), eager=True),
                        "before": old[column].filter(differs),
                        "after": after[column].filter(differs),
                    }
                ).with_columns(
                    pl.lit(detect.LABELS[step.kind]).alias("reason"),
                    pl.lit(step.strategy).alias("strategy"),
                )
            )
    return pl.concat(parts) if parts else pl.DataFrame(schema=_CHANGE_SCHEMA)


def _current_profile(
    frame: pl.DataFrame, step: Step, profiles: dict[str, ColumnProfile], settings: Settings
) -> ColumnProfile:
    if step.column is None:
        return ColumnProfile("", ColumnType("empty"), "empty", frame.height, 0, 0)
    return profiles[step.column]


# --- repairs: each returns the new frame and a sentence for the audit report -------------------

Repair = Callable[[pl.DataFrame, Step, ColumnProfile, Settings], tuple[pl.DataFrame, str]]


def _set(frame: pl.DataFrame, column: str, mask: pl.Expr, value: pl.Expr) -> pl.DataFrame:
    return frame.with_columns(pl.when(mask).then(value).otherwise(pl.col(column)).alias(column))


def _remove_or_blank(
    frame: pl.DataFrame, step: Step, mask: pl.Expr, what: str
) -> tuple[pl.DataFrame, str]:
    assert step.column is not None
    if step.strategy == "drop_rows":
        return frame.filter(~mask), f"Removed rows where '{step.column}' had {what}."
    blank = pl.lit(None, dtype=pl.String)
    return _set(frame, step.column, mask, blank), f"Emptied {what} in '{step.column}'."


def _empty_rows(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    return f.filter(~detect.empty_row_mask(f, cfg)), "Removed rows with no data."


def _drop_column(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    return f.drop(p.name), f"Removed the column '{p.name}'."


def _whitespace(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    mask = detect.whitespace_mask(p.name)
    tidy = stripped(p.name).str.replace_all(r"\s+", " ")
    return _set(f, p.name, mask, tidy), f"Trimmed and collapsed spaces in '{p.name}'."


def _placeholder(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    return _remove_or_blank(f, s, is_placeholder(p.name, cfg), "placeholder values")


def _mixed_format(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    mask = detect.format_mask(f, p, cfg)
    value = parse(p.name, p.type)
    if p.type.kind == "date":
        text, target = value.dt.strftime("%Y-%m-%d"), "YYYY-MM-DD"
    elif p.type.kind == "datetime":
        text = value.dt.strftime("%Y-%m-%d %H:%M:%S%.f").str.replace(r"\.(\d*?)0+$", ".$1")
        text, target = text.str.strip_chars_end("."), "YYYY-MM-DD HH:MM:SS"
    elif p.type.kind == "boolean":
        text = pl.when(value).then(pl.lit("true")).otherwise(pl.lit("false"))
        target = "true/false"
    else:  # drop symbols and separators only, so that no digit is altered
        text = stripped(p.name).str.replace_all(r"[^\d.+-]", "").str.strip_prefix("+")
        target = "plain numbers"
    note = f"Rewrote '{p.name}' as {target}."
    if p.type.currency:
        note += f" The {p.type.currency} symbol was removed."
    return _set(f, p.name, mask, text), note


def _map_labels(f: pl.DataFrame, column: str, mapping: dict[str, str]) -> pl.DataFrame:
    if not mapping:
        return f
    tidy = stripped(column).str.replace_all(r"\s+", " ")
    return _set(f, column, tidy.is_in(list(mapping)).fill_null(False), tidy.replace(mapping))


def _label_variants(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    if s.strategy == "most_common":
        merged = _map_labels(f, p.name, detect.label_map(f, p, cfg))
        return merged, f"Merged spelling variants in '{p.name}' into the most common spelling."
    # Merge first: changing case alone would leave "New-York" and "New York" apart.
    merged = _map_labels(f, p.name, detect.label_map(f, p, cfg))
    col = pl.col(p.name)
    cased = {
        "title": col.str.to_titlecase(),
        "lower": col.str.to_lowercase(),
        "upper": col.str.to_uppercase(),
    }[s.strategy]
    mask = ~is_missing(p.name, cfg)
    return _set(merged, p.name, mask, cased), f"Merged variants in '{p.name}' as {s.strategy} case."


def _possible_typos(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    fixed = _map_labels(f, p.name, detect.typo_map(f, p, cfg))
    return fixed, f"Replaced likely typos in '{p.name}' with the common label they match."


def _type_mismatch(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    mask = detect.type_mismatch_mask(p, cfg)
    return _remove_or_blank(f, s, mask, f"values that are not {detect._KIND_WORDS[p.type.kind]}")


def _invalid_format(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    return _remove_or_blank(f, s, detect.invalid_format_mask(p, cfg), "malformed values")


def _duplicate_rows(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    view = detect.comparable(f, cfg)
    row = pl.struct(data_columns(f))
    first = s.strategy == "keep_first"
    kept = view.filter(row.is_first_distinct() if first else row.is_last_distinct())[ROW]
    empty = f.filter(detect.empty_row_mask(f, cfg))[ROW]  # handled by their own step
    result = f.filter(pl.col(ROW).is_in(kept.to_list() + empty.to_list()))
    return result, f"Removed exact copies, keeping the {'first' if first else 'last'}."


def _duplicate_ids(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    view = detect.comparable(f, cfg)
    others = [c for c in data_columns(f) if c != p.name]
    gaps = pl.sum_horizontal([pl.col(c).is_null().cast(pl.Int64) for c in others] or [pl.lit(0)])
    ranked = view.with_columns(gaps.alias("__gaps__")).filter(pl.col(p.name).is_not_null())
    if s.strategy == "keep_fullest":
        ranked, how = ranked.sort(["__gaps__", ROW]), "fullest"
    elif s.strategy == "keep_last":
        ranked, how = ranked.sort(ROW, descending=True), "last"
    else:
        ranked, how = ranked.sort(ROW), "first"
    kept = ranked.unique(p.name, keep="first", maintain_order=True)[ROW].to_list()
    without_id = view.filter(pl.col(p.name).is_null())[ROW].to_list()
    result = f.filter(pl.col(ROW).is_in(kept + without_id))
    return result, f"Kept the {how} row for each '{p.name}'."


def _outliers(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    bounds = detect.outlier_bounds(f, p, cfg)
    if not bounds:
        return f, f"No outliers left in '{p.name}'."
    mask = detect.outlier_mask(p, bounds, cfg)
    if s.strategy != "cap":
        return _remove_or_blank(f, s, mask, "outliers")
    low, high = bounds
    if p.type.kind == "integer":
        # stay inside the range after rounding, so a capped value is not still an outlier
        low, high = float(-(-low // 1)), float(high // 1)
    value = parse(p.name, p.type)
    text = pl.when(value < low).then(pl.lit(_number(low, p))).otherwise(pl.lit(_number(high, p)))
    return _set(f, p.name, mask, text), (
        f"Capped outliers in '{p.name}' to the range {_number(low, p)} to {_number(high, p)}."
    )


def _missing(f: pl.DataFrame, s: Step, p: ColumnProfile, cfg: Settings) -> Any:
    c = p.name
    mask = is_missing(c, cfg)
    if s.strategy == "drop_column":
        return _drop_column(f, s, p, cfg)
    if s.strategy == "drop_rows":
        return f.filter(~mask), f"Removed rows where '{c}' was missing."
    if s.strategy in ("ffill", "bfill"):
        known = pl.when(mask).then(None).otherwise(pl.col(c))
        value = known.forward_fill() if s.strategy == "ffill" else known.backward_fill()
        side = "previous" if s.strategy == "ffill" else "next"
        # Nothing to copy at the edge of the file: leave that cell exactly as it was.
        return (
            _set(f, c, mask & value.is_not_null(), value),
            f"Filled gaps in '{c}' from the {side} row.",
        )

    present = f.filter(~mask)
    if s.strategy == "constant":
        if s.value is None or not s.value.strip():
            raise ValueError(f"Give a value to fill the gaps in '{c}'.")
        if p.type.kind not in ("text", "empty"):
            fits = pl.DataFrame({c: [s.value]}).select(parse(c, p.type).is_not_null()).item()
            if not fits:
                word = detect._KIND_WORDS[p.type.kind]
                raise ValueError(f"'{s.value}' does not fit '{c}', which expects {word}.")
        fill, how = s.value, "the given value"
    elif s.strategy == "mode":
        if present.is_empty():
            return f, f"'{c}' has no values to learn from."
        counts = (
            present.select(stripped(c))[c]
            .value_counts()
            .sort(["count", c], descending=[True, False])
        )
        fill, how = counts[c][0], "the most common value"
    else:
        if p.type.kind not in NUMERIC:
            raise ValueError(f"'{c}' is not numeric, so it has no {s.strategy}.")
        numbers = present.select(parse(c, p.type))[c].drop_nulls().cast(pl.Float64)
        if numbers.is_empty():
            return f, f"'{c}' has no values to learn from."
        middle: Any = numbers.mean() if s.strategy == "mean" else numbers.median()
        fill, how = _number(middle, p), "the " + s.strategy
    return _set(f, c, mask, pl.lit(fill)), f"Filled gaps in '{c}' with {how} ({fill})."


def _number(value: float, profile: ColumnProfile) -> str:
    """Whole-number columns stay whole. Others keep at most four decimals."""
    if profile.type.kind == "integer":
        return str(round(value))
    return f"{value:.4f}".rstrip("0").rstrip(".")


_APPLY: dict[str, Repair] = {
    "empty_rows": _empty_rows,
    "empty_column": _drop_column,
    "whitespace": _whitespace,
    "placeholder": _placeholder,
    "mixed_format": _mixed_format,
    "label_variants": _label_variants,
    "possible_typos": _possible_typos,
    "type_mismatch": _type_mismatch,
    "invalid_format": _invalid_format,
    "duplicate_rows": _duplicate_rows,
    "duplicate_ids": _duplicate_ids,
    "outliers": _outliers,
    "missing": _missing,
    "constant": _drop_column,
}
