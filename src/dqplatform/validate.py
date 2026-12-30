"""Run rules on Great Expectations or Pandera and return one common result."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Literal

# Great Expectations sends usage statistics by default. Uploaded data is private, so opt out
# before the library is first imported.
os.environ.setdefault("GX_ANALYTICS_ENABLED", "false")

import pandas as pd
import polars as pl

from .config import ROW, Settings
from .ingest import data_columns
from .profile import ColumnProfile, profile_dataset
from .rules import Rule
from .typing_rules import NUMERIC, TEMPORAL, ColumnType, infer_type, is_missing, parse

Engine = Literal["great_expectations", "pandera"]
ENGINES: dict[str, str] = {"great_expectations": "Great Expectations", "pandera": "Pandera"}
_EXTRA = "__rule__"  # prefix of helper columns made for a single rule


@dataclass
class RuleResult:
    rule: Rule
    status: Literal["passed", "failed", "error"]
    checked: int = 0
    failed_rows: list[int] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)
    message: str = ""

    @property
    def pass_rate(self) -> float:
        return 100 * (1 - len(self.failed_rows) / self.checked) if self.checked else 100.0


def validate(
    frame: pl.DataFrame,
    rules: list[Rule],
    profiles: dict[str, ColumnProfile] | None = None,
    settings: Settings | None = None,
    engine: Engine = "great_expectations",
) -> list[RuleResult]:
    """Check every rule. A rule that cannot run becomes an error result, never an exception.

    Blank cells are only judged by ``not_null``; other rules skip them.
    """
    if engine not in ENGINES:
        raise ValueError(f"Unknown engine '{engine}'. Choose from {', '.join(ENGINES)}.")
    settings = settings or Settings()
    profiles = profiles or profile_dataset(frame, settings)
    table = _typed_table(frame, rules, profiles, settings)

    results: dict[int, RuleResult] = {}
    runnable: dict[int, Rule] = {}
    for i, rule in enumerate(rules):
        problem = _problem(rule, frame, profiles)
        checked = 0 if problem else _checked(i, rule, table)
        if problem:
            results[i] = RuleResult(rule, "error", message=problem)
        elif checked == 0:
            results[i] = RuleResult(rule, "passed", message="There were no values to check.")
        else:
            runnable[i] = rule

    if runnable:
        run = _run_great_expectations if engine == "great_expectations" else _run_pandera
        for i, outcome in run(table, runnable, profiles).items():
            rule = rules[i]
            if isinstance(outcome, str):
                results[i] = RuleResult(rule, "error", message=outcome)
                continue
            checked = _checked(i, rule, table)
            passed = 1 - len(outcome) / checked >= rule.mostly - 1e-12
            results[i] = RuleResult(
                rule,
                "passed" if passed else "failed",
                checked,
                [int(r) for r in table.loc[outcome, ROW]],
                _examples(frame, rule, [int(r) for r in table.loc[outcome[:5], ROW]]),
            )
    return [results[i] for i in range(len(rules))]


def _typed_table(
    frame: pl.DataFrame,
    rules: list[Rule],
    profiles: dict[str, ColumnProfile],
    settings: Settings,
) -> pd.DataFrame:
    """Parsed values for comparing, plus flags saying whether the text fits a requested type."""
    columns = [pl.col(ROW)]
    for c in data_columns(frame):
        columns.append(
            pl.when(is_missing(c, settings))
            .then(None)
            .otherwise(parse(c, profiles[c].type))
            .alias(c)
        )
    for i, rule in enumerate(rules):
        if rule.type == "type" and rule.column in frame.columns:
            fits = _wanted_type(frame, rule, profiles[rule.column], settings)
            columns.append(
                pl.when(is_missing(rule.column, settings))
                .then(None)
                .otherwise(parse(rule.column, fits).is_not_null())
                .alias(f"{_EXTRA}{i}")
            )
        elif rule.type in ("regex", "length") and rule.column in frame.columns:
            # These judge the text as written, even where the column holds numbers or dates.
            text = pl.when(is_missing(rule.column, settings)).then(None)
            columns.append(text.otherwise(pl.col(rule.column)).alias(f"{_EXTRA}{i}"))
    typed = frame.select(columns)
    data: dict[str, Any] = {}
    for c in typed.columns:
        s = typed[c]
        if s.dtype.is_numeric():
            dtype = "Int64" if s.dtype.is_integer() else "Float64"
            data[c] = pd.Series(s.to_list(), dtype=dtype)
        elif s.dtype.is_temporal():
            data[c] = pd.Series(pd.to_datetime(s.to_list()), dtype="datetime64[us]")
        else:  # Python regular expressions need plain objects, not Arrow strings
            data[c] = pd.Series(s.to_list(), dtype=object)
    return pd.DataFrame(data)


def _wanted_type(
    frame: pl.DataFrame, rule: Rule, profile: ColumnProfile, settings: Settings
) -> ColumnType:
    known = profile.type
    if known.kind == "text":  # the column did not qualify for a type, but keep its date order
        known = infer_type(frame, rule.column, Settings(settings.missing_tokens, 0.01))
    return ColumnType(rule.dtype, known.currency, known.day_first)  # type: ignore[arg-type]


def _problem(rule: Rule, frame: pl.DataFrame, profiles: dict[str, ColumnProfile]) -> str:
    absent = [c for c in rule.used_columns() if c not in frame.columns or c == ROW]
    if absent:
        return f"Column not found: {', '.join(absent)}."
    kind = profiles[rule.column].type.kind
    if rule.type == "between" and kind != "empty":
        try:
            _bounds(rule, kind)
        except ValueError:
            return (
                f"'{rule.column}' holds {kind} values, which cannot be compared with "
                f"{rule.min if rule.min is not None else rule.max}."
            )
    if rule.type == "in_set" and kind not in ("text", "empty"):
        try:
            _allowed(rule, profiles[rule.column].type)
        except ValueError as exc:
            return str(exc)
    if rule.type == "column_order":
        other = profiles[rule.other or ""].type.kind
        same = kind == other or all(k in NUMERIC for k in (kind, other))
        same = same or all(k in TEMPORAL for k in (kind, other)) or "empty" in (kind, other)
        if not same:
            return f"'{rule.column}' ({kind}) and '{rule.other}' ({other}) cannot be compared."
    return ""


def _bounds(rule: Rule, kind: str) -> tuple[Any, Any]:
    def convert(bound: float | str | None) -> Any:
        if bound is None:
            return None
        if kind in NUMERIC:
            return float(bound)
        if kind in TEMPORAL and isinstance(bound, str):
            stamp = pd.Timestamp(bound)
            return stamp.tz_convert("UTC").tz_localize(None) if stamp.tzinfo else stamp
        raise ValueError("not comparable")

    return convert(rule.min), convert(rule.max)


def _allowed(rule: Rule, ctype: ColumnType) -> list[Any]:
    """The allowed values, read the same way as the column."""
    values = rule.values or []
    if ctype.kind == "text":
        return values
    listed = pl.DataFrame({"v": values}, schema={"v": pl.String})
    parsed = listed.select(parse("v", ctype))["v"].to_list()
    unread = [v for v, p in zip(values, parsed, strict=True) if p is None]
    if unread:
        raise ValueError(f"'{unread[0]}' is not {ctype.kind}, unlike the column '{rule.column}'.")
    return [pd.Timestamp(p) for p in parsed] if ctype.kind in TEMPORAL else parsed


def _target(i: int, rule: Rule) -> str:
    """The table column a single-column rule looks at."""
    return f"{_EXTRA}{i}" if rule.type in ("type", "regex", "length") else rule.column


def _checked(i: int, rule: Rule, table: pd.DataFrame) -> int:
    """How many rows the rule can judge."""
    if rule.type == "not_null":
        return len(table)
    used = [_target(i, rule)] if len(rule.used_columns()) == 1 else rule.used_columns()
    return int(table[used].notna().all(axis=1).sum())


def _examples(frame: pl.DataFrame, rule: Rule, rows: list[int]) -> list[str]:
    hit = frame.filter(pl.col(ROW).is_in(rows)).select(ROW, *rule.used_columns())
    return [
        f"row {r[0]}: " + ", ".join("(empty)" if v is None else str(v) for v in r[1:])
        for r in hit.iter_rows()
    ]


# --- engines: each returns, per rule, the failing table positions or an error message ----------

Outcome = list[int] | str


def _run_great_expectations(
    table: pd.DataFrame, rules: dict[int, Rule], profiles: dict[str, ColumnProfile]
) -> dict[int, Outcome]:
    import great_expectations as gx
    from great_expectations.data_context.types.base import ProgressBarsConfig

    context = gx.get_context(mode="ephemeral")
    context.variables.progress_bars = ProgressBarsConfig(globally=False)
    batch = (
        context.data_sources.add_pandas("upload")
        .add_dataframe_asset("table")
        .add_batch_definition_whole_dataframe("all")
        .get_batch({"dataframe": table})
    )
    suite = gx.ExpectationSuite(name="rules")
    # A suite silently drops an expectation equal to one it holds, so rules that differ only in
    # tolerance or severity share a single expectation.
    shared: dict[str, list[int]] = {}
    for i, rule in rules.items():
        meaning = rule.model_dump_json(exclude={"mostly", "severity"})
        same = shared.setdefault(meaning, [])
        same.append(i)
        if len(same) > 1:
            continue
        expectation = _expectation(gx.expectations, i, rule, profiles)
        expectation.meta = {"rule": i}
        suite.add_expectation(expectation)
    report = batch.validate(suite, result_format={"result_format": "COMPLETE"})

    outcomes: dict[int, Outcome] = {}
    for result in report.results:
        config = result.expectation_config
        assert config is not None and config.meta is not None
        i = config.meta["rule"]
        info = result.exception_info or {}
        # A failed metric is reported as a nested dictionary keyed by metric.
        errors = [info] if "raised_exception" in info else list(info.values())
        broken = [e for e in errors if e.get("raised_exception")]
        if broken:
            outcomes[i] = f"The check could not run: {broken[0].get('exception_message')}"
        else:
            rows = result.result.get("unexpected_index_list") or []
            outcomes[i] = sorted({int(r) for r in rows})
    return {i: outcomes[same[0]] for same in shared.values() for i in same}


def _expectation(e: Any, i: int, rule: Rule, profiles: dict[str, ColumnProfile]) -> Any:
    c = _target(i, rule)
    ctype = profiles[rule.column].type
    if rule.type == "not_null":
        return e.ExpectColumnValuesToNotBeNull(column=c)
    if rule.type == "unique":
        return e.ExpectColumnValuesToBeUnique(column=c)
    if rule.type == "between":
        low, high = _bounds(rule, ctype.kind)
        return e.ExpectColumnValuesToBeBetween(column=c, min_value=low, max_value=high)
    if rule.type == "in_set":
        return e.ExpectColumnValuesToBeInSet(column=c, value_set=_allowed(rule, ctype))
    if rule.type == "regex":
        return e.ExpectColumnValuesToMatchRegex(column=c, regex=_whole(rule))
    if rule.type == "length":
        return e.ExpectColumnValueLengthsToBeBetween(
            column=c, min_value=rule.min, max_value=rule.max
        )
    if rule.type == "type":
        return e.ExpectColumnValuesToBeInSet(column=c, value_set=[True])
    if rule.type == "column_order":
        return e.ExpectColumnPairValuesAToBeGreaterThanB(
            column_A=rule.other, column_B=c, or_equal=True, ignore_row_if="either_value_is_missing"
        )
    return e.ExpectCompoundColumnsToBeUnique(
        column_list=rule.used_columns(), ignore_row_if="any_value_is_missing"
    )


def _whole(rule: Rule) -> str:
    """A pattern has to match the whole value, not a part of it."""
    return rf"\A(?:{rule.pattern})\Z"


def _run_pandera(
    table: pd.DataFrame, rules: dict[int, Rule], profiles: dict[str, ColumnProfile]
) -> dict[int, Outcome]:
    import pandera.pandas as pa
    from pandera.errors import SchemaErrors

    outcomes: dict[int, Outcome] = {}
    for i, rule in rules.items():
        try:
            _pandera_schema(pa, i, rule, profiles).validate(table, lazy=True)
            outcomes[i] = []
        except SchemaErrors as exc:
            cases = exc.failure_cases
            if cases["index"].isna().any():
                outcomes[i] = f"The check could not run: {cases['failure_case'].iloc[0]}"
            else:
                outcomes[i] = sorted({int(r) for r in cases["index"]})
    return outcomes


def _pandera_schema(pa: Any, i: int, rule: Rule, profiles: dict[str, ColumnProfile]) -> Any:
    c = _target(i, rule)
    ctype = profiles[rule.column].type
    check: Any
    if rule.type == "not_null":
        return pa.DataFrameSchema({c: pa.Column(nullable=False)})
    if rule.type == "column_order":
        other = rule.other
        check = pa.Check(
            lambda df: (df[c] <= df[other]).fillna(True) | df[[c, other]].isna().any(axis=1),
            name="column_order",
        )
        return pa.DataFrameSchema(checks=check)
    if rule.type == "unique_together":
        used = rule.used_columns()
        check = pa.Check(
            lambda df: ~df.duplicated(used, keep=False) | df[used].isna().any(axis=1),
            name="unique_together",
        )
        return pa.DataFrameSchema(checks=check)

    if rule.type == "unique":
        check = pa.Check(lambda s: ~s.duplicated(keep=False), name="unique")
    elif rule.type == "between":
        low, high = _bounds(rule, ctype.kind)
        check = [pa.Check.ge(low)] if low is not None else []
        check += [pa.Check.le(high)] if high is not None else []
    elif rule.type == "in_set":
        check = pa.Check.isin(_allowed(rule, ctype))
    elif rule.type == "regex":
        check = pa.Check.str_matches(_whole(rule))
    elif rule.type == "length":
        low, high = (None if b is None else int(b) for b in (rule.min, rule.max))
        check = pa.Check.str_length(low, high)
    else:
        check = pa.Check.eq(True)
    return pa.DataFrameSchema({c: pa.Column(checks=check, nullable=True)})
