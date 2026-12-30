"""Streamlit interface: upload, understand, repair, validate, export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import altair as alt
import polars as pl
import streamlit as st

from dqplatform.clean import KEEP, PRESETS, Step, strategies_for, suggest
from dqplatform.config import DEFAULT_MISSING_TOKENS, ROW, Settings
from dqplatform.detect import Issue
from dqplatform.export import bundle, to_zip
from dqplatform.ingest import IngestError, load_bytes
from dqplatform.metrics import MEANING, WEIGHTS, Scorecard, show
from dqplatform.pipeline import Assessment, assess, run
from dqplatform.rules import (
    DATA_TYPES,
    RULE_TYPES,
    RuleError,
    rules_from_dicts,
    rules_from_yaml,
    rules_to_yaml,
    suggest_rules,
)
from dqplatform.typing_rules import NUMERIC, is_missing, parse
from dqplatform.validate import ENGINES, RuleResult, validate

SAMPLES = Path(__file__).parent / "sample_data"
VIEWS = ["Overview", "Repairs", "Rules", "Results"]
SEVERITY = {
    "high": ":material/error: High",
    "medium": ":material/warning: Medium",
    "low": ":material/info: Low",
}
STATUS = {"passed": "✓ Passed", "failed": "✕ Failed", "error": "! Could not run"}
TEAL, GRAY, INK, SOFT, LINE = "#0f766e", "#8a9aa9", "#102a43", "#52667a", "#d9e2ec"
FONT = "Source Sans Pro, sans-serif"
DATES = {
    "leave": "Leave them and tell me",
    "day_first": "Day first (3 April)",
    "month_first": "Month first (March 4)",
}

state = st.session_state


def main() -> None:
    st.set_page_config(page_title="Data Quality Platform", page_icon="🧪", layout="wide")
    sidebar()
    st.title("Data Quality Platform")
    if "dataset" not in state:
        welcome()
        return

    st.caption(
        f"{state.dataset.name} · {state.before.scorecard.rows:,} rows · "
        f"{state.before.scorecard.columns} columns"
    )
    for note in state.dataset.notes:
        st.info(note, icon=":material/description:")
    # A move requested by a button has to happen before the control is drawn.
    if "go_to" in state:
        state.view = state.pop("go_to")
    view = st.segmented_control(
        "View", VIEWS, key="view", default=None if "view" in state else VIEWS[0],
        required=True, label_visibility="collapsed",
    )  # fmt: skip
    {"Overview": overview, "Repairs": repairs, "Rules": rules, "Results": results}[view]()


# --- loading -----------------------------------------------------------------------------------


def sidebar() -> None:
    with st.sidebar:
        st.header("Data")
        upload = st.file_uploader(
            "CSV or JSON file",
            type=["csv", "tsv", "txt", "json", "jsonl"],
            key=f"upload-{state.get('uploads', 0)}",
        )
        is_new = upload is not None and upload.file_id != state.get("file_id")
        if is_new and load(upload.getvalue(), upload.name):
            state.file_id = upload.file_id
        if st.button("Try the sample data", icon=":material/science:", width="stretch"):
            load((SAMPLES / "messy_orders.csv").read_bytes(), "messy_orders.csv")
            state.rules = rules_from_yaml((SAMPLES / "orders_rules.yaml").read_text("utf-8"))
            # A new key empties the upload box, which would otherwise still name another file.
            state.uploads = state.get("uploads", 0) + 1
            st.rerun()

        st.header("Reading the data")
        with st.form("reading", border=False):
            tokens = st.text_area(
                "Words that mean 'no value'",
                ", ".join(DEFAULT_MISSING_TOKENS),
                help="Remove NA if it is a real value in your data, such as Namibia's code.",
            )
            dates = st.selectbox(
                "Dates like 03/04/2024",
                list(DATES),
                format_func=DATES.get,
                help="Used only when nothing else in the column shows which part is the day.",
            )
            if st.form_submit_button("Update", width="stretch"):
                state.settings = Settings(
                    missing_tokens=tuple(t for t in tokens.split(",") if t.strip()),
                    ambiguous_dates=dates,
                )
                if "dataset" in state:
                    measure()
        st.caption("Files stay in this session's memory and are not stored.")


def load(content: bytes, name: str) -> bool:
    try:
        dataset = load_bytes(content, name)
    except IngestError as exc:
        st.error(f"{name} could not be read. {exc}")
        return False
    state.dataset = dataset
    state.rules = []
    state.go_to = VIEWS[0]
    measure()
    return True


def measure() -> None:
    """Assess the data again, and start over on repairs because the problems may differ."""
    state.setdefault("settings", Settings())
    with st.spinner("Checking the data"):
        state.before = assess(state.dataset.frame, state.settings)
    state.pop("run", None)
    use_preset("recommended")


def welcome() -> None:
    st.write(
        "Upload a CSV or JSON file to see what is wrong with it, choose how to fix it, and "
        "download the cleaned data with a record of every change."
    )
    st.info("Upload a file or try the sample data from the sidebar.", icon=":material/upload_file:")


# --- overview ----------------------------------------------------------------------------------


def scores(card: Scorecard, before: Scorecard | None = None) -> None:
    cells = st.columns(5)
    names = ["overall", *WEIGHTS]
    for cell, name in zip(cells, names, strict=True):
        value = getattr(card, name)
        delta = None
        if before:
            delta = f"{value - getattr(before, name):+.1f}"
            delta = None if float(delta) == 0 else delta
        text = "Weighted average of the other four." if name == "overall" else ""
        cell.metric(
            "Overall score" if name == "overall" else name.capitalize(),
            show(value) if name == "overall" else f"{show(value)}%",
            delta,
            help=text or f"Share of {MEANING[name]}. Weight {WEIGHTS[name]:.0%}.",
            border=True,
        )


def overview() -> None:
    before: Assessment = state.before
    scores(before.scorecard)

    st.subheader("Columns")
    counts: dict[str, int] = {}
    for issue in before.issues:
        if issue.column:
            counts[issue.column] = counts.get(issue.column, 0) + 1
    st.dataframe(
        [
            {
                "Column": p.name,
                "Type": p.type.kind,
                "Looks like": p.role,
                "Missing": p.missing_pct,
                "Unique values": p.unique,
                "Problems": counts.get(p.name, 0),
                "Most common": ", ".join(v for v, _ in p.top_values[:3]),
            }
            for p in before.profiles.values()
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "Missing": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)
        },
    )

    names = list(before.profiles)
    troubled = next((i for i, n in enumerate(names) if counts.get(n, 0) > 1), 0)
    name = st.selectbox("Look closer at a column", names, index=troubled)
    left, right = st.columns([3, 2])
    with left:
        column_chart(name)
    with right:
        profile = before.profiles[name]
        facts = {k.capitalize(): v for k, v in profile.stats.items() if v is not None}
        st.dataframe(
            [
                {"Measure": k, "Value": f"{v:,.2f}" if isinstance(v, float) else str(v)}
                for k, v in facts.items()
            ],
            hide_index=True,
            width="stretch",
        )

    with st.expander("Preview the first 100 rows"):
        st.dataframe(before.frame.head(100).rename({ROW: "row"}), hide_index=True)


def column_chart(name: str) -> None:
    before: Assessment = state.before
    profile = before.profiles[name]
    bar = {"color": TEAL, "cornerRadiusEnd": 4}
    if profile.type.kind in NUMERIC and profile.role != "identifier" and profile.unique > 12:
        values = (
            before.frame.filter(~is_missing(name, state.settings))
            .select(parse(name, profile.type).cast(pl.Float64).alias("v"))["v"]
            .drop_nulls()
        )
        bins = values.hist(bin_count=20)
        width = bins["breakpoint"][1] - bins["breakpoint"][0]
        data = [
            {"from": end - width, "to": end, "rows": n}
            for end, n in zip(bins["breakpoint"], bins["count"], strict=True)
        ]
        chart = (
            alt.Chart(alt.Data(values=data))
            .mark_bar(color=TEAL, binSpacing=2)
            .encode(
                x=alt.X("from:Q", bin="binned", title=None),
                x2="to:Q",
                y=alt.Y("rows:Q", title="Rows"),
                tooltip=[
                    alt.Tooltip("from:Q", format=",.2f", title="From"),
                    alt.Tooltip("to:Q", format=",.2f", title="To"),
                    alt.Tooltip("rows:Q", format=",", title="Rows"),
                ],
            )
        )
        title = f"How the values of '{name}' are spread"
    elif profile.top_values:
        data = [{"value": v, "rows": n} for v, n in profile.top_values]
        chart = (
            alt.Chart(alt.Data(values=data))
            .mark_bar(size=16, **bar)
            .encode(
                y=alt.Y("value:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
                x=alt.X("rows:Q", title="Rows", axis=alt.Axis(tickMinStep=1, format=",d")),
                tooltip=[
                    alt.Tooltip("value:N", title="Value"),
                    alt.Tooltip("rows:Q", format=",", title="Rows"),
                ],
            )
        )
        title = f"Most common values of '{name}'"
    else:
        st.caption(f"'{name}' has no values to chart.")
        return
    st.altair_chart(style(chart.properties(title=title, height=280)), theme=None)


def style(chart: Any) -> Any:
    return (
        chart.configure(font=FONT, background="transparent")
        .configure_view(stroke=None)
        .configure_title(anchor="start", font=FONT, color=INK, fontSize=15, offset=12)
        .configure_axis(
            gridColor=LINE, domainColor=LINE, tickColor=LINE, labelColor=SOFT, titleColor=SOFT,
            labelFontSize=12, titleFontWeight="normal",
        )
        .configure_legend(labelColor=SOFT, titleColor=SOFT, labelFontSize=12)
    )  # fmt: skip


# --- repairs -----------------------------------------------------------------------------------


def use_preset(name: str) -> None:
    before: Assessment = state.before
    state.preset = name
    state.choices = {
        i.key: suggest(i, before.profiles.get(i.column or ""), name) for i in before.issues
    }
    state.fill_values = {}
    # New widget keys make the menus show the new choices.
    state.round = state.get("round", 0) + 1


def repairs() -> None:
    before: Assessment = state.before
    if not before.issues:
        st.success("No problems were found in this file.")
        return
    kinds = len({i.kind for i in before.issues})
    st.write(f"{len(before.issues)} findings of {kinds} kinds. Choose what to do with each one.")

    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        preset = st.segmented_control(
            "Start from", list(PRESETS), default=state.preset, format_func=str.capitalize,
            required=True, key=f"preset-{state.round}",
        )  # fmt: skip
    if preset != state.preset:
        use_preset(preset)
        st.rerun()
    st.caption(PRESETS[state.preset])
    with right:
        apply = st.button("Apply repairs", type="primary", width="stretch")

    for issue in before.issues:
        issue_card(issue, before)
    if apply:
        execute()


def issue_card(issue: Issue, before: Assessment) -> None:
    profile = before.profiles.get(issue.column or "")
    options = strategies_for(issue, profile)
    with st.container(border=True):
        text, control = st.columns([3, 1.4])
        with text:
            where = f"`{issue.column}`" if issue.column else "whole rows"
            st.markdown(f"**{issue.label}** in {where} · {SEVERITY[issue.severity]}")
            st.write(issue.explanation)
            st.caption(issue.impact)
            if issue.examples:
                with st.expander("Examples"):
                    # Shown as code so that spaces are visible and markup is not interpreted.
                    st.code("\n".join(repr(e)[1:-1] for e in issue.examples), language=None)
        with control:
            choice = st.selectbox(
                "Repair",
                list(options),
                index=list(options).index(state.choices[issue.key]),
                format_func=options.get,
                key=f"repair-{state.round}-{issue.key}",
            )
            state.choices[issue.key] = choice
            if choice == "constant":
                state.fill_values[issue.key] = st.text_input(
                    "Value",
                    state.fill_values.get(issue.key, ""),
                    key=f"value-{state.round}-{issue.key}",
                )
            if issue.details.get("ambiguous") and choice != KEEP:
                st.warning("Set how to read these dates in the sidebar first, or they may swap.")


def current_plan() -> list[Step]:
    return [
        Step(
            i.kind, i.column, state.choices[i.key],
            state.fill_values.get(i.key) if state.choices[i.key] == "constant" else None,
        )
        for i in state.before.issues
        if state.choices[i.key] != KEEP
    ]  # fmt: skip


def execute() -> None:
    try:
        with st.spinner("Repairing and checking again"):
            state.run = run(
                state.dataset, state.before, current_plan(), state.rules, state.settings,
                state.get("engine", "great_expectations"),
            )  # fmt: skip
            state.files = bundle(state.run)
            state.archive = to_zip(state.files)
            state.ran_with = signature()
    except ValueError as exc:
        st.error(str(exc))
        return
    state.go_to = "Results"
    st.rerun()


def signature() -> tuple[Any, ...]:
    return (current_plan(), rules_to_yaml(state.rules), state.get("engine", "great_expectations"))


# --- rules -------------------------------------------------------------------------------------


def rules() -> None:
    before: Assessment = state.before
    st.write(
        "Rules describe what correct data looks like. They are checked before and after repair."
    )
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        engine = st.segmented_control(
            "Check with", list(ENGINES), default=state.get("engine", "great_expectations"),
            format_func=ENGINES.get, required=True, key="engine_choice",
        )  # fmt: skip
        state.engine = engine
    with right:
        if st.button("Suggest rules", icon=":material/auto_awesome:", width="stretch"):
            known = [r.to_dict() for r in state.rules]
            state.rules += [r for r in suggest_rules(before.profiles) if r.to_dict() not in known]

    add_rule(list(before.profiles))
    with st.expander("Load or save rules as YAML"):
        edited = st.text_area("Rules", rules_to_yaml(state.rules), height=240)
        a, b = st.columns(2)
        if a.button("Use this YAML", width="stretch"):
            try:
                state.rules = rules_from_yaml(edited)
                st.rerun()
            except RuleError as exc:
                st.error(str(exc))
        b.download_button(
            "Download YAML", rules_to_yaml(state.rules), "rules.yaml", width="stretch"
        )

    if not state.rules:
        st.info("No rules yet. Add one, or let the data suggest a first draft.")
        return
    with st.spinner("Checking rules"):
        found = validate(before.frame, state.rules, before.profiles, state.settings, engine)
    st.subheader("On the uploaded data")
    for i, result in enumerate(found):
        text, status, remove = st.columns([6, 3, 1], vertical_alignment="center")
        warning = " · warning only" if result.rule.severity == "warning" else ""
        text.text(result.rule.describe() + warning)
        status.text(outcome(result))
        if remove.button("", icon=":material/delete:", key=f"remove-{i}", help="Remove this rule"):
            state.rules.pop(i)
            st.rerun()


def outcome(result: RuleResult) -> str:
    text = STATUS[result.status]
    if result.failed_rows and result.status == "passed":
        text += " within tolerance"
    if result.failed_rows:
        text += f", {len(result.failed_rows):,} of {result.checked:,} rows fail"
    return f"{text}. {result.message}" if result.message else text


def add_rule(columns: list[str]) -> None:
    with st.expander("Add a rule", expanded=not state.rules):
        a, b = st.columns(2)
        column = a.selectbox("Column", columns, key="rule_column")
        kind = b.selectbox("Check", list(RULE_TYPES), format_func=RULE_TYPES.get, key="rule_type")
        item: dict[str, Any] = {"type": kind, "column": column}
        if kind in ("between", "length"):
            low = a.text_input("At least", key="rule_min", placeholder="No lower limit")
            high = b.text_input("At most", key="rule_max", placeholder="No upper limit")
            item |= {k: number(v) for k, v in (("min", low), ("max", high)) if v.strip()}
        elif kind == "in_set":
            values = a.text_input("Allowed values, separated by commas", key="rule_values")
            item["values"] = [v.strip() for v in values.split(",") if v.strip()]
        elif kind == "regex":
            item["pattern"] = a.text_input("Regular expression for the whole value", key="rule_re")
        elif kind == "type":
            item["dtype"] = a.selectbox("Type", DATA_TYPES, key="rule_dtype")
        elif kind == "column_order":
            item["other"] = a.selectbox("Larger column", columns, key="rule_other")
        elif kind == "unique_together":
            item["columns"] = a.multiselect("Together with", columns, key="rule_columns")
        c, d = st.columns(2)
        item["mostly"] = (
            c.slider("Share of values that must pass", 50, 100, 100, format="%d%%") / 100
        )
        item["severity"] = d.selectbox("If it fails", ["error", "warning"])
        if st.button("Add rule"):
            try:
                state.rules += rules_from_dicts([item])
                st.rerun()
            except RuleError as exc:
                st.error(str(exc).removeprefix("Rule 1 is not valid. "))


def number(text: str) -> float | str:
    try:
        return float(text)
    except ValueError:
        return text.strip()  # a date limit


# --- results -----------------------------------------------------------------------------------


def results() -> None:
    if "run" not in state:
        st.info("Choose your repairs and press Apply to see the results here.")
        if st.button("Apply repairs", type="primary"):
            execute()
        return
    if state.ran_with != signature():
        st.warning("Your repairs or rules changed since this run.")
        if st.button("Apply again", type="primary"):
            execute()
    done = state.run
    before, after = done.before.scorecard, done.after.scorecard
    scores(after, before)

    left, right = st.columns([3, 2])
    with left:
        comparison(before, after)
    with right:
        st.dataframe(
            [
                {
                    "Measure": label,
                    "Before": f"{getattr(before, f):,}",
                    "After": f"{getattr(after, f):,}",
                }
                for label, f in (
                    ("Rows", "rows"), ("Columns", "columns"), ("Missing cells", "missing_cells"),
                    ("Invalid values", "invalid_cells"),
                    ("Inconsistent values", "inconsistent_cells"),
                    ("Repeated rows", "repeated_rows"),
                )
            ],
            hide_index=True,
            width="stretch",
        )  # fmt: skip
    if done.cleaned.filled_cells:
        st.warning(
            f"{done.cleaned.filled_cells:,} gaps were filled with estimated or chosen values. "
            "They raise completeness, but they are not observed data."
        )

    st.subheader("Download")
    stem = Path(done.dataset.name).stem
    a, b, c = st.columns(3)
    a.download_button("Everything (zip)", state.archive, f"{stem}_quality.zip", type="primary",
                      width="stretch", on_click="ignore")  # fmt: skip
    name = f"{stem}_cleaned.csv"
    b.download_button("Cleaned data (CSV)", state.files[name], name, width="stretch",
                      on_click="ignore")  # fmt: skip
    c.download_button("Audit report (HTML)", state.files["audit_report.html"], "audit_report.html",
                      width="stretch", on_click="ignore")  # fmt: skip

    if done.rules_after:
        st.subheader("Rules")
        st.dataframe(
            [
                {"Rule": x.rule.describe(), "Severity": x.rule.severity, "Before": outcome(x),
                 "After": outcome(y)}
                for x, y in zip(done.rules_before, done.rules_after, strict=True)
            ],
            hide_index=True,
            width="stretch",
        )  # fmt: skip

    st.subheader("What changed")
    st.dataframe(
        [
            {"Repair": x.description, "Cells changed": x.cells_changed,
             "Rows removed": x.rows_removed}
            for x in done.cleaned.actions
        ],
        hide_index=True,
        width="stretch",
    )  # fmt: skip
    changes = done.cleaned.changes
    with st.expander(f"Change log ({changes.height:,} cells)"):
        st.dataframe(changes.head(1000), hide_index=True, width="stretch")
        if changes.height > 1000:
            st.caption("Showing the first 1,000. The download has all of them.")
    if done.cleaned.removed_rows.height:
        with st.expander(f"Removed rows ({done.cleaned.removed_rows.height:,})"):
            st.dataframe(done.cleaned.removed_rows.head(1000).rename({ROW: "row"}), hide_index=True)
    if done.after.issues:
        st.subheader("Still open")
        st.dataframe(
            [
                {"Problem": i.label, "Column": i.column or "(whole row)", "Severity": i.severity,
                 "Count": i.count, "Explanation": i.explanation}
                for i in done.after.issues
            ],
            hide_index=True,
            width="stretch",
        )  # fmt: skip


def comparison(before: Scorecard, after: Scorecard) -> None:
    names = ["overall", *WEIGHTS]
    points = [
        {"measure": n.capitalize(), "version": label, "score": getattr(card, n)}
        for n in names
        for label, card in (("Before", before), ("After", after))
    ]
    lowest = min(p["score"] for p in points)
    floor_at = max(0, int(lowest // 5) * 5 - (5 if lowest % 5 < 1 else 0))
    base = alt.Chart(alt.Data(values=points)).encode(
        y=alt.Y("measure:N", sort=[n.capitalize() for n in names], title=None),
        x=alt.X(
            "score:Q",
            title="Score",
            scale=alt.Scale(domain=[floor_at, 100]),
            axis=alt.Axis(tickCount=5),
        ),
    )
    line = base.mark_line(color=LINE, strokeWidth=3).encode(detail="measure:N")
    dots = base.mark_point(filled=True, size=130, opacity=1, stroke="#ffffff", strokeWidth=2)
    dots = dots.encode(
        color=alt.Color(
            "version:N",
            scale=alt.Scale(domain=["Before", "After"], range=[GRAY, TEAL]),
            legend=alt.Legend(title=None, orient="top"),
        ),
        order=alt.Order("version:N", sort="descending"),
        tooltip=[
            alt.Tooltip("measure:N", title="Measure"),
            alt.Tooltip("version:N", title="Version"),
            alt.Tooltip("score:Q", format=".2f", title="Score"),
        ],
    )
    chart = (line + dots).properties(title="Quality before and after", height=230)
    st.altair_chart(style(chart), theme=None)


main()
