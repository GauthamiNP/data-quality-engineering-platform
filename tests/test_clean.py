from __future__ import annotations

import pytest
from conftest import column, csv, look

from dqplatform.clean import (
    STRATEGIES,
    Step,
    build_plan,
    clean,
    plan_from_dicts,
    plan_to_dicts,
    suggest,
)
from dqplatform.config import ROW, Settings
from dqplatform.ingest import data_columns


def fix(data, *steps, **settings):
    return clean(data.frame, list(steps), settings=Settings(**settings))


def values(result, name="x"):
    return result.frame[name].to_list()


@pytest.mark.parametrize(
    ("strategy", "value", "expected"),
    [
        ("mean", None, ["1", "2", "6", "3"]),
        ("median", None, ["1", "2", "6", "2"]),
        ("mode", None, ["1", "2", "6", "1"]),
        ("constant", "9", ["1", "2", "6", "9"]),
        ("ffill", None, ["1", "2", "6", "6"]),
        ("bfill", None, ["1", "2", "6", "N/A"]),  # nothing follows, so nothing is invented
        ("drop_rows", None, ["1", "2", "6"]),
    ],
)
def test_filling_gaps(strategy, value, expected):
    result = fix(column(["1", "2", "6", "N/A"]), Step("missing", "x", strategy, value))
    assert values(result) == expected


def test_fill_value_must_fit_the_column():
    data = column(["1", "2", ""])
    with pytest.raises(ValueError, match="whole number"):
        fix(data, Step("missing", "x", "constant", "abc"))
    with pytest.raises(ValueError, match="Give a value"):
        fix(data, Step("missing", "x", "constant"))
    with pytest.raises(ValueError, match="not numeric"):
        fix(column(["a", "b", ""]), Step("missing", "x", "mean"))


def test_standardize_numbers_changes_no_digits():
    data = column(["₹1,234.50", "-₹5.10", "7.123456789", "8.0", "9.0"])
    result = fix(data, Step("mixed_format", "x", "standardize"))
    assert values(result) == ["1234.50", "-5.10", "7.123456789", "8.0", "9.0"]


def test_standardize_dates():
    data = column(["2024-03-25", "26/03/2024", "Mar 27, 2024"])
    result = fix(data, Step("mixed_format", "x", "standardize"))
    assert values(result) == ["2024-03-25", "2024-03-26", "2024-03-27"]


def test_standardize_timestamps_keeps_fractions():
    data = column(["2024-03-25 10:00:00", "26/03/2024 09:05", "2024-03-27T10:00:00.250+01:00"])
    result = fix(data, Step("mixed_format", "x", "standardize"))
    assert values(result) == [
        "2024-03-25 10:00:00", "2024-03-26 09:05:00", "2024-03-27 09:00:00.25",
    ]  # fmt: skip


def test_presets_never_guess_ambiguous_dates():
    result = look(column(["2024-01-02", "03/04/2024", "05/06/2024"]))
    issue = next(i for i in result.issues if i.kind == "mixed_format")
    assert suggest(issue, preset="recommended") == "keep"
    assert suggest(issue, preset="thorough") == "keep"


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [("most_common", "New Delhi"), ("upper", "NEW DELHI"), ("lower", "new delhi")],
)
def test_label_strategies(strategy, expected):
    data = column(["New Delhi"] * 4 + ["new-delhi", "NEW DELHI"])
    result = fix(data, Step("label_variants", "x", strategy))
    assert set(values(result)) == {expected}


def test_duplicates_keep_first_or_last():
    data = csv("a,b\n1,x\n2,y\n1,x \n")
    first = fix(data, Step("duplicate_rows", None, "keep_first"))
    last = fix(data, Step("duplicate_rows", None, "keep_last"))
    assert first.frame[ROW].to_list() == [1, 2]
    assert last.frame[ROW].to_list() == [2, 3]
    assert first.removed_rows[ROW].to_list() == [3]


@pytest.mark.parametrize(
    ("strategy", "expected"), [("keep_first", "a"), ("keep_last", "c"), ("keep_fullest", "b")]
)
def test_repeated_ids(strategy, expected):
    data = csv("user_id,v,w\n1,a,\n1,b,z\n1,c,\n,no id,\n")
    result = fix(data, Step("duplicate_ids", "user_id", strategy))
    assert values(result, "v") == [expected, "no id"]


def test_capped_integers_stay_whole_and_in_range():
    data = column([*map(str, range(1, 31)), "999"])
    result = fix(data, Step("outliers", "x", "cap"))
    assert values(result)[-1].isdigit()
    assert "outliers" not in {i.kind for i in look(column(values(result))).issues}


def test_steps_run_in_a_safe_order():
    data = column(["1", "3", "oops", "N/A", "2", "2", "2"])
    result = fix(
        data,
        Step("missing", "x", "median"),
        Step("type_mismatch", "x", "blank"),
        Step("placeholder", "x", "blank"),
    )
    assert values(result) == ["1", "3", "2", "2", "2", "2", "2"]
    assert result.filled_cells == 2


def test_change_log_replays_to_the_cleaned_data(orders, orders_before):
    """The audit log is complete: applying it to the original gives the cleaned file."""
    plan = build_plan(orders_before.issues, orders_before.profiles, "thorough")
    result = clean(orders.frame, plan, orders_before.profiles)
    removed = set(result.removed_rows[ROW].to_list())
    replay = {r[ROW]: r for r in orders.frame.iter_rows(named=True) if r[ROW] not in removed}
    for change in result.changes.iter_rows(named=True):
        if change["row"] in replay:
            assert replay[change["row"]][change["column"]] == change["before"]
            replay[change["row"]][change["column"]] = change["after"]
    columns = [ROW, *data_columns(result.frame)]
    assert [{c: r[c] for c in columns} for r in replay.values()] == result.frame.to_dicts()


def test_no_steps_means_no_changes(orders, orders_before):
    assert build_plan(orders_before.issues, orders_before.profiles, "none") == []
    assert clean(orders.frame, []).frame.equals(orders.frame)


def test_plan_round_trip_and_validation():
    plan = [Step("whitespace", "x", "trim"), Step("missing", "x", "constant", "0")]
    assert plan_from_dicts(plan_to_dicts(plan)) == plan
    for bad in (
        {"kind": "nope", "column": "x", "strategy": "trim"},
        {"kind": "missing", "column": "x", "strategy": "trim"},
        {"kind": "missing", "strategy": "mode"},
        {"column": "x"},
        "text",
    ):
        with pytest.raises(ValueError):
            plan_from_dicts([bad])
    with pytest.raises(ValueError, match="not in the data"):
        fix(column(["1"]), Step("whitespace", "absent", "trim"))


def test_every_issue_kind_can_be_kept():
    assert all(next(iter(options)) == "keep" for options in STRATEGIES.values())
