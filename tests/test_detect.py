from __future__ import annotations

from conftest import column, csv, kinds, look


def test_finds_exactly_the_planted_problems(orders_before, planted):
    """Every planted cell is found and nothing else is. Copied rows repeat the problems of their
    original, so they are set aside here."""
    copies = set(planted["duplicate_rows:"])
    found = {
        i.key: sorted(set(i.rows) - copies) if i.kind != "duplicate_rows" else i.rows
        for i in orders_before.issues
    }
    for key, rows in planted.items():
        kind, name = key.split(":")
        got = found[key]
        if kind == "missing":  # placeholders count as missing too, but not in these columns
            assert f"placeholder:{name}" not in planted
        assert got == sorted(rows), key
    unplanned = set(found) - set(planted)
    assert unplanned == {
        "missing:unit_price", "missing:status", "constant:channel", "empty_column:legacy_code",
    }  # fmt: skip


def test_clean_data_has_no_issues():
    data = csv("id,city\n" + "\n".join(f"{i},{'Pune' if i % 2 else 'Agra'}" for i in range(40)))
    result = look(data)
    assert result.issues == []
    assert result.scorecard.overall == 100


def test_placeholders_are_configurable():
    values = ["NA", "ZA", "ZW", "NA"]
    assert kinds(look(column(values)))["placeholder"] == [1, 4]
    assert "placeholder" not in kinds(look(column(values), missing_tokens=("null",)))


def test_uniform_layout_is_not_a_format_problem():
    assert "mixed_format" not in kinds(look(column(["25/03/2024", "26/03/2024"])))
    assert "mixed_format" not in kinds(look(column(["Yes", "No", "Yes"])))


def test_labels_differing_by_case_or_punctuation():
    values = ["New Delhi"] * 5 + ["new-delhi", "NEW DELHI", "Pune", "Pune", "Pune"]
    issue = next(i for i in look(column(values)).issues if i.kind == "label_variants")
    assert issue.rows == [6, 7]
    assert set(issue.details["mapping"].values()) == {"New Delhi"}


def test_numbered_labels_are_not_typos():
    values = ["Region 1"] * 30 + ["Region 2"]
    assert "possible_typos" not in kinds(look(column(values)))


def test_repeated_ids_ignore_exact_copies():
    body = "".join(f"{i},v{i}\n" for i in range(1, 41))
    result = look(csv("user_id,v\n" + body + "40,v40\n39,other\n"))
    assert kinds(result, None)["duplicate_rows"] == [41]
    assert kinds(result, "user_id")["duplicate_ids"] == [39, 42]
    assert result.scorecard.repeated_rows == 2


def test_foreign_keys_are_not_called_identifiers():
    data = csv("user_id,v\n" + "".join(f"{i % 10},v{i}\n" for i in range(40)))
    assert "duplicate_ids" not in kinds(look(data), "user_id")


def test_outliers_need_enough_data():
    assert "outliers" not in kinds(look(column(["1", "2", "3", "999"])))
    assert kinds(look(column([*map(str, range(1, 31)), "999"])))["outliers"] == [31]


def test_one_bad_cell_counts_once_in_consistency():
    values = ["New Delhi"] * 6 + [" NEW  DELHI ", "Pune", "Pune", "Pune"]
    result = look(column(values))
    assert {"whitespace", "label_variants"} <= set(kinds(result))
    assert result.scorecard.inconsistent_cells == 1


def test_odd_column_names_and_values():
    result = look(csv('"a.b[0]","^x$"\n"{n}",1\n"{0}",2\n" {n}",3\n'))
    assert kinds(result, "a.b[0]")["whitespace"] == [3]
