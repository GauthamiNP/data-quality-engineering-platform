from __future__ import annotations

import pytest
from conftest import csv

from dqplatform.ingest import IngestError, load_bytes


def rows(data):
    return data.frame.drop("__dq_row__").rows()


def test_csv_keeps_text_exactly():
    data = csv("code,amount,note\n00123,1.50,N/A\n")
    assert rows(data) == [("00123", "1.50", "N/A")]


@pytest.mark.parametrize("mark", [",", ";", "\t", "|"])
def test_delimiters(mark):
    data = csv(f"a{mark}b\n1{mark}2\n3{mark}4\n")
    assert rows(data) == [("1", "2"), ("3", "4")]


def test_quoted_commas_and_newlines():
    assert rows(csv('a,b\n"x, y","two\nlines"\n')) == [("x, y", "two\nlines")]


def test_uneven_rows_lose_nothing_and_are_reported():
    data = csv("a,b\n1,2,surplus\n3\n5,6\n")
    assert data.columns == ["a", "b", "extra_field_1"]
    assert rows(data) == [("1", "2", "surplus"), ("3", None, None), ("5", "6", None)]
    assert any("more fields" in n for n in data.notes)
    assert any("fewer fields" in n for n in data.notes)


def test_repeated_and_blank_headers():
    data = csv("id,id,, id_2 \n1,2,3,4\n")
    assert data.columns == ["id", "id_3", "column_3", "id_2"]


@pytest.mark.parametrize(
    ("encoding", "note"), [("utf-8-sig", ""), ("utf-16", "UTF-16"), ("cp1252", "1252")]
)
def test_encodings(encoding, note):
    data = load_bytes("name\ncafé\nzoë\n".encode(encoding), "x.csv")
    assert rows(data) == [("café",), ("zoë",)]
    assert note in " ".join(data.notes)


@pytest.mark.parametrize(
    "text",
    [
        '[{"a": 1, "b": {"c": 2.50}}, {"a": null}]',
        '{"a": 1, "b": {"c": 2.50}}\n{"a": null}\n',
        '{"count": 2, "items": [{"a": 1, "b": {"c": 2.50}}, {"a": null}]}',
    ],
)
def test_json_shapes(text):
    data = load_bytes(text.encode(), "x.json")
    assert data.columns == ["a", "b.c"]
    assert rows(data) == [("1", "2.50"), (None, None)]


def test_json_keeps_long_numbers_booleans_and_lists():
    data = load_bytes(b'[{"id": 12345678901234567890, "ok": true, "tags": ["a", 1]}]', "x.json")
    id_, ok, tags = rows(data)[0]
    assert (id_, ok) == ("12345678901234567890", "true")
    assert tags.startswith('["a"')


def test_json_columns_layout():
    assert rows(load_bytes(b'{"a": [1, 2], "b": ["x", "y"]}', "x.json")) == [("1", "x"), ("2", "y")]


@pytest.mark.parametrize(
    ("content", "name", "message"),
    [
        (b"", "x.csv", "empty"),
        (b"a,b\n", "x.csv", "no data rows"),
        (b"a", "x.xlsx", "Unsupported"),
        (b"PK\x00\x01", "x.csv", "binary"),
        (b"{oops", "x.json", "not valid"),
        (b"[1, 2]", "x.json", "object"),
        (b"[]", "x.json", "list of records"),
        (b'{"a": 1}\nnope\n', "x.jsonl", "Line 2"),
    ],
)
def test_bad_files_explain_themselves(content, name, message):
    with pytest.raises(IngestError, match=message):
        load_bytes(content, name)
