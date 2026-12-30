"""Read CSV and JSON into a uniform frame of text columns.

Everything is kept as text on purpose. Letting a reader guess types hides exactly the problems
this tool looks for: "N/A" becomes a null, "00123" becomes 123, and one bad cell turns a numeric
column into strings. Types are inferred later, with the original text still available.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from .config import ROW

DELIMITERS = (",", ";", "\t", "|")


class IngestError(ValueError):
    """The file cannot be read. The message is written for the person who uploaded it."""


@dataclass
class Dataset:
    name: str
    format: str
    frame: pl.DataFrame
    sha256: str
    size_bytes: int
    notes: list[str] = field(default_factory=list)

    @property
    def columns(self) -> list[str]:
        return data_columns(self.frame)


def data_columns(frame: pl.DataFrame) -> list[str]:
    return [c for c in frame.columns if c != ROW]


def load_path(path: str | Path) -> Dataset:
    path = Path(path)
    if not path.is_file():
        raise IngestError(f"File not found: {path}")
    return load_bytes(path.read_bytes(), path.name)


def load_bytes(content: bytes, name: str) -> Dataset:
    if not content.strip():
        raise IngestError("The file is empty.")
    suffix = Path(name).suffix.lower()
    text, notes = _decode(content)
    if suffix in {".json", ".jsonl", ".ndjson"}:
        frame, more = _read_json(text)
        fmt = "JSON"
    elif suffix in {".csv", ".tsv", ".txt"}:
        frame, more = _read_csv(text)
        fmt = "CSV"
    else:
        raise IngestError(f"Unsupported file type '{suffix or name}'. Upload a CSV or JSON file.")
    if frame.height == 0:
        raise IngestError("The file has column names but no data rows.")
    frame = frame.with_columns(pl.int_range(1, pl.len() + 1, dtype=pl.Int64).alias(ROW))
    return Dataset(
        name=name,
        format=fmt,
        frame=frame.select([ROW, *data_columns(frame)]),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        notes=notes + more,
    )


def _decode(content: bytes) -> tuple[str, list[str]]:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return content.decode("utf-16"), ["Decoded as UTF-16."]
        except UnicodeDecodeError as exc:
            raise IngestError("The file looks like UTF-16 but cannot be decoded.") from exc
    try:
        text, notes = content.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        text = content.decode("cp1252", errors="replace")
        notes = ["Not valid UTF-8, so it was decoded as Windows-1252. Check accented characters."]
        if "\ufffd" in text:
            notes.append("Some bytes could not be decoded and appear as \ufffd.")
    if "\x00" in text:
        raise IngestError("This looks like a binary file, not text.")
    return text, notes


def sniff_delimiter(text: str) -> str:
    """Pick the delimiter that splits the first lines into the most consistent column count."""
    sample = "\n".join(text.splitlines()[:100])
    best, best_score = ",", 0.0
    for delimiter in DELIMITERS:
        widths = [len(r) for r in csv.reader(io.StringIO(sample), delimiter=delimiter) if r]
        if not widths:
            continue
        width, hits = Counter(widths).most_common(1)[0]
        if width > 1:
            score = hits / len(widths) + min(width, 50) / 1000
            if score > best_score:
                best, best_score = delimiter, score
    return best


def _clean_names(raw: list[str]) -> tuple[list[str], list[str]]:
    names: list[str] = []
    notes: list[str] = []
    used: set[str] = set()
    taken = {r.strip() for r in raw}
    for position, original in enumerate(raw, start=1):
        name = original.strip()
        if not name or name == ROW:
            name = f"column_{position}"
            notes.append(f"Column {position} had no usable name and was called '{name}'.")
        elif name != original:
            notes.append(f"Trimmed spaces around the column name '{name}'.")
        if name in used:
            base, n = name, 2
            while f"{base}_{n}" in used or f"{base}_{n}" in taken:
                n += 1
            name = f"{base}_{n}"
            notes.append(f"Column name '{base}' appears more than once; one is now '{name}'.")
        used.add(name)
        names.append(name)
    return names, notes


def _read_csv(text: str) -> tuple[pl.DataFrame, list[str]]:
    delimiter = sniff_delimiter(text)
    csv.field_size_limit(10_000_000)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    columns: list[list[str | None]] = []
    long_rows: list[int] = []
    short_rows: list[int] = []
    row_number = 0
    try:
        for record in reader:
            if header is None:
                if record and any(v.strip() for v in record):
                    header = record
                    columns = [[] for _ in header]
                continue
            if not record:  # a blank line is not a record
                continue
            row_number += 1
            if len(record) > len(header):
                long_rows.append(row_number)
                while len(columns) < len(record):
                    columns.append([None] * (row_number - 1))
            elif len(record) < len(header):
                short_rows.append(row_number)
            for i, column in enumerate(columns):
                value = record[i] if i < len(record) else None
                column.append(value if value != "" else None)
    except csv.Error as exc:
        raise IngestError(
            f"The CSV could not be parsed near line {reader.line_num}: {exc}"
        ) from exc
    if header is None:
        raise IngestError("The file has no header row.")

    names, notes = _clean_names(header)
    extras = len(columns) - len(names)
    for n in range(1, extras + 1):
        extra = f"extra_field_{n}"
        while extra in names:
            extra += "_"
        names.append(extra)
    if delimiter != ",":
        label = {"\t": "tab", ";": "semicolon", "|": "pipe"}[delimiter]
        notes.append(f"Detected a {label}-separated file.")
    if long_rows:
        notes.append(
            f"{len(long_rows)} row(s) have more fields than the header, first at data row "
            f"{long_rows[0]}. The surplus values are kept in 'extra_field' columns. An unquoted "
            f"delimiter inside a value is the usual cause."
        )
    if short_rows:
        notes.append(
            f"{len(short_rows)} row(s) have fewer fields than the header, first at data row "
            f"{short_rows[0]}. The absent values are treated as missing."
        )
    data = {n: pl.Series(n, c, dtype=pl.String) for n, c in zip(names, columns, strict=True)}
    return pl.DataFrame(data), notes


def _read_json(text: str) -> tuple[pl.DataFrame, list[str]]:
    notes: list[str] = []
    try:
        payload = json.loads(text, parse_float=_Literal, parse_int=_Literal)
    except json.JSONDecodeError as exc:
        payload = _read_json_lines(text, exc)
        notes.append("Read as JSON Lines, one record per line.")

    if isinstance(payload, dict):
        lists = {k: v for k, v in payload.items() if _is_records(v)}
        if len(lists) == 1:
            key, payload = next(iter(lists.items()))
            notes.append(f"Records were taken from the '{key}' field.")
        elif len(lists) > 1:
            raise IngestError(
                "The JSON holds several lists of records "
                f"({', '.join(lists)}). Upload one of them on its own."
            )
        elif payload and all(isinstance(v, list) for v in payload.values()):
            lengths = {len(v) for v in payload.values()}
            if len(lengths) != 1:
                raise IngestError("The JSON columns have different lengths.")
            keys = list(payload)
            payload = [
                dict(zip(keys, row, strict=True)) for row in zip(*payload.values(), strict=True)
            ]
        else:
            payload = [payload]
    if not isinstance(payload, list) or not payload:
        raise IngestError("The JSON must be a list of records.")
    if not all(isinstance(r, dict) for r in payload):
        raise IngestError("Every item in the JSON list must be an object with named fields.")

    records = [_flatten(r) for r in payload]
    if any(isinstance(v, dict) and v for r in payload for v in r.values()):
        notes.append("Nested objects were flattened into dotted column names.")
    keys = list(dict.fromkeys(k for r in records for k in r))
    if not keys:
        raise IngestError("The JSON records have no fields.")
    names, more = _clean_names(keys)
    data = {
        n: pl.Series(n, [_to_text(r.get(k)) for r in records], dtype=pl.String)
        for n, k in zip(names, keys, strict=True)
    }
    return pl.DataFrame(data), notes + more


class _Literal(str):
    """A JSON number kept exactly as written, so long IDs and decimals lose nothing."""


def _read_json_lines(text: str, original: json.JSONDecodeError) -> list[Any]:
    records = []
    lines = [(i, s) for i, s in enumerate(text.splitlines(), start=1) if s.strip()]
    for number, line in lines:
        try:
            records.append(json.loads(line, parse_float=_Literal, parse_int=_Literal))
        except json.JSONDecodeError as exc:
            if not records:
                raise IngestError(
                    f"The JSON is not valid: {original.msg} at line {original.lineno}, "
                    f"column {original.colno}."
                ) from original
            raise IngestError(f"Line {number} is not valid JSON: {exc.msg}.") from exc
    return records


def _is_records(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(v, dict) for v in value)


def _flatten(record: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def _to_text(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return str(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return json.dumps(value, ensure_ascii=False)
