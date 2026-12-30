from __future__ import annotations

import json
from pathlib import Path

import pytest

from dqplatform.config import Settings
from dqplatform.ingest import Dataset, load_bytes, load_path
from dqplatform.pipeline import Assessment, assess

SAMPLES = Path(__file__).resolve().parent.parent / "sample_data"


def csv(text: str) -> Dataset:
    return load_bytes(text.encode(), "test.csv")


def column(values: list[str], name: str = "x") -> Dataset:
    """A one-column file, with a filler column so that blank values are not blank lines."""
    return csv(f"n,{name}\n" + "\n".join(f'{i},"{v}"' for i, v in enumerate(values)) + "\n")


def look(data: Dataset, **settings: object) -> Assessment:
    return assess(data.frame, Settings(**settings))  # type: ignore[arg-type]


def kinds(result: Assessment, name: str | None = "x") -> dict[str, list[int]]:
    return {i.kind: i.rows for i in result.issues if i.column == name}


@pytest.fixture(scope="session")
def orders() -> Dataset:
    return load_path(SAMPLES / "messy_orders.csv")


@pytest.fixture(scope="session")
def orders_before(orders: Dataset) -> Assessment:
    return assess(orders.frame)


@pytest.fixture(scope="session")
def planted() -> dict[str, list[int]]:
    return json.loads((SAMPLES / "messy_orders_planted.json").read_text())
