"""Validation rules that do not depend on the engine that runs them."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .profile import ColumnProfile
from .typing_rules import NUMERIC

RuleType = Literal[
    "not_null", "unique", "between", "in_set", "regex", "length", "type", "column_order",
    "unique_together",
]  # fmt: skip

RULE_TYPES: dict[str, str] = {
    "not_null": "Has a value",
    "unique": "Has no repeats",
    "between": "Is within a range",
    "in_set": "Is one of a list",
    "regex": "Matches a pattern",
    "length": "Has a text length in range",
    "type": "Can be read as a type",
    "column_order": "Is not greater than another column",
    "unique_together": "Is unique in combination",
}
DATA_TYPES = ("integer", "float", "boolean", "date", "datetime")


class RuleError(ValueError):
    """A rule is not usable. The message is written for the person who wrote it."""


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: RuleType
    column: str
    other: str | None = None  # column_order: the column that must be the larger one
    columns: list[str] | None = None  # unique_together: the columns combined with ``column``
    min: float | str | None = None
    max: float | str | None = None
    values: list[str] | None = None
    pattern: str | None = None
    dtype: str | None = None
    # Share of checked values that must pass, for rules with a tolerated error rate.
    mostly: Annotated[float, Field(gt=0, le=1)] = 1.0
    severity: Literal["error", "warning"] = "error"

    @model_validator(mode="before")
    @classmethod
    def _readable_yaml(cls, data: Any) -> Any:
        """Accept what people naturally write in YAML: bare numbers in lists and bare dates."""
        if isinstance(data, dict):
            data = dict(data)
            if isinstance(data.get("values"), list):
                data["values"] = [
                    str(v).lower() if isinstance(v, bool) else str(v) for v in data["values"]
                ]
            for bound in ("min", "max"):
                if hasattr(data.get(bound), "isoformat"):
                    data[bound] = data[bound].isoformat()
        return data

    @model_validator(mode="after")
    def _complete(self) -> Rule:
        if self.type in ("between", "length"):
            if self.min is None and self.max is None:
                raise ValueError(f"a '{self.type}' rule needs a min, a max, or both")
            if isinstance(self.min, float) and isinstance(self.max, float) and self.min > self.max:
                raise ValueError("min is greater than max")
        if self.type == "length" and (isinstance(self.min, str) or isinstance(self.max, str)):
            raise ValueError("a 'length' rule needs numbers")
        if self.type == "in_set" and not self.values:
            raise ValueError("an 'in_set' rule needs a list of values")
        if self.type == "regex":
            if not self.pattern:
                raise ValueError("a 'regex' rule needs a pattern")
            try:
                re.compile(self.pattern)
            except re.error as exc:
                raise ValueError(f"the pattern is not valid: {exc}") from exc
        if self.type == "type" and self.dtype not in DATA_TYPES:
            raise ValueError(f"a 'type' rule needs a dtype from {', '.join(DATA_TYPES)}")
        if self.type == "column_order" and (not self.other or self.other == self.column):
            raise ValueError("a 'column_order' rule needs a different 'other' column")
        if self.type == "unique_together" and not set(self.columns or []) - {self.column}:
            raise ValueError("a 'unique_together' rule needs at least one more column")
        return self

    def used_columns(self) -> list[str]:
        extra = [self.other] if self.other else []
        return list(dict.fromkeys([self.column, *extra, *(self.columns or [])]))

    def describe(self) -> str:
        c = f"'{self.column}'"
        span = " and ".join(
            f"{word} {bound:g}" if isinstance(bound, float) else f"{word} {bound}"
            for word, bound in (("at least", self.min), ("at most", self.max))
            if bound is not None
        )
        if self.min is not None and self.min == self.max:
            span = f"exactly {self.min:g}" if isinstance(self.min, float) else f"{self.min}"
        text = {
            "not_null": f"{c} always has a value",
            "unique": f"{c} has no repeats",
            "between": f"{c} is {span}",
            "in_set": f"{c} is one of {_short_list(self.values or [])}",
            "regex": f"{c} matches {self.pattern}",
            "length": f"{c} has {span} characters",
            "type": f"{c} can be read as {self.dtype}",
            "column_order": f"{c} is not greater than '{self.other}'",
            "unique_together": " + ".join(f"'{x}'" for x in self.used_columns())
            + " are unique together",
        }[self.type]
        return text + (f" (for {self.mostly:.0%} of values)" if self.mostly < 1 else "")

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True, exclude_defaults=True)


def _short_list(values: list[str]) -> str:
    shown = ", ".join(values[:6])
    return shown + (f" and {len(values) - 6} more" if len(values) > 6 else "")


def rules_from_dicts(items: Any) -> list[Rule]:
    if isinstance(items, dict):
        items = items.get("rules")
    if not isinstance(items, list):
        raise RuleError("The rules file needs a top-level 'rules' list.")
    rules = []
    for number, item in enumerate(items, start=1):
        try:
            rules.append(Rule.model_validate(item))
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"])
            message = first["msg"].removeprefix("Value error, ")
            prefix = f"{where}: " if where else ""
            raise RuleError(f"Rule {number} is not valid. {prefix}{message}") from exc
    return rules


def rules_from_yaml(text: str) -> list[Rule]:
    try:
        return rules_from_dicts(yaml.safe_load(text))
    except yaml.YAMLError as exc:
        raise RuleError(f"The rules file is not valid YAML: {exc}") from exc


def rules_to_yaml(rules: list[Rule]) -> str:
    return yaml.safe_dump(
        {"rules": [r.to_dict() for r in rules]}, sort_keys=False, allow_unicode=True
    )


def load_rules(path: str | Path) -> list[Rule]:
    return rules_from_yaml(Path(path).read_text(encoding="utf-8"))


def suggest_rules(profiles: dict[str, ColumnProfile]) -> list[Rule]:
    """Draft rules from what the data mostly looks like. A person should review them."""
    rules: list[Rule] = []
    for name, p in profiles.items():
        if p.role == "empty":
            continue
        if p.role == "identifier":
            rules += [Rule(type="not_null", column=name), Rule(type="unique", column=name)]
        elif p.missing == 0:
            rules.append(Rule(type="not_null", column=name))
        if p.type.kind in DATA_TYPES:
            rules.append(Rule(type="type", column=name, dtype=p.type.kind))
        if p.type.kind in NUMERIC and p.role == "measure" and p.stats.get("q1", -1) >= 0:
            rules.append(Rule(type="between", column=name, min=0.0))
        if p.role == "email":
            rules.append(Rule(type="regex", column=name, pattern=r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}"))
    return rules
