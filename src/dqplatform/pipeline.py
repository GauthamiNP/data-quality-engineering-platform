"""The whole run in one place, shared by the app and the command line."""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

from .clean import CleanResult, Step, clean
from .config import Settings
from .detect import Issue, detect_issues
from .ingest import Dataset, data_columns
from .metrics import Scorecard, score
from .profile import ColumnProfile, profile_dataset
from .rules import Rule
from .typing_rules import ColumnType
from .validate import Engine, RuleResult, validate


@dataclass
class Assessment:
    """One version of the data with everything measured about it."""

    frame: pl.DataFrame
    profiles: dict[str, ColumnProfile]
    issues: list[Issue]
    scorecard: Scorecard

    @property
    def types(self) -> dict[str, ColumnType]:
        return {name: p.type for name, p in self.profiles.items()}


@dataclass
class Run:
    dataset: Dataset
    settings: Settings
    before: Assessment
    after: Assessment
    cleaned: CleanResult
    engine: Engine
    rules_before: list[RuleResult] = field(default_factory=list)
    rules_after: list[RuleResult] = field(default_factory=list)


def assess(
    frame: pl.DataFrame,
    settings: Settings | None = None,
    baseline: Assessment | None = None,
) -> Assessment:
    """Profile, detect and score. With a baseline, columns are held to the types and roles found
    there, so cleaning cannot raise the score by turning a column into something laxer."""
    settings = settings or Settings()
    profiles = profile_dataset(frame, settings, baseline.types if baseline else None)
    if baseline:
        for name, p in profiles.items():
            if p.role != "empty":
                p.role = baseline.profiles[name].role
    issues = detect_issues(frame, profiles, settings)
    return Assessment(frame, profiles, issues, score(frame, issues))


def run(
    dataset: Dataset,
    before: Assessment,
    plan: list[Step],
    rules: list[Rule] | None = None,
    settings: Settings | None = None,
    engine: Engine = "great_expectations",
) -> Run:
    settings = settings or Settings()
    cleaned = clean(dataset.frame, plan, before.profiles, settings)
    if cleaned.frame.height == 0 or not data_columns(cleaned.frame):
        raise ValueError("This plan removes all of the data. Choose gentler repairs.")
    after = assess(cleaned.frame, settings, before)
    rules = rules or []
    return Run(
        dataset=dataset,
        settings=settings,
        before=before,
        after=after,
        cleaned=cleaned,
        engine=engine,
        rules_before=validate(before.frame, rules, before.profiles, settings, engine),
        rules_after=validate(after.frame, rules, after.profiles, settings, engine),
    )
