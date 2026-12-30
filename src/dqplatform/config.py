"""Settings shared by every stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# Hidden column holding the 1-based data row number of the source file. It survives every
# repair, so the audit trail can always point back to the original record.
ROW = "__dq_row__"

DEFAULT_MISSING_TOKENS = (
    "na", "n/a", "#n/a", "null", "none", "nan", "nil", "-", "--", "?", "missing", "tbd",
)  # fmt: skip


@dataclass(frozen=True)
class Settings:
    """Tunable thresholds. The defaults favour few false alarms."""

    missing_tokens: tuple[str, ...] = field(default=DEFAULT_MISSING_TOKENS)
    # Share of non-missing values that must parse before a column is given a type.
    type_threshold: float = 0.8
    # Values outside [Q1 - k*IQR, Q3 + k*IQR] are reported as outliers.
    iqr_multiplier: float = 3.0
    # How to read dates such as 03/04/2024 when nothing in the column settles the order.
    ambiguous_dates: Literal["leave", "day_first", "month_first"] = "leave"
    # Similarity (0-1) needed before a rare label is reported as a likely typo.
    typo_similarity: float = 0.85

    def tokens(self) -> list[str]:
        return [t.strip().lower() for t in self.missing_tokens if t.strip()]
