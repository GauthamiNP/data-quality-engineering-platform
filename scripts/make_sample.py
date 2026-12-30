"""Generate the demo dataset: synthetic orders with problems planted at known rows.

The planted rows are written next to the data, and the tests check that every one is found.
"""

from __future__ import annotations

import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "sample_data"
CITIES = ["Bengaluru", "Mumbai", "New Delhi", "Chennai", "Hyderabad", "Pune"]
FIRST = [
    "Asha",
    "Ravi",
    "Meera",
    "Kiran",
    "Divya",
    "Arjun",
    "Sana",
    "Vikram",
    "Nila",
    "Rohan",
    "Priya",
    "Dev",
    "Isha",
    "Kabir",
]
LAST = ["Rao", "Iyer", "Khan", "Shah", "Das", "Menon", "Gupta", "Nair", "Bose", "Reddy"]
FIELDS = ["order_id", "customer", "email", "city", "order_date", "ship_date", "quantity",
          "unit_price", "status", "newsletter", "pin_code", "channel", "legacy_code"]  # fmt: skip


def build(rows: int = 600, seed: int = 11) -> tuple[list[dict[str, str]], dict[str, list[int]]]:
    rng = random.Random(seed)
    data = []
    for i in range(rows):
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        ordered = date(2025, 1, 1) + timedelta(days=rng.randrange(365))
        data.append({
            "order_id": f"ORD-{10001 + i}",
            "customer": name,
            "email": f"{name.lower().replace(' ', '.')}{rng.randrange(100)}@example.com",
            "city": rng.choice(CITIES),
            "order_date": ordered.isoformat(),
            "ship_date": (ordered + timedelta(days=rng.randrange(1, 8))).isoformat(),
            "quantity": str(rng.randrange(1, 11)),
            "unit_price": f"{rng.uniform(150, 2500):.2f}",
            "status": rng.choice(["delivered"] * 6 + ["shipped"] * 2 + ["cancelled"]),
            "newsletter": rng.choice(["true", "false"]),
            "pin_code": f"{rng.randrange(1000, 899999):06d}",
            "channel": "online",
            "legacy_code": "",
        })  # fmt: skip

    planted: dict[str, list[int]] = {}

    def plant(label: str, field: str, count: int, change) -> None:  # type: ignore[no-untyped-def]
        """Spoil ``count`` cells of a column that nothing else has spoiled."""
        free = [i for i in range(rows) if (i, field) not in used]
        for i in sorted(rng.sample(free, count)):
            used.add((i, field))
            data[i][field] = change(data[i][field])
            planted.setdefault(f"{label}:{field}", []).append(i + 1)

    used: set[tuple[int, str]] = set()
    plant("missing", "email", 32, lambda v: "")
    plant("missing", "quantity", 24, lambda v: "")
    plant("placeholder", "unit_price", 14, lambda v: rng.choice(["N/A", "null", "-"]))
    plant("placeholder", "status", 9, lambda v: "N/A")
    plant("whitespace", "customer", 18, lambda v: rng.choice([f" {v}", f"{v}  "]))
    plant("label_variants", "city", 40, lambda v: rng.choice([v.upper(), v.lower()]))
    plant("possible_typos", "city", 3, lambda v: "Bengalru")
    layouts = ["%d/%m/%Y", "%d %b %Y"]
    plant("mixed_format", "order_date", 45,
          lambda v: date.fromisoformat(v).strftime(rng.choice(layouts)))  # fmt: skip
    plant("mixed_format", "unit_price", 20, lambda v: f"₹{float(v):,.2f}")
    plant("type_mismatch", "quantity", 6, lambda v: rng.choice(["two", "five", "ten pcs"]))
    plant("invalid_format", "email", 11, lambda v: v.replace("@", " at "))
    plant("outliers", "unit_price", 4, lambda v: f"{rng.uniform(90000, 99000):.2f}")
    plant("mixed_format", "newsletter", 30, lambda v: {"true": "Yes", "false": "No"}[v])

    for original in sorted(rng.sample(range(rows), 15)):
        data.append(dict(data[original]))
        planted.setdefault("duplicate_rows:", []).append(len(data))
    for _ in range(3):
        data.append(dict.fromkeys(FIELDS, ""))
        planted.setdefault("empty_rows:", []).append(len(data))
    return data, planted


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data, planted = build()
    with (OUT / "messy_orders.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    truth = json.dumps(planted, indent=2)
    (OUT / "messy_orders_planted.json").write_text(truth + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
