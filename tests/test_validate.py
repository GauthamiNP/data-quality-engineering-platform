from __future__ import annotations

import pytest
from conftest import SAMPLES, csv

from dqplatform.rules import (
    Rule,
    RuleError,
    load_rules,
    rules_from_yaml,
    rules_to_yaml,
    suggest_rules,
)
from dqplatform.validate import ENGINES, validate

DATA = csv(
    "id,age,start,end,mail,zip,ok\n"
    "1,30,2024-01-01,2024-01-05,a@b.co,01234,true\n"
    "2,-4,2024-02-01,2024-01-20,bad,12,false\n"
    "2,51,2024-03-01,,c@d.org,56789,true\n"
    "4,abc,2024-04-01,2024-04-02,N/A,00001,false\n"
    ",60,2024-05-01,2024-05-01,e@f.in,99999,true\n"
    "6,61,2024-06-01,2024-06-03,g@h.in,99998,true\n"
)
CASES = [
    (Rule(type="not_null", column="id"), [5]),
    (Rule(type="unique", column="id"), [2, 3]),
    (Rule(type="between", column="age", min=0, max=60), [2, 6]),
    (Rule(type="between", column="start", min="2024-02-01"), [1]),
    (Rule(type="in_set", column="age", values=["30", "51", "60", "61"]), [2]),
    (Rule(type="in_set", column="ok", values=["true"]), [2, 4]),
    (Rule(type="in_set", column="mail", values=["a@b.co", "bad"]), [3, 5, 6]),
    (Rule(type="regex", column="mail", pattern=r"[a-z]@[a-z]\.\w+"), [2]),
    (Rule(type="regex", column="age", pattern=r"\d+"), [2, 4]),
    (Rule(type="length", column="zip", min=5, max=5), [2]),
    (Rule(type="type", column="age", dtype="integer"), [4]),
    (Rule(type="column_order", column="start", other="end"), [2]),
    (Rule(type="unique_together", column="id", columns=["ok"]), []),
    (Rule(type="unique_together", column="ok", columns=["ok", "zip"]), []),
]


@pytest.mark.parametrize("engine", list(ENGINES))
def test_each_engine_finds_the_same_rows(engine):
    results = validate(DATA.frame, [rule for rule, _ in CASES], engine=engine)
    for result, (rule, rows) in zip(results, CASES, strict=True):
        assert result.status != "error", result.message
        assert result.failed_rows == rows, rule.describe()
        assert result.status == ("failed" if rows else "passed")


def test_engines_agree_on_the_sample(orders, orders_before):
    rules = load_rules(SAMPLES / "orders_rules.yaml") + suggest_rules(orders_before.profiles)
    a, b = (validate(orders.frame, rules, orders_before.profiles, engine=e) for e in ENGINES)
    assert [(r.status, r.checked, r.failed_rows) for r in a] == [
        (r.status, r.checked, r.failed_rows) for r in b
    ]
    assert not any(r.status == "error" for r in a)


@pytest.mark.parametrize("engine", list(ENGINES))
def test_mostly_tolerates_some_failures(engine):
    strict = Rule(type="unique", column="id", mostly=0.7)
    loose = Rule(type="unique", column="id", mostly=0.6)
    results = validate(DATA.frame, [strict, loose], engine=engine)
    assert [r.status for r in results] == ["failed", "passed"]


def test_unusable_rules_become_errors_and_do_not_stop_the_rest():
    rules = [
        Rule(type="not_null", column="absent"),
        Rule(type="between", column="mail", min=1),
        Rule(type="between", column="start", min=5),
        Rule(type="in_set", column="age", values=["x"]),
        Rule(type="column_order", column="age", other="end"),
        Rule(type="not_null", column="zip"),
    ]
    results = validate(DATA.frame, rules)
    assert [r.status for r in results] == ["error"] * 5 + ["passed"]
    assert all(r.message for r in results[:5])


def test_yaml_round_trip():
    rules = load_rules(SAMPLES / "orders_rules.yaml")
    assert rules_from_yaml(rules_to_yaml(rules)) == rules


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("nope: 1", "'rules' list"),
        ("rules: [{type: between, column: a}]", "needs a min"),
        ("rules: [{type: between, column: a, min: 5, max: 1}]", "greater"),
        ("rules: [{type: regex, column: a, pattern: '('}]", "not valid"),
        ("rules: [{type: fancy, column: a}]", "Rule 1"),
        ("rules: [{type: unique}]", "column"),
        ("rules: [", "YAML"),
    ],
)
def test_bad_rules_explain_themselves(text, message):
    with pytest.raises(RuleError, match=message):
        rules_from_yaml(text)
