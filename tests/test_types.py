from __future__ import annotations

from datetime import date, datetime

import pytest
from conftest import column, look

from dqplatform.typing_rules import parse


def parsed(values, **settings):
    data = column(values)
    ctype = look(data, **settings).profiles["x"].type
    return ctype, data.frame.select(parse("x", ctype))["x"].to_list()


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        (["1", "2", "-3"], "integer"),
        (["1", "2.5", "1e3"], "float"),
        (["10.00", "20.00"], "float"),
        (["yes", "no", "Yes"], "boolean"),
        (["2024-01-05", "2024-02-01"], "date"),
        (["2024-01-05 10:00", "2024-02-01T09:30:00Z"], "datetime"),
        (["560001", "01234"], "text"),  # leading zeros carry meaning
        (["4111111111111111", "4111111111111112"], "text"),  # too long for exact arithmetic
        (["$5", "€6", "$7"], "text"),  # two currencies must not become one number
        (["a", "b"], "text"),
        (["", "N/A"], "empty"),
    ],
)
def test_inferred_type(values, kind):
    assert parsed(values)[0].kind == kind


def test_numbers():
    _, values = parsed(["1,234.50", "₹12,34,567", "-₹5", "₹-6", "+7", "1,23", "7", "8", "9", "9"])
    assert values == [1234.5, 1234567, -5, -6, 7, None, 7, 8, 9, 9]


def test_dates_in_many_layouts():
    layouts = ["2024-03-25", "25/03/2024", "25-3-2024", "25.03.2024", "25 Mar 2024", "Mar 25, 2024",
               "25 March 2024", "2024/3/25", "25-Mar-2024"]  # fmt: skip
    ctype, values = parsed(layouts)
    assert ctype.day_first and not ctype.ambiguous_dates
    assert values == [date(2024, 3, 25)] * len(layouts)


def test_date_order_follows_the_evidence():
    ctype, values = parsed(["03/25/2024", "03/04/2024"])
    assert not ctype.day_first
    assert values[1] == date(2024, 3, 4)


def test_ambiguous_dates_are_flagged_until_the_user_decides():
    assert parsed(["03/04/2024", "05/06/2024"])[0].ambiguous_dates
    ctype, values = parsed(["03/04/2024", "05/06/2024"], ambiguous_dates="month_first")
    assert not ctype.ambiguous_dates
    assert values[0] == date(2024, 3, 4)


def test_impossible_dates_and_times_do_not_parse():
    good = ["2024-01-01 10:00"] * 8
    assert parsed([*good, "2024-02-30 10:00", "2024-02-01 25:00"])[1][-2:] == [None, None]


def test_offsets_become_utc():
    _, values = parsed(["2024-01-01T10:00:00+05:30", "2024-01-01T10:00:00-02:00"])
    assert values == [datetime(2024, 1, 1, 4, 30), datetime(2024, 1, 1, 12, 0)]
