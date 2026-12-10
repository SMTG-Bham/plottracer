"""Tests for dates given as the x of reference points."""

import math

import pytest

from plottracer import dates


@pytest.mark.parametrize(
    ("text", "days"),
    [
        ("1970-01-01", 0),
        ("2020-01-31", 18292),
        ("2020-01-31T12:00", 18292.5),
        ("2020-01-31T12:00+12:00", 18292),
        ("1969-12-31", -1),
    ],
)
def test_parses_iso_dates_in_days_from_1970(text: str, days: float) -> None:
    day = dates.parse(text)
    assert isinstance(day, dates.Day)
    assert day == days


def test_refuses_text_that_is_not_a_date() -> None:
    with pytest.raises(ValueError, match="Invalid isoformat"):
        dates.parse("January")


@pytest.mark.parametrize(
    ("days", "text"), [(18292, "2020-01-31"), (18292.25, "2020-01-31T06:00:00")]
)
def test_writes_days_back_as_they_parse(days: float, text: str) -> None:
    assert dates.Day(days).iso() == text
    assert dates.parse(text) == days


@pytest.mark.parametrize(
    ("days", "figures", "text"),
    [
        (math.nan, 6, ""),
        (18292.0001, 6, "2020-01-31"),
        (18292.5, 6, "2020-01-31T12:00"),
        (18292.25, 6, "2020-01-31T04:48"),  # 18292.2
        (18292.123456, 8, "2020-01-31T02:57"),
    ],
)
def test_writes_cells_as_dates_rounded_as_other_values(
    days: float, figures: int, text: str
) -> None:
    assert dates.cell(days, figures) == text


@pytest.mark.parametrize(
    ("text", "iso"),
    [
        ("2020-03", "2020-03-01"),
        ("2020-03-15", "2020-03-15"),
        ("2020-03-15 12:00", "2020-03-15T12:00:00"),
        ("2020\u201303", "2020-03-01"),  # an en dash, as a drawing may give
        ("Mar 2020", "2020-03-01"),
        ("March  2020", "2020-03-01"),
        ("Sept. 2021", "2021-09-01"),
        ("2020", None),  # a year alone is a number
        ("2020-13", None),
        ("2020-02-30", None),
        ("Foo 2020", None),
        ("0.5", None),
    ],
)
def test_reads_dates_written_as_tick_labels(text: str, iso: str | None) -> None:
    day = dates.label(text)
    assert (day.iso() if day is not None else None) == iso


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        ("Mar 2020 May 2020", ["Mar 2020", "May 2020"]),
        ("2020-01 2020-02 2020-03", ["2020-01", "2020-02", "2020-03"]),
        ("2020-01-012020-03-01", ["2020-01-01", "2020-03-01"]),  # no space between
        ("2020-012020-02", ["2020-01", "2020-02"]),
        ("Mar 2020", []),  # a date alone is no run of them
        ("Mar 2020 and more", []),
        ("2020-01-01 to 2020-02", []),
        ("2020-132020-14", []),
        ("0.5 1.0", []),
    ],
)
def test_parts_dates_run_together(text: str, parts: list[str]) -> None:
    assert [text[first:last] for first, last in dates.spans(text)] == parts


@pytest.mark.parametrize(
    ("labels", "spans"),
    [
        (["2008-09", "2009-10", "2010-11", "2011-12"], True),
        (["2008\u201309", "2009\u201310", "2010\u201311"], True),
        (["2011-12", "2012-01", "2012-02"], False),  # months, the first alike
        (["2020-01", "2020-03", "2020-05"], False),
        (["2008-09", "Mar 2009"], False),
    ],
)
def test_tells_spans_of_years_from_months(labels: list[str], spans: bool) -> None:
    """A financial year, such as 2008-09, is written as an ISO month is."""
    assert dates.years(labels) is spans
