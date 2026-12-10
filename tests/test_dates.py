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
