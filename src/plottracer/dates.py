"""Dates given as the x of reference points, counted in days from 1970."""

import math
from datetime import UTC, datetime, timedelta

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)  # dates are counted in days from it
_DAY = timedelta(days=1)


class Day(float):
    """Days from 1970, as a reference point's x given as a date."""

    __slots__ = ()

    def iso(self) -> str:
        """Return the date, and its time unless it is midnight, as ISO 8601 text."""
        moment = (EPOCH + timedelta(days=self)).replace(tzinfo=None)
        if moment.time() == datetime.min.time():
            return moment.date().isoformat()
        return moment.isoformat()


def parse(text: str) -> Day:
    """Return an ISO date, such as 2020-01-31 or 2020-01-31T12:00, in days from 1970.

    One with a time zone is placed by its offset from UTC, and one without
    is taken as in UTC.

    Raises:
        ValueError: If the text is not an ISO date.
    """
    moment = datetime.fromisoformat(text)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return Day((moment - EPOCH) / _DAY)


def cell(days: float, figures: int) -> str:
    """Return days from 1970 as an ISO date, or nothing if NaN.

    They are rounded to ``figures`` significant figures, as other values
    are, and written as a date if that is a whole number of days, or else
    as a date and time to the minute.
    """
    if math.isnan(days):
        return ""
    rounded = float(f"{days:.{figures}g}")
    moment = (EPOCH + timedelta(days=rounded)).replace(tzinfo=None)
    if rounded.is_integer():
        return moment.date().isoformat()
    return moment.isoformat(timespec="minutes")
