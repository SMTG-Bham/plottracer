"""Dates given as the x of reference points, counted in days from 1970."""

import math
import re
from collections.abc import Sequence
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


_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ),
        start=1,
    )
    for name in names
}
_ISO_LABEL = re.compile(r"(\d{4})-(\d{2})(?:-(\d{2})(?:[ T](\d{2}):(\d{2}))?)?")
_MONTH_LABEL = re.compile(r"([A-Za-z]+)\.?\s*(\d{4})")
_DASHES = str.maketrans("\u2010\u2011\u2012\u2013\u2014\u2212", "------")


def label(text: str) -> Day | None:
    """Return the date a tick label names, in days from 1970, or None if none.

    A label names a date if it is an ISO date, by itself or with its day or
    time to the minute left out, such as 2020-03, 2020-03-15 or
    2020-03-15 12:00, or an English month and its year, such as Mar 2020
    or March 2020; a date without its day is the first of its month.
    """
    text = " ".join(text.translate(_DASHES).split())
    if iso := _ISO_LABEL.fullmatch(text):
        year, month, day, hour, minute = (int(part or 0) for part in iso.groups())
        day = day or 1
    elif (named := _MONTH_LABEL.fullmatch(text)) and (
        month := _MONTHS.get(named[1].lower(), 0)
    ):
        year, day, hour, minute = int(named[2]), 1, 0, 0
    else:
        return None
    try:
        moment = datetime(year, month, day, hour, minute, tzinfo=UTC)
    except ValueError:  # such as month 13 or 30 February
        return None
    return Day((moment - EPOCH) / _DAY)


def years(labels: Sequence[str]) -> bool:
    """Return whether tick labels that look like ISO months are years, such as 2008-09.

    A financial or academic year, from one year into the next, is written as
    the first year and the last two digits of the next, as an ISO month is
    written. If every label is so written, and each "month" is the next
    year's last two digits, they are taken for years; a row of months would
    not run so.
    """
    spans = [
        _YEARS.fullmatch(" ".join(text.translate(_DASHES).split())) for text in labels
    ]
    return all(
        span is not None and int(span[2]) == (int(span[1]) + 1) % 100 for span in spans
    )


_YEARS = re.compile(r"(\d{4})-(\d{2})")
_WORD = re.compile(r"\S+")
_ISO_RUN = re.compile(r"\d{4}-\d{2}(?:-\d{2})?")  # ISO dates, as run together


def spans(text: str) -> list[tuple[int, int]]:
    """Return where each date lies in a text of dates run together, if it is one.

    A drawing runs tick labels that lie close together into one text, as in
    Mar 2020 May 2020, or with no space between, as in 2020-012020-02. The
    text's words are taken as dates, of two words or else one, from the
    first; or else, if the text is ISO dates run together, as those. A text
    of fewer than two dates, or of anything else, has none.

    Returns:
        The first and one past the last character of each date.
    """
    line = text.translate(_DASHES)
    words = [word.span() for word in _WORD.finditer(line)]
    found: list[tuple[int, int]] = []
    index = 0
    while index < len(words):
        size = next(
            (
                size
                for size in (2, 1)
                if index + size <= len(words)
                and label(line[words[index][0] : words[index + size - 1][1]])
            ),
            0,
        )
        if not size:
            break
        found.append((words[index][0], words[index + size - 1][1]))
        index += size
    else:
        return found if len(found) > 1 else []
    runs = [run.span() for run in _ISO_RUN.finditer(line)]
    whole = "".join(line[first:last] for first, last in runs) == "".join(line.split())
    if len(runs) > 1 and whole and all(label(line[a:b]) for a, b in runs):
        return runs
    return []
