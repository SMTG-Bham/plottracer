"""Read the axes of a plot from the text in its image."""

import contextlib
import functools
import itertools
import math
import os
import re
import unicodedata
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import cv2
import numpy as np
import numpy.typing as npt

from . import dates
from .calibration import Calibration, Point, Tick, to_symlog
from .digitize import Colour, Image, ink_mask

SMALL_IMAGE = 400
"""Maximum image side in pixels for resolution reporting."""

_FAINT_LINE = 38  # minimum contrast from the background for subpixel axis lines
_AXIS_SPAN = 0.45  # minimum fraction of rows or columns occupied by an axis
_DIGIT_GAP = 3  # the digits of a label lie this many pixels apart or less
_TICK_MARK = 2  # tick marks are this many pixels thick or less, unlike labels
_LABEL_GAP = 0.4  # labels run into one line lie this many times its height apart

MIN_TICKS = 3
"""Fewest labelled ticks read on each axis, so that a misread label shows."""

_TICK_TOLERANCE = 0.1  # a tick label this fraction of the tick spacing off is misread
# A year, as categories of years are written, after any tick mark read as a dash.
_YEAR = re.compile(r"-?(18\d\d|19\d\d|20\d\d)")
_STEP_TOLERANCE = 0.01  # a tick value this fraction of a step off the steps is misread
_AXIS_REACH = 3  # an axis line may lie this many pixels beyond the first tick
_TICK_GAP = 0.6  # tick marks and their padding take this many label heights
_LINE_COVER = 0.9  # an axis line has ink along this fraction of its labels' span
_MARK_LENGTH = 2  # a tick mark has ink this many pixels out from its axis line
_SNAP_REACH = 0.25  # a label lies within this fraction of the tick spacing of its tick
_SNAP_SLACK = 2  # labels centred within this many pixels of the tick marks stay put
_RAISED = 0.25  # a superscript sits this fraction of its label's height up or more
_RAISED_TICK = 1.4  # a label this many times taller than usual has a tick on top
_WRITTEN = 1.5  # words this much wider than tall run across, or taller, upwards
_TALL = 1.2  # labels of 2 characters or more this much taller than wide run up or down
_LINE_SPACING = 1.25  # a title's lines lie this many line heights apart or less
_SIZE_SPACING = 1.5  # or this many font sizes, where a drawing gives them
_WORD_SPACING = 1  # the words of a line lie this many line heights apart or less
_TILT = 15  # labels whose characters slant this many degrees or more are slanted
_STEEP = 75  # labels whose characters slant this many degrees or more run up or down
_SLANT = 30  # text tilted this many degrees or more is slanted, not raised
_SMALL = 0.85  # a raised digit at most this fraction of the others' height is smaller
_GLYPH = 0.4  # pieces of ink this fraction of a label's largest or more are characters
_GAP = 1.5  # labels in line this many times their spacing apart lack one between
_SIDEWAYS = 90  # text written upwards is slanted this many degrees, downwards minus
_RIGHT_REACH = 2  # a second y-axis's labels start this many label heights from its line
_CHROMA = 48  # a colour whose channels span this many levels or more is no grey
_SAMPLES = 256  # rows or columns of an image sampled for its background colour
_NUMBER = re.compile(  # 1, -2.5, 1,000, 2.5e-3 or 10%
    r"([+-]?(?:[1-9]\d{0,2}(?:,\d{3})+(?:\.\d*)?|\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)%?",
    re.IGNORECASE,
)
# Engineering notation, as matplotlib's EngFormatter writes it: 1 kHz, 500 Hz
# or 1.5 k, a number with an SI prefix, a unit, or both
_PREFIXES = {
    **dict(zip("yzafpn", (1e-24, 1e-21, 1e-18, 1e-15, 1e-12, 1e-9), strict=True)),
    **dict.fromkeys("µμu", 1e-6),
    **dict(zip("mkMGTPE", (1e-3, 1e3, 1e6, 1e9, 1e12, 1e15, 1e18), strict=True)),
}
_UNITS = (  # units, in an order in which none matches the start of a later one
    "Hz|Pa|eV|Wb|Bq|Gy|Sv|bit|rad|sr|mol|lm|lx|cd|Ohm|Wh|VA|"
    "s|m|g|V|A|W|J|N|Ω|F|H|T|K|B|b|L|l|S|C"
)
_SI = re.compile(
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    rf"(?:([{''.join(_PREFIXES)}])?({_UNITS})|([{''.join(_PREFIXES)}]))"
)
_SWAP = str.maketrans(",.", ".,")  # decimal commas to points, and back
_TRAILING_DASH = re.compile(r"(.*\d%?)-+")  # a tick mark after a y-axis label
_RUN = re.compile(r"(?<=\d)(?=[+-])")  # between numbers run together
_PIECES = {"%": 3, "^": 0}  # pieces of ink drawn for characters not drawn in one
_POWER = re.compile(  # 10^2, 10^{2}, 10-2, 2x10^2 or 2^5: a power, as OCR reads it
    r"(?:(\d+(?:\.\d*)?|\.\d+)[x\u00d7])?"
    r"(?:(\d+(?:\.\d*)?|\.\d+)\^\{?|10(?=[+-]))([+-]?\d+)\}?"
)
_DIGITS = re.compile(r"\d+(?:\.\d+)?")  # 25, or 2^5 read without its superscript
_SCALE = re.compile(r"(?:1e|[x\u00d7]10\^?)([+-]?\d+)")  # 1e-5 or 10 to the -5
_OFFSET = re.compile(  # +1e3, -4.5x10^-2 or +10^3, after any scale factor
    r"(?:(?:1e|[x\u00d7]10\^?)([+-]?\d+))?"
    r"([+-])(?:(\d+(?:\.\d*)?|\.\d+)(?:e|[x\u00d7]10\^?)|10\^)([+-]?\d+)"
)
_OFFSET_LIKE = re.compile(r"[+-].*\d(?:e|[x\u00d7]10).*")  # one not read as above
_TITLE_FACTOR = re.compile(  # a power of ten after a bracket or slash, as in (x10^-3 A)
    r"([(\[/]\s*)(?:[x\u00d7]\s?)?10"
    r"(?:\^\{?([+-]?\d+)\}?|([\u207a\u207b]?[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+))\s*"
)
_EMPTY_BRACKETS = re.compile(r"\s*[(\[]\s*[)\]]")
# Superscript signs and digits, and the degree and ordinal signs that OCR reads
# for a superscript zero.
_SUPERSCRIPT = re.compile(
    r"\^?([\u207a\u207b\u2070\u00b9\u00b2\u00b3\u2074-\u2079\u00b0\u00ba]+)"
)
_PLAIN = str.maketrans(  # minus signs, dashes and superscripts
    "\u2212\u2010\u2011\u2012\u2013\u2014\u2015\ufe63\uff0d"
    "\u207b\u207a\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u00b0\u00ba",
    "----------+012345678900",
)
# Symbols that OCR reads in more than one way, written one way: the increment
# and micro signs as Greek capital delta and small mu, and full-width letters,
# digits and signs, such as the full-width percent sign, as plain ones.
_SYMBOLS = str.maketrans(
    {"\u2206": "\u0394", "\u00b5": "\u03bc"}
    | {chr(code): chr(code - 0xFEE0) for code in range(0xFF01, 0xFF5F)}
)
_RAISED_SIGN = re.compile(  # a sign before a superscript digit, read full size
    r"[-+\u2212\u2010-\u2015\ufe63](?=[\u2070\u00b9\u00b2\u00b3\u2074-\u2079])"
)
_DIGIT = re.compile(r"\d")
_MISREAD_LABELS = 2  # this many left-out tick labels that show a misread axis
_OCR_ASPECT = 4  # an image read by OCR is padded to be at most this thin
_ZERO = re.compile(r"[Oo]")  # a 0 misread, in a label with a digit
_ONE = re.compile(r"[lI|](?=[\dOo.,])")  # a 1 misread, before a digit or point


@dataclass(frozen=True, slots=True)
class Axes:
    """The axes of a plot, read from the text in its image.

    Attributes:
        calibration: The map from pixel to data coordinates, fitted to the
            ticks, whose origin is where the axis lines cross, or, for a
            y-axis on the right alone, where the x-axis line starts, on the
            left; and which is logarithmic along each logarithmic axis.
        x_ticks: The pixel x-coordinate and value of each x-axis tick read,
            left to right.
        y_ticks: The pixel y-coordinate and value of each y-axis tick read,
            bottom to top.
        x_title: The title of the x-axis, or None if there is none.
        y_title: The title of the y-axis, or None if there is none.
        x_offset: The offset printed beside the x-axis, such as +1e3, which
            the values of its ticks include, or 0 if there is none.
        y_offset: The offset printed beside the y-axis, as for the x-axis.
        right: The second y-axis, on the right, whose values differ from
            the left's, as axes of their own, which share this x-axis and
            whose origin lies where the right-hand axis line meets it; or
            None if there is none.
        y_colour: The colour that marks the y-axis, as plots with two
            y-axes often colour each like its curves: that of its tick
            labels, or else of its title, or else of its axis line, the
            first that is not black or grey, as ``_marking`` finds it; or
            None if each is.
        x_dates: Whether the x-axis tick labels are dates, as ``_dated``
            reads them, so that its values are days from 1970.
        x_categories: The names of the categories along the x-axis, in
            order, if its tick labels are words, as ``_categorised`` reads
            them, so that its values are their numbers, from 0; or empty.
    """

    calibration: Calibration
    x_ticks: tuple[Tick, ...]
    y_ticks: tuple[Tick, ...]
    x_title: str | None
    y_title: str | None
    x_offset: float = 0.0
    y_offset: float = 0.0
    right: Axes | None = None
    y_colour: Colour | None = None
    x_dates: bool = False
    x_categories: tuple[str, ...] = ()


class _NoTicksError(ValueError):
    """An axis of a plot has no tick labels, as one shared with another may not.

    Attributes:
        axis: The axis, ``x`` or ``y``.
    """

    def __init__(self, axis: str) -> None:
        lines = "row" if axis == "x" else "column"
        super().__init__(
            f"found no {lines} of {MIN_TICKS} or more numbers to read as "
            f"{axis}-axis ticks"
        )
        self.axis = axis


@dataclass(frozen=True, slots=True)
class _Text:
    """A line of text and its box, in pixels from the bottom-left corner.

    ``score`` is how sure OCR is of the text, from 0 to 1, and ``slant`` the
    angle in degrees, anticlockwise from across, at which the top of the box
    that OCR found around it runs. OCR tilts the box of a slanted text, but
    of a short one with a raised exponent too. ``colour`` is the colour it is
    drawn in, as a drawing gives it, or None if not known, as in an image.
    ``size`` is its font size, as a drawing gives it, or None if not known.
    ``date`` is whether it is a date, as ``_dated`` reads one, and holds
    its days from 1970; ``category`` whether it names a category, as
    ``_categorised`` reads one, and holds its number among them, from 0.
    """

    text: str
    left: float
    bottom: float
    right: float
    top: float
    score: float = 1
    slant: float = 0
    colour: Colour | None = None
    size: float | None = None
    date: bool = False
    category: bool = False

    @property
    def x(self) -> float:
        """Return the middle of the box from left to right."""
        return (self.left + self.right) / 2

    @property
    def y(self) -> float:
        """Return the middle of the box from bottom to top."""
        return (self.bottom + self.top) / 2

    @property
    def plain(self) -> str:
        """Return the text without spaces of any width, and dashes as minus signs.

        Superscripts become plain characters after a caret, so 10 to the
        power of -2 reads as 10^-2.
        """
        text = _SUPERSCRIPT.sub(r"^\1", "".join(self.text.split()))
        return text.translate(_PLAIN)


def read_axes(image: Image) -> Axes:
    """Read the ticks and titles of a plot's axes from the text in its image.

    The x-axis tick labels are the lowest row of at least ``MIN_TICKS``
    numbers, and the y-axis tick labels the leftmost column of at least
    ``MIN_TICKS`` numbers reaching above them, as ``_above`` finds them,
    aligned on the right. Labels whose values do not fall in line with the
    others, such as misread ones, are dropped, as are those on a linear axis
    whose values are off the even steps that the others take.
    Each tick lies at the middle of its label. A scale factor printed where
    plotting libraries put one, such as ``1e-5`` above the y-axis or below
    the right end of the x-axis, multiplies the values of its axis's ticks,
    and an offset printed there, such as +1e3, is added to them.

    Numbers may have decimal points and thousands separators of commas or
    spaces, or decimal commas and thousands separators of points or spaces.
    Numbers such as 0,5 and 1.000,5 read as numbers only with their commas
    and points swapped, while 0.5 and 1,000.5 read as numbers only as
    written, and 1,000 either way. A plot's numbers have decimal commas if
    more read only with commas and points swapped than only as written.

    Numbers may be written as powers, such as 10^2, 2x10^3 or 2^5 with
    superscript exponents. OCR often misses superscripts, reading 2^5 as 25,
    so a label that reads as digits is a power if its last digit is drawn
    raised: the digits drawn full size are its base, the rest its exponent,
    and a raised minus sign before them makes the exponent negative. The base
    of an axis is the one most of its powers have, and a label that reads as
    that base followed by digits is a power of it if its last digit is drawn
    raised, or if most of the other labels on its axis that read as powers of
    it or as it followed by digits show that they are.
    An axis is logarithmic if more of its labels fall in line on a logarithmic
    scale than on a linear one.

    OCR misreads tick labels written at a slant, or upwards or downwards, as
    rotated labels are, or misses some. If the characters of the x-axis tick
    labels slant, and OCR did not read them well, they are read again turned
    level, or a quarter turn each way if written up or down, as by
    ``_with_slanted_labels``, and their digits are not taken for exponents.
    OCR runs y-axis tick labels written upwards or downwards together, and
    misreads some, so if most are tall, or their characters run up or down
    and OCR did not read them well, they are read again turned a quarter
    turn, the way that OCR reads them more surely, as by
    ``_with_vertical_labels``. OCR can also lose characters of a label, such
    as its decimal point, reading 0.5 and 1.0 as 5 and 10, so labels read as
    fewer characters than are drawn in their boxes are dropped, and an axis
    left with too few is refused, as by ``_whole``.

    The axes cross where the axis lines run beside the tick labels. Without
    an axis line, its place is taken to be just beyond the tick labels and
    their tick marks, but no more than halfway to the first tick of the other
    axis, so a curve along that tick is kept. Where the labels are not
    centred on tick marks drawn outside an axis line, but end at them, as
    rotated labels do, each tick lies at the mark nearest the end of its
    label; and where rotated labels are centred on such marks, at the mark
    nearest its middle, as OCR's boxes fit rotated text less well.

    The titles are the nearest lines of text beyond the tick labels, centred
    along their axes, from where the axes cross to the far end of the axis
    line or labels, so a title may be aligned with either end. A title runs
    on over the lines that follow, each within ``_LINE_SPACING`` line heights
    of the one before and aligned with it, and the words of each line lie
    within ``_WORD_SPACING`` line heights of each other, so text further
    along, such as another plot's label, is left out. Texts below the x-axis
    tick labels that are their second lines, such as units under each, are
    not the title. A y-axis title written upwards, as most are,
    is read again turned upright, as OCR reads text written across more
    surely; one whose words are about as wide as tall, such as a single
    letter, is read whichever way OCR is surer of. A power of ten after a
    bracket or a slash in a title, as in Current (x10^-3 A) or Energy /
    10^3 J, multiplies the values of its axis's ticks, and is left out of
    the title.

    A second y-axis, on the right, with other values than the left's, is
    read as axes of its own, as ``_right_column`` finds its labels and
    ``_right_axes`` reads it. If the only column of y-axis tick labels lies
    right of the plot, as ``_right_of`` finds, the y-axis is read there, as
    ``_fit_right`` reads it. The colour that marks each y-axis, if any, is
    that of its tick labels, title or axis line, from the ink of each.

    The text is read with RapidOCR, which the ``ocr`` extra installs.

    Args:
        image: Colour image of a plot.

    Returns:
        The axes, with a calibration fitted to their ticks.

    Raises:
        ModuleNotFoundError: If the ``ocr`` extra is not installed.
        ValueError: If an axis has too few tick labels in line, or read
            whole, the x-axis has them above the plot, as ``_y_column``
            finds, or text where its offset would be does not read as one.
    """
    return _read_axes(image, _read_text(image))


def _read_axes(image: Image, texts: list[_Text], *, retry_small: bool = True) -> Axes:
    """Read the axes of a plot from the lines of text that OCR found in its image.

    See ``read_axes``. If an axis has no tick labels to be read, lines that
    run labels together are parted, as ``_parted_lines`` parts them, and
    failing that, unless not ``retry_small``, each label beside the axes,
    as ``_small_tick_boxes`` finds them, is enlarged and read alone, as OCR
    misses small labels, and lone digits of any size.
    """
    try:
        return _fit_axes(image, texts, ink_mask(image))
    except _NoTicksError:
        parted = _parted_lines(image, ink_mask(image), texts)
        if parted is not None:
            with contextlib.suppress(_NoTicksError):
                return _fit_axes(image, parted, ink_mask(image))
        if not retry_small:
            raise
        faint = np.max(np.abs(image - np.median(image.reshape(-1, 3), axis=0)), axis=2)
        ink = np.asarray(faint > _FAINT_LINE, dtype=np.uint8) * 255
        boxes = _small_tick_boxes(ink > 0)
        if not boxes:
            raise
        ticks = _read_small_ticks(image, boxes)
        # Keep titles and scale factors. The retry replaces the lines whose
        # boxes overlap newly measured ticks, including their misread digits.
        words = [
            t
            for t in texts
            if not any(
                a - 1 <= t.x <= c + 1 and b - 1 <= image.shape[0] - t.y <= d + 1
                for a, b, c, d in boxes
            )
        ]
        return _fit_axes(image, [*words, *ticks], ink)


def _fit_axes(image: Image, texts: list[_Text], ink: npt.NDArray[np.uint8]) -> Axes:
    """Fit and check both axes using measured text and visible ink.

    Tick labels that are dates are read as days from 1970, as ``_dated``
    reads them, and, if no row of numbers is found for the x-axis, a row of
    words below the plot as categories, as ``categorised`` reads them.
    """
    texts, days = _dated(_relabelled(image, ink, texts), ink)
    axes = categorised(lambda chosen: _fit_read(image, chosen, ink), texts)
    return with_dates(axes, days)


def categorised(read: Callable[[list[_Text]], Axes], texts: list[_Text]) -> Axes:
    """Return the axes that ``read`` reads from texts, along categories if need be.

    If ``read`` finds no row of numbers for the x-axis, a row of words below
    the plot is read as categories, as ``_categorised`` finds them, each at
    its number among them, from 0, and the axes name them. So is a row of
    years at even spacing but uneven steps, as ``_years_apart`` finds it,
    before ``read`` reads it.

    Raises:
        ValueError: As ``read`` does, if no row of categories is found either.
    """
    named, names = _years_apart(texts)
    if names:
        return replace(read(named), x_categories=names)
    try:
        return read(texts)
    except _NoTicksError as error:
        named, names = _categorised(texts)
        if error.axis != "x" or not names:
            raise
        return replace(read(named), x_categories=names)


def _years_apart(texts: Sequence[_Text]) -> tuple[list[_Text], tuple[str, ...]]:
    """Return texts with a row of years that are categories read as their numbers.

    The row is the x-axis's, the lowest row of numbers, as ``_lowest_row``
    finds it. Its labels are categories, as on a chart of the years data
    were gathered in, such as 2003, 2004, 2006 and 2012, if they are all
    years from 1800 to 2099, rising, at even steps across the plot, within
    ``_TICK_TOLERANCE`` of the median step, but at uneven steps in years,
    as a time axis would not space them. Yet one year off the even steps
    of the others, such as 1990 before 1992, 1993 and 1994, may be a
    misread year of a time axis, as 2008 for 2005 between 2000 and 2010
    is, and the time axis is read without it, as ``_in_line`` reads it; so
    two years or more must be off the steps that the most take, as
    ``_evenly_stepped`` finds them, unless fewer than ``MIN_TICKS`` take
    them, as a time axis needs. A dash before a year is a tick mark that
    OCR read into a label written up or down. Each label becomes its
    number among them, from 0, left to right. Otherwise the texts are
    returned as they are, and no names.
    """
    numbers = [text for text in texts if _number(_reading(text))]
    try:
        row = sorted(_lowest_row(numbers), key=lambda text: text.x)
    except _NoTicksError:
        return list(texts), ()
    matches = [_YEAR.fullmatch(_reading(text)) for text in row]
    readings = [match[1] for match in matches if match]
    if len(readings) < len(row):
        return list(texts), ()
    years = np.array([float(reading) for reading in readings])
    pixels = np.array([text.x for text in row])
    steps = np.diff(pixels)
    step = float(np.median(steps))
    if (
        np.any(np.diff(years) <= 0)
        or step <= 0
        or np.any(np.abs(steps - step) > _TICK_TOLERANCE * step)
    ):
        return list(texts), ()
    stepped = _most_in_line(pixels, years, _TICK_TOLERANCE * step)
    if np.count_nonzero(stepped) >= MIN_TICKS:
        stepped = _evenly_stepped(pixels, years, stepped)
    taken = np.count_nonzero(stepped)
    if len(row) - taken < _MISREAD_LABELS and taken >= MIN_TICKS:
        return list(texts), ()
    numbered = {id(text): number for number, text in enumerate(row)}
    return [
        replace(text, text=str(numbered[id(text)]), category=True)
        if id(text) in numbered
        else text
        for text in texts
    ], tuple(readings)


def _categorised(texts: Sequence[_Text]) -> tuple[list[_Text], tuple[str, ...]]:
    """Return texts with a row of categories read as their numbers, and their names.

    The row is the highest of ``MIN_TICKS`` or more words written across,
    none a number or a date, that lie wholly below the middle of the lowest
    y-axis tick label, as categories lie below them, at even
    steps, within ``_TICK_TOLERANCE`` of the median step, as a category
    axis spaces them. Each word of it becomes its number among them, from
    0, left to right. Without such a row, or numbers, the texts are
    returned as they are, and no names; and so they are if two or more
    numbers lie wholly below that label, as an x-axis's too few tick labels
    do, as a legend below them is no axis's. The y-axis's tick labels are
    the most numbers that end at one place, as they are aligned right.
    """
    numbers = [text for text in texts if _number(_reading(text))]
    if not numbers:
        return list(texts), ()
    column = max(_groups(numbers, lambda t: t.right), key=len)
    floor = min(text.y for text in column)
    if sum(text.top < floor for text in numbers) > 1:
        return list(texts), ()
    words = [
        text
        for text in texts
        if not (_number(_reading(text)) or text.date)
        and abs(text.slant) != _SIDEWAYS
        and text.top < floor
    ]
    rows = [row for row in _groups(words, lambda t: t.y) if len(row) >= MIN_TICKS]
    for row in reversed(rows):  # the highest first
        row.sort(key=lambda text: text.x)
        steps = np.diff([text.x for text in row])
        step = float(np.median(steps))
        if step > 0 and np.all(np.abs(steps - step) <= _TICK_TOLERANCE * step):
            numbered = {id(text): number for number, text in enumerate(row)}
            return [
                replace(text, text=str(numbered[id(text)]), category=True)
                if id(text) in numbered
                else text
                for text in texts
            ], tuple(" ".join(text.text.split()) for text in row)
    return list(texts), ()


def _dated(
    texts: Sequence[_Text], ink: npt.NDArray[np.uint8] | None = None
) -> tuple[list[_Text], set[float]]:
    """Return texts with dates as days from 1970, if ``MIN_TICKS`` or more are dates.

    A date is a text that ``dates.label`` reads as one, such as 2020-03 or
    Mar 2020, and a text of dates run together is parted, as
    ``_date_parts`` parts it in the image's ``ink``, if given. With fewer,
    the texts are returned as they are, as they are if every date is a span
    of years, such as 2008-09, as ``dates.years`` finds.

    Returns:
        The texts, and the days of those that are dates.
    """
    texts = [part for text in texts for part in _date_parts(text, ink)]
    days = [dates.label(text.text) for text in texts]
    named = [
        text.text for text, day in zip(texts, days, strict=True) if day is not None
    ]
    if len(named) < MIN_TICKS or dates.years(named):
        return list(texts), set()
    return [
        text if day is None else replace(text, text=f"{day:.10g}", date=True)
        for text, day in zip(texts, days, strict=True)
    ], {float(day) for day in days if day is not None}


def _date_parts(text: _Text, ink: npt.NDArray[np.uint8] | None) -> list[_Text]:
    """Return a text of dates run together, such as Mar 2020 May 2020, parted.

    The dates are those that ``dates.spans`` finds. Each lies on a piece of
    the text's ink, as ``_ink_pieces`` finds them, if there are as many
    pieces as dates, and otherwise takes the part of the text's box that its
    characters do. Any other text is returned as it is.
    """
    spans = dates.spans(text.text)
    pieces = _ink_pieces(ink, text) if ink is not None and len(spans) > 1 else []
    if len(pieces) == len(spans):
        places = [(text.left + start, text.left + end) for start, end in pieces]
    else:
        width = (text.right - text.left) / max(len(text.text), 1)
        places = [
            (text.left + first * width, text.left + last * width)
            for first, last in spans
        ]
    return [
        replace(text, text=text.text[first:last], left=left, right=right)
        for (first, last), (left, right) in zip(spans, places, strict=True)
    ] or [text]


def _ink_pieces(ink: npt.NDArray[np.uint8], text: _Text) -> list[tuple[int, int]]:
    """Return the pieces of a level text's ink, from the left of its box.

    Ink less than ``_LABEL_GAP`` times the box's height apart is one piece,
    as the characters and words of a label are, but not labels run together.
    A piece at either end of the box less than half as wide as the widest is
    left out, as OCR's box may take in the end of the label beside it.
    """
    height = ink.shape[0]
    top = max(height - math.ceil(text.top), 0)
    bottom = height - math.floor(text.bottom)
    left = max(math.floor(text.left), 0)
    runs = _strips(ink[top:bottom, left : math.ceil(text.right)].any(axis=0))
    pieces: list[tuple[int, int]] = []
    for start, end in runs:
        if pieces and start - pieces[-1][1] < _LABEL_GAP * (bottom - top):
            pieces[-1] = (pieces[-1][0], end)
        else:
            pieces.append((start, end))
    widest = max((end - start for start, end in pieces), default=0)
    while len(pieces) > 1 and 2 * (pieces[0][1] - pieces[0][0]) < widest:
        pieces.pop(0)
    while len(pieces) > 1 and 2 * (pieces[-1][1] - pieces[-1][0]) < widest:
        pieces.pop()
    return pieces


def with_dates(axes: Axes, days: set[float]) -> Axes:
    """Return axes marked as dated along x, if every x-axis tick is one of ``days``."""
    dated = all(value in days for _, value in axes.x_ticks)
    return replace(axes, x_dates=bool(days) and dated)


def _fit_read(image: Image, texts: list[_Text], ink: npt.NDArray[np.uint8]) -> Axes:
    """Fit and check both axes, as ``_fit_axes`` does, with dates read."""
    numbers = [text for text in texts if _number(_reading(text))]
    # Light ink too, as Otsu's method can split thin grey digits in pieces.
    faint = _contrast(image)
    x_row = _whole(_lowest_row(numbers), faint, "x")
    y_column = _whole(_y_column(numbers, _above(numbers, x_row), x_row), faint, "y")
    # Tick marks run beside the y-axis labels, so they keep the usual height.
    height = float(np.median([text.top - text.bottom for text in y_column]))
    x_axis = _in_line(x_row, lambda t: t.x, "x", ink, height)
    y_axis = _in_line(y_column, lambda t: t.y, "y", ink, height)
    if _right_of(y_column, x_row):
        return _fit_right(image, ink, texts, x_axis, y_axis)
    (x_labels, x_values, *_), (y_labels, y_values, *_) = x_axis, y_axis
    x_line, y_line = _axis_lines(ink > 0, x_labels, y_labels)
    x_pixels = np.array([label.x for label in x_labels])
    y_pixels = np.array([label.y for label in y_labels])
    if y_line is not None:  # the x-axis line, with the x-axis ticks
        marks = _x_marks(ink > 0, y_line, float(np.median([t.right for t in y_labels])))
        ends = [[label.left for label in x_labels], [label.right for label in x_labels]]
        rotated = abs(_glyph_slant(ink, x_labels)) >= _TILT
        x_pixels = _snap([x_pixels, *map(np.array, ends)], marks, rotated=rotated)
    if x_line is not None:
        marks = _y_marks(ink > 0, x_line, float(np.median([t.top for t in x_labels])))
        ends = [[label.bottom for label in y_labels], [label.top for label in y_labels]]
        rotated = abs(_glyph_slant(ink, y_labels)) >= _TILT
        y_pixels = _snap([y_pixels, *map(np.array, ends)], marks, rotated=rotated)
    origin = (
        x_line
        if x_line is not None
        else _beyond([t.right for t in y_labels], x_pixels[0], height),
        y_line
        if y_line is not None
        else _beyond([t.top for t in x_labels], y_pixels[0], height),
    )

    every = _without_second_lines(
        [text for text in texts if text not in {*x_labels, *y_labels}], x_labels
    )
    (x_scale, x_offset), (y_scale, y_offset) = _scales(
        every, origin, x_labels, y_labels
    )
    words = [word for word in every if not _scaling(word)]
    x_ticks = tuple(
        (float(pixel), value * x_scale + x_offset)
        for pixel, value in zip(x_pixels, x_values, strict=True)
    )
    y_ticks = tuple(
        (float(pixel), value * y_scale + y_offset)
        for pixel, value in zip(y_pixels, y_values, strict=True)
    )
    calibration = _calibrated(x_ticks, y_ticks, origin, x_axis, y_axis)
    if y_line is None:
        end = max(label.right for label in x_labels)
    else:
        row = round(ink.shape[0] - y_line - 0.5)
        end = _line_end(ink[row] > 0, origin[0])
    reach = end + _RIGHT_REACH * height if y_line is not None else math.inf
    beside = [_without_tick(number, end, image) for number in numbers]
    right = _right_column(beside, (end, reach), calibration, _contrast(image), height)
    top = max(label.top for label in y_labels)
    if x_line is not None:
        top = max(top, _line_end(ink[::-1, round(x_line - 0.5)] > 0, origin[1]))
    x_span = (origin[0], max(end, x_labels[-1].right))
    y_span = (origin[1], top)
    x_title, x_factor = _factor(
        _x_title(words, x_labels, x_span) or _unit_title(x_labels, "x")
    )
    y_title, y_factor = _factor(
        _y_title(words, y_labels, y_span, image, ink) or _unit_title(y_labels, "y")
    )
    x_ticks = tuple((pixel, value * x_factor) for pixel, value in x_ticks)
    y_ticks = tuple((pixel, value * y_factor) for pixel, value in y_ticks)
    axes = Axes(
        _calibrated(x_ticks, y_ticks, origin, x_axis, y_axis),
        x_ticks,
        y_ticks,
        x_title,
        y_title,
        x_offset * x_factor,
        y_offset * y_factor,
        y_colour=_marking(
            _ink_colour(image, ink, y_labels),
            _ink_colour(image, ink, _beside(words, y_labels, y_span)),
            None if x_line is None else _line_colour(image, ink, x_line, y_labels),
        ),
    )
    if right is None:
        return axes
    others = [word for word in every if word not in right[0]]
    return replace(axes, right=_right_axes(image, ink, right, others, axes))


def _relabelled(
    image: Image, ink: npt.NDArray[np.uint8], texts: list[_Text]
) -> list[_Text]:
    """Return texts with tick labels read again where OCR misread them.

    Slanted x-axis labels are read again as ``_with_slanted_labels`` reads
    them, y-axis labels written up or down as ``_with_vertical_labels``
    does, and numbers with decimal commas are written with points.
    """
    texts = _with_slanted_labels(image, ink, texts)
    texts = _with_vertical_labels(image, ink, texts)
    if _decimal_comma(texts):
        return [_with_decimal_points(text) for text in texts]
    return texts


@functools.cache
def _engine() -> Any:
    """Load the OCR engine, once, as it is slow to load.

    ONNX Runtime otherwise starts a thread for each processor of the
    machine, not each one the process may run on. Under a batch scheduler,
    which gives a job a few processors of a large node, that is many times
    too many: the threads fight over the processors the job has, and
    pinning each to a processor outside them fails with an error printed
    for every thread. So the engine gets one thread for each processor the
    process may use, which also stops ONNX Runtime pinning them.
    """
    try:
        # Imported here, as it is an optional dependency.
        from rapidocr import RapidOCR  # noqa: PLC0415
    except ModuleNotFoundError as error:
        msg = "reading the axes needs the ocr extra: pip install 'plottracer[ocr]'"
        raise ModuleNotFoundError(msg) from error
    return RapidOCR(
        params={
            "Global.log_level": "critical",
            "EngineConfig.onnxruntime.intra_op_num_threads": os.process_cpu_count()
            or 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )


def _padded(image: Image) -> Image:
    """Return an image to find text in, padded if it is thin, as positions stay.

    OCR enlarges an image until its shorter side is 736 pixels, so a thin
    one, such as 1 by 500 pixels, would take gigabytes. One thinner than
    ``_OCR_ASPECT`` is padded, below and on the right, in its median colour,
    so that its positions, from the top left, stay the same.
    """
    rows, columns = image.shape[:2]
    short = math.ceil(max(rows, columns) / _OCR_ASPECT)
    if min(rows, columns) >= short:
        return image
    fill = np.median(image.reshape(-1, image.shape[2]), axis=0)
    padded = np.empty((max(rows, short), max(columns, short), image.shape[2]), np.uint8)
    padded[...] = fill.astype(np.uint8)
    padded[:rows, :columns] = image
    return padded


def _read_text(image: Image, *, flip: bool = True) -> list[_Text]:
    """Find the lines of text in an image, as ``_boxed`` gives them.

    OCR turns a line that it takes for upside down before reading it, unless
    ``flip`` is false: then it reads each line as it lies, and one upside
    down less surely.
    """
    height = image.shape[0]
    # The engine keeps the options of its last call, so each call gives them.
    found = _engine()(
        cv2.cvtColor(_padded(image), cv2.COLOR_RGB2BGR),
        use_det=True,
        use_cls=flip,
        return_word_box=False,
    )
    if found.boxes is None:
        return []
    return [
        _boxed(text, box, float(score), height)
        for box, text, score in zip(found.boxes, found.txts, found.scores, strict=True)
    ]


def _parted_lines(
    image: Image, ink: npt.NDArray[np.uint8], texts: Sequence[_Text]
) -> list[_Text] | None:
    """Return the lines of text with level lines that run labels together parted.

    OCR can take a row of tick labels with words in them, such as Jan 2020
    and Mar 2020, for one line, and then misread it whole. Its labels lie
    further apart than its words: a line tilted less than ``_TILT`` degrees
    whose ink, in its box, has ``MIN_TICKS`` or more pieces at least
    ``_LABEL_GAP`` times the box's height apart is read again piece by
    piece. Pieces that OCR reads nothing in are left out.

    Returns:
        The lines, with any such line replaced by its pieces, or None if
        there is no such line.
    """
    height = image.shape[0]
    parted: list[_Text] = []
    found = False
    for text in texts:
        pieces = _ink_pieces(ink, text)
        if abs(text.slant) >= _TILT or len(pieces) < MIN_TICKS:
            parted.append(text)
            continue
        found = True
        top = max(height - math.ceil(text.top), 0)
        bottom = height - math.floor(text.bottom)
        left = max(math.floor(text.left), 0)
        for start, end in pieces:
            patch = cv2.copyMakeBorder(
                image[top:bottom, max(left + start - 2, 0) : left + end + 2],
                4,
                4,
                4,
                4,
                cv2.BORDER_REPLICATE,
            )
            read = _engine()(
                cv2.cvtColor(patch, cv2.COLOR_RGB2BGR),
                use_det=False,
                use_cls=False,
                return_word_box=False,
            )
            if read.txts and read.txts[0].strip():
                parted.append(
                    replace(
                        text,
                        text=_normal(read.txts[0]),
                        left=left + start,
                        right=left + end,
                        score=float(read.scores[0]),
                    )
                )
    return parted if found else None


def _strips(mask: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Return the half-open intervals of true values in a projection."""
    ends = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(ends[::2].tolist(), ends[1::2].tolist(), strict=True))


def _small_tick_boxes(ink: npt.NDArray[np.bool_]) -> list[tuple[int, int, int, int]]:
    """Locate short lines of tick text immediately below and left of the axes.

    The labels lie in the nearest strips of ink below and left of the axes
    whose pieces are thicker than ``_TICK_MARK`` pixels across the strip,
    as tick marks outside the axes are not. Strips left of the axes at most
    ``_DIGIT_GAP`` pixels apart are one, as the digits of a label are.
    """
    h, w = ink.shape
    xs = np.flatnonzero(ink.sum(axis=0) > h * _AXIS_SPAN)
    ys = np.flatnonzero(ink.sum(axis=1) > w * _AXIS_SPAN)
    if not xs.size or not ys.size:
        return []
    x_axis, y_axis = int(xs[0]), int(ys[-1])
    start = y_axis + 2
    under, beside = ink[start:, x_axis + 4 :], ink[: y_axis + 6, : max(0, x_axis - 1)]
    below = [
        (t, b)
        for t, b in _strips(under.any(axis=1))
        if max(c - a for a, c in _strips(under[t:b].any(axis=0))) > _TICK_MARK
    ]
    left: list[tuple[int, int]] = []
    for a, c in _strips(beside.any(axis=0)):
        if max(b - t for t, b in _strips(beside[:, a:c].any(axis=1))) <= _TICK_MARK:
            continue
        # The digits of a label, such as the 1 and 5 of 15, are one strip.
        if left and a - left[-1][1] <= _DIGIT_GAP:
            left[-1] = (left[-1][0], c)
        else:
            left.append((a, c))
    if not below or not left:
        return []
    top, bottom = (edge + start for edge in below[0])
    # Join neighbouring glyphs of the same number across a one-pixel space.
    across = ink[top:bottom].any(axis=0)
    joined = cv2.dilate(across[None, :].astype(np.uint8), np.ones((1, 3), np.uint8))[0]
    boxes = [
        (a + 1, top, c - 1, bottom)
        for a, c in _strips(joined > 0)
        if a >= x_axis - 6 and c > a + 2
    ]
    a, c = left[-1]
    strip = ink[: y_axis + 6, a:c]
    for t, b in _strips(strip.any(axis=1)):
        cols = np.flatnonzero(strip[t:b].any(axis=0))
        boxes.append((int(cols[0]) + a, t, int(cols[-1]) + a + 1, b))
    return boxes


def _read_small_ticks(
    image: Image, boxes: Sequence[tuple[int, int, int, int]]
) -> list[_Text]:
    """Enlarge each isolated label and recognise its glyphs directly."""
    h, w = image.shape[:2]
    texts = []
    for a, t, c, b in boxes:
        patch = image[max(0, t - 1) : min(h, b + 1), max(0, a - 1) : min(w, c + 1)]
        big = cv2.resize(patch, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)
        big = cv2.copyMakeBorder(big, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
        read = _engine()(
            cv2.cvtColor(big, cv2.COLOR_RGB2BGR),
            use_det=False,
            use_cls=False,
            return_word_box=False,
        )
        if read.txts:
            texts.append(
                _Text(_normal(read.txts[0]), a, h - b, c, h - t, float(read.scores[0]))
            )
    return texts


def _read_words(image: Image) -> list[_Text]:
    """Find the words of the lines of text in an image, each as its line lies.

    OCR splits a line into words at its spaces, and gives each word's box as
    it does a line's, as ``_boxed`` takes it. Each word has its line's score.
    OCR would turn a line that it takes for upside down before reading it,
    but then give its words where they would lie turned, the first last; so
    here it reads each line as it lies, and one upside down less surely.
    """
    height = image.shape[0]
    found = _engine()(
        cv2.cvtColor(_padded(image), cv2.COLOR_RGB2BGR),
        use_det=True,
        use_cls=False,
        return_word_box=True,
    )
    if found.boxes is None:
        return []
    return [
        _boxed(word, box, float(score), height)
        for words, score in zip(found.word_results, found.scores, strict=True)
        for word, _, box in words
    ]


def _boxed(text: str, corners: npt.ArrayLike, score: float, height: int) -> _Text:
    """Return a text read by OCR in its box, with symbols as ``_normal`` writes them.

    OCR gives the corners of a box clockwise from the top left, in pixels
    from the top-left corner of an image ``height`` pixels high.
    """
    box = np.asarray(corners, dtype=np.float64)
    return _Text(
        _normal(text),
        float(box[:, 0].min()),
        height - float(box[:, 1].max()),
        float(box[:, 0].max()),
        height - float(box[:, 1].min()),
        score,
        math.degrees(math.atan2(box[0, 1] - box[1, 1], box[1, 0] - box[0, 0])),
    )


def _normal(text: str) -> str:
    """Return text read by OCR with each symbol written one way.

    Symbols that OCR reads in more than one way are written one way, so that
    a title reads alike each time: the increment, micro, ohm and angstrom
    signs as Greek capital delta, small mu, capital omega and A with a ring,
    and full-width letters, digits and signs as plain ones. OCR can read the
    raised minus or plus sign of a superscript full size, as in 10 to the -3,
    so a sign or dash before a superscript digit is written raised too.
    """
    text = unicodedata.normalize("NFC", text.strip()).translate(_SYMBOLS)
    return _RAISED_SIGN.sub(lambda sign: "\u207a" if sign[0] == "+" else "\u207b", text)


def _with_slanted_labels(
    image: Image, ink: npt.NDArray[np.uint8], texts: list[_Text]
) -> list[_Text]:
    """Return texts with the x-axis tick labels read again turned, if slanted.

    OCR misreads tick labels written at a slant, as rotated labels are, such
    as 2 as a Chinese character and 6 as 9, or misses them, but reads them
    well turned level. The labels are the texts level with the lowest row of
    numbers, and along it, and they are slanted if their characters slant
    ``_TILT`` degrees or more, as ``_glyph_slant`` finds from the ink.
    Unless OCR read them well, as ``_well_read`` finds, the image below a
    label's height above the row, so that the tops of the labels are kept,
    is read again by ``_read_turned``, turned by minus their slant, which
    lays them level. Labels written upwards or downwards, slanted ``_STEEP``
    degrees or more, are read turned a quarter turn each way, as their
    characters do not show which way they run, and the turn that puts more
    of them in line wins, or that OCR reads more surely, as it reads them
    less surely upside down. The numbers read turned in the row are merged
    into the labels by ``_merged``, and if more of them are then in line,
    they replace the labels.
    """
    try:
        row = _lowest_row([text for text in texts if _number(_reading(text))])
    except ValueError:
        return texts  # no x-axis to read
    bottom, top = min(t.bottom for t in row), max(t.top for t in row)
    left, right = min(t.left for t in row), max(t.right for t in row)
    labels = [
        text for text in texts if bottom <= text.y <= top and left <= text.x <= right
    ]
    slant = _glyph_slant(ink, labels)
    if abs(slant) < _TILT:
        return texts
    others = [text for text in texts if text not in labels]
    height = float(np.median([text.top - text.bottom for text in row]))
    if _well_read(labels, _across, ink, height):
        return others + labels
    turns = (-_SIDEWAYS, _SIDEWAYS) if abs(slant) >= _STEEP else (-slant,)
    best = labels
    most = (len(_in_line_along(labels, _across, ink, height)), math.inf)
    for angle in turns:
        turned = [
            text
            for text in _read_turned(image, top + height, angle)
            if bottom <= text.y <= top and _number(_reading(text))
        ]
        read = _merged(labels, turned)
        count = len(_in_line_along(read, _across, ink, height))
        score = _score(turned) if turned else 0.0
        if count > most[0] or (count == most[0] and score > most[1]):
            best, most = read, (count, score)
    if best is labels:
        return others + labels
    return others + [label for label in best if _number(_reading(label))]


def _glyph_slant(ink: npt.NDArray[np.uint8], texts: Iterable[_Text]) -> float:
    """Return the slant of the characters of texts, from their ink, in degrees.

    A character drawn upright, such as a digit, is taller than wide, so the
    long axis of its ink, found from its second moments, runs upwards, and
    it turns with the character. The characters are the pieces of ink in
    each text's box at least ``_GLYPH`` as large as the largest, which
    leaves out points and minus signs. The slant is the median angle,
    anticlockwise, from upwards to each character's long axis, from -90 to
    90 degrees, so text written upwards and text written downwards both
    slant about 90 degrees, one way or the other; or 0 if there is no ink.
    The angles are taken about their mean direction, so that slants of
    nearly 90 degrees one way and the other count as alike, as they are.
    """
    height = ink.shape[0]
    slants: list[npt.NDArray[np.float64]] = []
    for text in texts:
        box = ink[
            max(height - math.ceil(text.top), 0) : height - math.floor(text.bottom),
            max(math.floor(text.left), 0) : math.ceil(text.right),
        ]
        count, pieces, stats, _ = cv2.connectedComponentsWithStats(box)
        areas = stats[1:, cv2.CC_STAT_AREA]  # the first piece is the background
        if not len(areas):
            continue
        rows, columns = np.indices(box.shape, dtype=np.float64)
        each = np.asarray(pieces, dtype=np.intp).ravel()
        sums = [
            np.bincount(each, weights.ravel(), count)[1:]
            for weights in (
                np.ones_like(rows),
                columns,
                rows,
                columns**2,
                rows**2,
                columns * rows,
            )
        ]
        area, x, y, xx, yy, xy = sums
        across, down, both = xx - x * x / area, yy - y * y / area, xy - x * y / area
        # The long axis, anticlockwise from across, as rows count downwards.
        axis = np.degrees(np.arctan2(-2 * both, across - down)) / 2
        characters = areas >= _GLYPH * areas.max()
        slants.append(axis[characters] % 180 - 90)
    if not slants:
        return 0.0
    each = np.concatenate(slants)
    # Slants of 89 and -89 degrees differ by 2, so each is taken as a turn
    # from their mean direction, found by doubling them, the shorter way.
    doubled = np.radians(2 * each)
    mean = math.degrees(math.atan2(np.sin(doubled).sum(), np.cos(doubled).sum())) / 2
    turns = (each - mean + 90) % 180 - 90
    return float((mean + np.median(turns) + 90) % 180 - 90)


def _in_line_along(
    labels: Sequence[_Text],
    position: Callable[[_Text], float],
    ink: npt.NDArray[np.uint8],
    height: float,
) -> list[_Text]:
    """Return the tick labels in line, as ``_in_line`` finds them, if any.

    Labels that are no numbers are left out, and if fewer than ``MIN_TICKS``
    are in line, none are.
    """
    numbers = [label for label in labels if _number(_reading(label))]
    if len(numbers) < MIN_TICKS:
        return []
    try:
        return _in_line(numbers, position, "", ink, height)[0]
    except ValueError:
        return []


def _well_read(
    labels: Sequence[_Text],
    position: Callable[[_Text], float],
    ink: npt.NDArray[np.uint8],
    height: float,
) -> bool:
    """Return whether OCR read an axis's tick labels well.

    That is, whether each is a number in line with the others, as
    ``_in_line_along`` finds them, none is missing between them, as one is
    where two lie ``_GAP`` times their shortest spacing apart or more, and
    OCR lost no characters of any, as ``_lost_characters`` finds.
    """
    in_line = _in_line_along(labels, position, ink, height)
    if len(in_line) < len(labels) or any(
        _lost_characters(label, ink) for label in labels
    ):
        return False
    spacings = np.diff([position(label) for label in in_line])
    return bool(spacings.max() < _GAP * spacings.min())


def _lost_characters(label: _Text, ink: npt.NDArray[np.uint8]) -> bool:
    """Return whether OCR lost characters of a label, such as its decimal point.

    The characters drawn are the pieces of ink wholly inside the label's box,
    as ink that runs out of it, such as a tick mark joining an axis line, or
    a curve, is none, and pieces that overlap along the line of text, across
    the box or, if it is taller than wide, as a label written up or down is,
    up it, are one character, as the dot of an i is, or a digit that small
    print breaks; but ``_PIECES`` counts some characters as drawn in several
    pieces, or none. OCR lost some if more are drawn than it read,
    as when it reads 0.5 as 5 or 05. It may read fewer drawn, as at low
    resolution a point can touch the digit beside it. OCR may also miss the
    raised minus sign of an exponent, but a label of digits whose last is
    raised, as ``_exponent`` finds, is a power, whose signs are read from
    the ink, so it lost none. Nor did a label slanted ``_TILT`` degrees or
    more, read turned level, as its box, upright, can hold ink of others, or
    a category's or a date's, whose number is not what is drawn.
    """
    if (
        label.category
        or label.date
        or abs(label.slant) >= _TILT
        or (_DIGITS.fullmatch(_reading(label)) and _exponent(ink, label))
    ):
        return False
    height = ink.shape[0]
    box = ink[
        max(height - math.ceil(label.top), 0) : height - math.floor(label.bottom),
        max(math.floor(label.left), 0) : math.ceil(label.right),
    ]
    stats = cv2.connectedComponentsWithStats(box)[2][1:]  # the first is background
    left, top, width, tall = stats[:, :4].T
    inside = (
        (left > 0)
        & (top > 0)
        & (left + width < box.shape[1])
        & (top + tall < box.shape[0])
    )
    along = 1 if box.shape[0] > box.shape[1] else 0  # up the box, or across
    starts, sizes = stats[inside, along], stats[inside, along + 2]
    order = np.argsort(starts)
    ends = np.maximum.accumulate((starts + sizes)[order])
    drawn = (
        1 + int(np.count_nonzero(starts[order][1:] >= ends[:-1])) if order.size else 0
    )
    read = sum(_PIECES.get(character, 1) for character in label.plain)
    return drawn > read


def _whole(
    labels: Sequence[_Text], ink: npt.NDArray[np.uint8], name: str
) -> list[_Text]:
    """Return tick labels without those that OCR lost characters of.

    ``_lost_characters`` finds them. Such a label is misread, so it is left
    out, as one out of line is.

    Raises:
        ValueError: If fewer than ``MIN_TICKS`` labels are left, as when OCR
            lost the decimal point of every label, reading 0.5, 1.0 and 1.5
            as 5, 10 and 15, whose values would be ten times too large.
    """
    whole = [label for label in labels if not _lost_characters(label, ink)]
    if len(whole) < MIN_TICKS:
        lost = len(labels) - len(whole)
        msg = (
            f"OCR lost characters, such as decimal points, of {lost} of the "
            f"{len(labels)} {name}-axis tick labels, so their values cannot be "
            "trusted"
        )
        raise ValueError(msg)
    return whole


def _merged(labels: Sequence[_Text], turned: Sequence[_Text]) -> list[_Text]:
    """Return labels with the texts of the numbers read turned in their boxes.

    A label whose box holds the middle of one number read turned, and of no
    other, takes its text, its score and its slant, but keeps its box, which
    fits the label better than one turned back. A number whose middle lies
    in no label's box, as OCR missed the label at first, or in the boxes of
    two, as OCR split the label in two, or in a box with another, joins the
    labels in the box it was read in, turned back, without the labels whose
    boxes hold its middle. Other labels are kept as they are.
    """
    holders = {
        number: [
            label
            for label in labels
            if label.left <= number.x <= label.right
            and label.bottom <= number.y <= label.top
        ]
        for number in turned
    }
    held = Counter(label for found in holders.values() for label in found)
    merged = [
        replace(found[0], text=number.text, score=number.score, slant=number.slant)
        if len(found) == 1 and held[found[0]] == 1
        else number
        for number, found in holders.items()
    ]
    return [label for label in labels if label not in held] + merged


def _with_vertical_labels(
    image: Image, ink: npt.NDArray[np.uint8], texts: list[_Text]
) -> list[_Text]:
    """Return texts with y-axis tick labels written up or down read again turned.

    OCR reads tick labels written upwards or downwards, as labels rotated a
    quarter turn are, as it does a column of text: it runs labels one above
    another together, as in 1.25 1.50 1.75, or -0.25-0.50 without a space,
    and misreads some, as 2.5 as 25, or a 6 written downwards as 9.
    The labels are the texts reaching above the lowest row of numbers, as
    ``_above`` finds them, whose words are all numbers, or numbers run
    together. They are written up or down if most of those above the row,
    counting the numbers that each holds, are ``_TALL`` times taller than
    wide; only those of more than one character count, as a digit written
    across is that tall too. They are written up or down too if the
    characters of the leftmost column of numbers above the row slant
    ``_STEEP`` degrees or more, as ``_glyph_slant`` finds them, as those of
    single digits do, which OCR reads in boxes wider than tall; but those
    are read again only if OCR did not read them well, as ``_well_read``
    finds.
    The strip of the image left of these labels' right edge is then read
    again, as by ``_read_sideways``, turned each way. Turned the way they are
    written, the labels run across and OCR reads them surely, but turned the
    other way they are upside down, and OCR reads them less surely. So the
    numbers read the way OCR is surer of, by their lines' scores on average,
    each word a label, or each number of a word of numbers run together, as
    ``_split`` parts them, replace the texts in the column of these labels
    reaching above the row. Only numbers in that column count, as the title
    beside the labels may hold one; but all of them, as OCR may have missed
    a label at either end, or read one as no number.
    """
    try:
        row = _lowest_row([text for text in texts if _number(_reading(text))])
    except ValueError:
        return texts  # no x-axis to read
    above = _above(texts, row)
    labels = [
        text
        for text in above
        if text not in row and len(_reading(text)) > 1 and _numbers(text)
    ]
    tall = [
        label
        for label in labels
        if label.top - label.bottom >= _TALL * (label.right - label.left)
    ]
    if 2 * _count(tall) <= _count(labels):
        try:
            tall = _leftmost_column(
                [text for text in above if text not in row and _number(_reading(text))]
            )
        except ValueError:
            return texts  # no y-axis to read
        height = float(np.median([text.top - text.bottom for text in tall]))
        if abs(_glyph_slant(ink, tall)) < _STEEP or _well_read(
            tall, _upwards, ink, height
        ):
            return texts
    left, right = min(t.left for t in tall), max(t.right for t in tall)
    best: list[_Text] = []
    for upwards in (True, False):
        read = _read_sideways(image, math.ceil(right), upwards=upwards)
        words = [
            number
            for word in _above(read, row)
            if left <= word.x <= right
            for number in _split(word, ink)
            if _numbers(number)
        ]
        if words and (not best or _score(words) > _score(best)):
            best = words
    if not best:
        return texts
    column = [text for text in above if left <= text.x <= right]
    return [text for text in texts if text not in column] + best


def _across(text: _Text) -> float:
    """Return the middle of a text's box from left to right."""
    return text.x


def _upwards(text: _Text) -> float:
    """Return the middle of a text's box from bottom to top."""
    return text.y


def _count(texts: Iterable[_Text]) -> int:
    """Return how many words texts hold, as ``_parted`` parts them."""
    return sum(len(_parted(text)) for text in texts)


def _parted(text: _Text) -> list[str]:
    """Return the words of a text, plain, parting numbers run together.

    Numbers run together, as in -0.25-0.50, each start with a sign after a
    digit.
    """
    return [
        number
        for word in text.text.split()
        for number in _RUN.split(replace(text, text=word).plain)
    ]


def _numbers(text: _Text) -> bool:
    """Return whether each word of a text reads as a number, with points or commas.

    A word of numbers run together, as ``_parted`` parts them, reads as
    numbers too.
    """
    return all(
        _number(_reading(_with_decimal_points(replace(text, text=number))))
        for number in _parted(text)
    )


def _split(word: _Text, ink: npt.NDArray[np.uint8]) -> list[_Text]:
    """Return a word written up or down that holds numbers run together, parted.

    OCR runs labels written up or down that lie close together into one word
    without a space, as in -0.25-0.50, as ``_read_sideways`` reads it, and
    ``_parted`` parts the numbers. Written up or down, the characters lie one
    above another, apart, so the rows of the word's box that hold ink make a
    run for each character, the first lowest if the word is written upwards
    and highest if downwards, and each number lies along the runs of its
    characters, keeping the word's width, score and slant. A word whose ink
    makes another number of runs is left out, as its numbers cannot be
    placed; a word of one number is returned as it is.
    """
    numbers = _parted(word)
    if len(numbers) == 1:
        return [word]
    height = ink.shape[0]
    bottom = math.floor(word.bottom)
    box = ink[
        max(height - math.ceil(word.top), 0) : height - bottom,
        max(math.floor(word.left), 0) : math.ceil(word.right),
    ]
    marked = box.any(axis=1)[::-1].astype(np.int8)  # from the bottom up
    edges = np.flatnonzero(np.diff(np.concatenate(([0], marked, [0]))))
    starts, ends = edges[::2], edges[1::2]
    if len(starts) != sum(map(len, numbers)):
        return []
    if word.slant < 0:  # written downwards, so read from the top
        starts, ends = starts[::-1], ends[::-1]
    lasts = np.cumsum([len(number) for number in numbers])
    return [
        _Text(
            number,
            word.left,
            bottom + float(starts[last - len(number) : last].min()),
            word.right,
            bottom + float(ends[last - len(number) : last].max()),
            word.score,
            word.slant,
        )
        for number, last in zip(numbers, lasts, strict=True)
    ]


def _read_turned(image: Image, top: float, angle: float) -> list[_Text]:
    """Find the lines of text below ``top``, read turned ``angle`` degrees.

    The strip of the image below ``top`` is turned anticlockwise about its
    middle on a square of its background, wide enough to hold it at any
    angle, and read as it lies, as ``_read_text`` reads it without flipping
    lines, so that text turned upside down is read less surely. Each text
    read is placed where it lies in the image, in the box around the corners
    of its box turned back, slanted at minus ``angle``.
    """
    height = image.shape[0]
    first = max(height - math.ceil(top), 0)
    strip = image[first:]
    rows, columns = strip.shape[:2]
    side = math.ceil(math.hypot(rows, columns))
    background = np.median(strip.reshape(-1, 3), axis=0)
    square = np.full((side, side, 3), background, dtype=np.uint8)
    down, across = (side - rows) // 2, (side - columns) // 2
    square[down : down + rows, across : across + columns] = strip
    turn = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1)
    level = np.asarray(
        cv2.warpAffine(square, turn, (side, side), borderValue=background.tolist()),
        dtype=np.uint8,
    )
    back = cv2.invertAffineTransform(turn)
    texts = []
    for text in _read_text(level, flip=False):
        # The box's corners, from the square's top-left corner, turned back.
        corners = np.array(
            [
                (x, side - y)
                for x in (text.left, text.right)
                for y in (text.bottom, text.top)
            ]
        )
        x, y = (corners @ back[:, :2].T + back[:, 2]).T
        x, y = x - across, y - down + first
        texts.append(
            _Text(
                text.text,
                float(x.min()),
                height - float(y.max()),
                float(x.max()),
                height - float(y.min()),
                text.score,
                -angle,
            )
        )
    return texts


def _read_upwards(
    image: Image, ink: npt.NDArray[np.uint8], right: int, *, left: int = 0
) -> list[_Text]:
    """Find the lines of text written upwards between two columns, turned upright.

    The strip from ``left`` to ``right`` is turned a quarter turn clockwise,
    so that text written upwards runs across, and a strip without ink is not
    read.

    Returns:
        The lines of text, transposed as by ``_transposed``.
    """
    if not ink[:, left:right].any():
        return []
    square = _turned_square(image[:, left:right], cv2.ROTATE_90_CLOCKWISE)
    side = square.shape[0]
    # The square's x is the image's y, and its y, from the top, the image's x
    # from the strip's left.
    return [
        _Text(
            text.text,
            text.left,
            left + side - text.top,
            text.right,
            left + side - text.bottom,
            text.score,
        )
        for text in _read_text(square)
    ]


def _read_sideways(image: Image, right: int, *, upwards: bool) -> list[_Text]:
    """Find the words written upwards or downwards left of ``right``, where they lie.

    The strip left of ``right`` is turned a quarter turn, clockwise if the
    words are written upwards, anticlockwise if downwards, so that they run
    across, and read as by ``_read_words``. Each word keeps its place in the
    image, in the box around it turned back, slanted ``_SIDEWAYS`` degrees if
    written upwards and minus that if downwards.
    """
    rows = image.shape[0]
    turn = cv2.ROTATE_90_CLOCKWISE if upwards else cv2.ROTATE_90_COUNTERCLOCKWISE
    square = _turned_square(image[:, :right], turn)
    side = square.shape[0]
    texts = []
    for word in _read_words(square):
        # The square's x is the image's y, and its y, from the top, the image's
        # x; each counted from the other end, top and right, if turned the
        # other way.
        if upwards:
            box = (side - word.top, word.left, side - word.bottom, word.right)
        else:
            across = side - right
            box = (
                word.bottom - across,
                rows - word.right,
                word.top - across,
                rows - word.left,
            )
        slant = _SIDEWAYS if upwards else -_SIDEWAYS
        texts.append(_Text(word.text, *box, word.score, slant))
    return texts


def _turned_square(strip: Image, turn: int) -> Image:
    """Return a strip of an image turned, at the top left of a square of its background.

    ``turn`` is an OpenCV rotation code, such as ``cv2.ROTATE_90_CLOCKWISE``.
    OCR enlarges an image until its shorter side is 736 pixels, so a long,
    thin strip is read faster on a square.
    """
    turned = cv2.rotate(strip, turn)
    rows, columns = turned.shape[:2]
    side = max(rows, columns)
    square = np.full(
        (side, side, 3), np.median(strip.reshape(-1, 3), axis=0), dtype=np.uint8
    )
    square[:rows, :columns] = turned
    return square


def _transposed(text: _Text) -> _Text:
    """Return a text with x and y swapped, as though the image were transposed.

    Transposed, text written upwards runs across from left to right, and the
    text nearest the y-axis tick labels on their left lies nearest them below.
    """
    return _Text(
        text.text,
        text.bottom,
        text.left,
        text.top,
        text.right,
        text.score,
        size=text.size,
    )


def _number(reading: str) -> bool:
    """Return whether a label's reading is a number or a power.

    A number may carry an SI prefix, a unit or both, as in 1 kHz.
    """
    return bool(
        _NUMBER.fullmatch(reading)
        or _POWER.fullmatch(_unsigned(reading))
        or _SI.fullmatch(reading)
    )


def _plain_number(text: _Text) -> bool:
    """Return whether a text reads as a number or a power, without SI prefix or unit."""
    reading = _reading(text)
    return bool(_NUMBER.fullmatch(reading) or _POWER.fullmatch(_unsigned(reading)))


def _unit_title(labels: Sequence[_Text], name: str) -> str | None:
    """Return the title of an axis without one, as its name and its labels' unit.

    That is, as ``y (Hz)`` for labels such as 1 kHz, as the CSV column names
    the unit that its values are in; or None if the labels have no unit.
    """
    unit = Counter(_unit(_reading(label)) for label in labels).most_common(1)[0][0]
    return f"{name} ({unit})" if unit else None


def _unit(reading: str) -> str:
    """Return the unit a label's reading gives, or an empty string if none."""
    match = None if _NUMBER.fullmatch(reading) else _SI.fullmatch(reading)
    return match[3] or "" if match else ""


def _unsigned(reading: str) -> str:
    """Return a reading without the minus sign before a power or digits.

    The power may be written, as -10^2, or be digits whose last is raised in
    the ink, as OCR reads -10² as -102.
    """
    unsigned = reading.removeprefix("-")
    power = _POWER.fullmatch(unsigned) or _DIGITS.fullmatch(unsigned)
    return unsigned if unsigned != reading and power else reading


def _decimal_comma(texts: Iterable[_Text]) -> bool:
    """Return whether the numbers among texts are written with decimal commas.

    That is, whether more texts read as numbers only with their commas and
    points swapped, as 0,5 does, than only as written, as 0.5 does.
    """
    votes = 0
    for text in texts:
        reading = _reading(text)
        votes += bool(_NUMBER.fullmatch(reading.translate(_SWAP)))
        votes -= bool(_NUMBER.fullmatch(reading))
    return votes > 0


def _with_decimal_points(text: _Text) -> _Text:
    """Return a text with its commas and points swapped if it then reads as a number.

    Other text, such as a title with a comma, is returned as it is.
    """
    swapped = replace(text, text=text.text.translate(_SWAP))
    return swapped if _number(_reading(swapped)) else text


def _lowest_row(numbers: Sequence[_Text]) -> list[_Text]:
    """Return the lowest row of at least ``MIN_TICKS`` numbers.

    Numbers written up or down, as ``_read_sideways`` reads them, are left
    out: they are y-axis tick labels, though the lowest may lie level with
    the row, and be in line with it, as 0 at the corner where both axes
    start at 0 is. But if no row is found without them, they are kept, as
    the x-axis tick labels may be written up or down too. A lowest row with
    an SI prefix or a unit in its numbers, such as a legend's 100 K, 200 K
    and 300 K below the plot, gives way to the next row of plain numbers up
    if all the other numbers lie above that, as the y-axis tick labels lie
    above the x-axis's, but not above a legend's inside the plot.
    """
    across = [text for text in numbers if abs(text.slant) != _SIDEWAYS]
    for texts in (across, numbers):
        rows = [row for row in _groups(texts, lambda t: t.y) if len(row) >= MIN_TICKS]
        if rows:
            return _above_units(rows, texts)
    raise _NoTicksError("x")


def _above_units(rows: Sequence[list[_Text]], texts: Sequence[_Text]) -> list[_Text]:
    """Return the x-axis tick labels of rows of numbers, the lowest first.

    They are the lowest row, unless it has numbers with units and the next
    row of plain numbers up has all the other numbers above its bottom, as
    ``_lowest_row`` says.
    """
    lowest, *higher = rows
    if all(map(_plain_number, lowest)):
        return lowest
    row = next((row for row in higher if all(map(_plain_number, row))), None)
    if row is None:
        return lowest
    floor = min(text.bottom for text in row)
    others = [text for text in texts if text not in {*lowest, *row}]
    return row if all(text.y > floor for text in others) else lowest


def _above(texts: Iterable[_Text], row: Sequence[_Text]) -> list[_Text]:
    """Return the texts reaching above a row of x-axis tick labels.

    They are those whose tops lie above the tops of most of the row's labels.
    So the lowest y-axis tick label is among them, though its box, written at
    a slant or upwards beside its tick, may reach down level with the row,
    even into it, where its value is not in line with the x-axis labels'.
    """
    floor = np.median([text.top for text in row])
    return [text for text in texts if text.top > floor]


def _leftmost_column(numbers: Sequence[_Text]) -> list[_Text]:
    """Return the leftmost column of at least ``MIN_TICKS`` right-aligned numbers."""
    columns = [
        column
        for column in _groups(numbers, lambda text: text.right)
        if len(column) >= MIN_TICKS
    ]
    if not columns:
        raise _NoTicksError("y")
    return columns[0]


def _y_column(
    numbers: Sequence[_Text], above: Sequence[_Text], x_row: Sequence[_Text]
) -> list[_Text]:
    """Return the column of y-axis tick labels, from the numbers above the x-axis's.

    The column is the leftmost of ``above``, as ``_leftmost_column`` finds
    it, which may lie right of the plot, as ``_right_of`` finds. X-axis tick
    labels are read only below the plot, so a column of numbers below them
    and none above, an x-axis on top, is refused rather than read as the
    axes.

    Raises:
        _NoTicksError: If there is no column of numbers.
        ValueError: If the x-axis tick labels lie above the plot.
    """
    try:
        column = _leftmost_column(above)
    except _NoTicksError:
        floor = min(text.bottom for text in x_row)
        below = [text for text in numbers if text.top < floor]
        if any(len(c) >= MIN_TICKS for c in _groups(below, lambda t: t.right)):
            msg = (
                "the x-axis tick labels lie above the plot, but are read only "
                "below it; give -p"
            )
            raise ValueError(msg) from None
        raise
    return column


def _right_of(column: Sequence[_Text], x_row: Sequence[_Text]) -> bool:
    """Return whether y-axis tick labels lie right of the plot, not left of it.

    They do if they lie right of the middle of the x-axis tick labels.
    """
    return bool(min(t.left for t in column) > np.median([t.x for t in x_row]))


def _groups(texts: Sequence[_Text], key: Callable[[_Text], float]) -> list[list[_Text]]:
    """Split texts into groups whose keys are within half a line height, by key."""
    if not texts:
        return []
    tolerance = np.median([text.top - text.bottom for text in texts]) / 2
    groups: list[list[_Text]] = []
    previous = -math.inf
    for text in sorted(texts, key=key):
        if key(text) - previous > tolerance:
            groups.append([])
        groups[-1].append(text)
        previous = key(text)
    return groups


class _InLine(NamedTuple):
    """Tick labels in line, as ``_in_line`` finds them.

    ``labels`` are the labels, by position, ``values`` their values,
    ``log`` whether the scale is logarithmic, and ``symlog`` its linear
    threshold if it is symmetric logarithmic, in the units of the values,
    or None.
    """

    labels: list[_Text]
    values: list[float]
    log: bool
    symlog: float | None = None


def _in_line(
    labels: Sequence[_Text],
    position: Callable[[_Text], float],
    name: str,
    ink: npt.NDArray[np.uint8] | None,
    height: float,
) -> _InLine:
    """Return the most tick labels whose values are in line with their positions.

    The values are taken on a linear scale and on a logarithmic one, and the
    scale on which more labels are in line wins, the linear one in a tie. On
    the linear scale, labels in line count only if they take the even steps
    that most do, unless all those in line on the logarithmic scale are in
    line on the linear one too, as labels at uneven steps over a narrow
    range, such as the years 2001, 2004, 2008 and 2015, are. The ink shows
    which labels have superscripts, or None if their texts show them, as
    those of a PDF do, and ``height`` is the usual height of a label.
    Labels that are all dates count at any steps, as months differ in
    length. On the x- or y-axis, named so, labels that are powers of ten
    around 0, as ``_symlog_threshold`` finds them, may be in line on a
    symmetric logarithmic scale, which wins if more of them are.

    Returns:
        The labels in line, by position, their values, whether the scale is
        logarithmic, and its linear threshold if it is symmetric logarithmic.
    """
    units = Counter(_unit(_reading(label, height)) for label in labels)
    unit = units.most_common(1)[0][0] if units else ""
    labels = sorted(
        (label for label in labels if _unit(_reading(label, height)) == unit),
        key=position,
    )
    pixels = np.array([position(label) for label in labels])
    values = _values(labels, ink, height)
    tolerance = _TICK_TOLERANCE * np.median(np.diff(pixels))
    in_line = _most_in_line(pixels, values, tolerance)
    linear = in_line
    if (
        not all(label.date for label in labels)
        and np.count_nonzero(linear) >= MIN_TICKS
    ):
        linear = _evenly_stepped(pixels, values, linear)
    exponents = np.log10(values, out=np.full_like(values, np.nan), where=values > 0)
    logarithmic = _most_in_line(pixels, exponents, tolerance)
    log = bool(np.count_nonzero(logarithmic) > np.count_nonzero(linear))
    if log and not np.any(logarithmic & ~in_line):
        # In line on both scales, as values over a narrow range are, but at
        # uneven steps, as the years of data can be: linear, at those steps.
        log, linear = False, in_line
    best = logarithmic if log else linear
    threshold = (
        _symlog_threshold(pixels, values, tolerance) if name in {"x", "y"} else None
    )
    if threshold is not None:
        symlog = _most_in_line(pixels, to_symlog(values, threshold), tolerance)
        if np.count_nonzero(symlog) > np.count_nonzero(best):
            return _InLine(
                list(itertools.compress(labels, symlog)),
                values[symlog].tolist(),
                False,
                threshold,
            )
    if np.count_nonzero(best) < MIN_TICKS:
        msg = (
            f"only {np.count_nonzero(best)} of the {len(labels)} {name}-axis tick "
            "labels are in line, on a linear scale at even steps or on a "
            "logarithmic scale"
        )
        raise ValueError(msg)
    if name:
        _check_dropped(pixels, values, best, name, log=log)
    return _InLine(list(itertools.compress(labels, best)), values[best].tolist(), log)


def _symlog_threshold(
    pixels: npt.NDArray[np.float64], values: npt.NDArray[np.float64], tolerance: float
) -> float | None:
    """Return the linear threshold of a symmetric logarithmic axis, if it is one.

    Its labels are powers of ten, of two exponents or more, around 0, with 0
    or negative ones among them, as ``_powers_around_zero`` finds, and lie
    on both sides of 0, as matplotlib labels a symlog axis for data of both
    signs: a 0 below 1, 10 and 100 may be a stray label beside a
    logarithmic axis, out of line by a tenth of a decade. The
    threshold is the one, 1, 2 or 5 times a power of ten from a tenth of the
    smallest label to the largest, as matplotlib's ``linthresh`` usually is,
    that puts the most labels in line with their positions, within
    ``tolerance`` pixels, the one fitting them most closely in a tie.

    Returns:
        The threshold, or None if the labels are no symlog axis's.
    """
    if not (_powers_around_zero(values) and (values < 0).any() and (values > 0).any()):
        return None
    sizes = np.abs(values[np.isfinite(values) & (values != 0)])
    lowest, highest = np.log10(sizes.min()) - 1, np.log10(sizes.max())
    candidates = [
        factor * 10.0**power
        for power in range(round(lowest), round(highest) + 1)
        for factor in (1, 2, 5)
    ]
    best: tuple[int, float, float] = (0, 0.0, 0.0)
    for threshold in candidates:
        scaled = to_symlog(values, threshold)
        kept = _most_in_line(pixels, scaled, tolerance)
        fit = np.polynomial.polynomial.Polynomial.fit(scaled[kept], pixels[kept], 1)
        misfit = float(np.abs(fit(scaled[kept]) - pixels[kept]).max())
        best = max(best, (int(np.count_nonzero(kept)), -misfit, threshold))
    return best[2]


def _powers_around_zero(values: npt.NDArray[np.float64]) -> bool:
    """Return whether tick values are those of a symmetric logarithmic axis.

    They are if those read are all powers of ten, of ``_MISREAD_LABELS``
    exponents or more, with 0 or negative ones among them.
    """
    finite = values[np.isfinite(values)]
    nonzero = finite[finite != 0]
    exponents = np.log10(np.abs(nonzero))
    return bool(
        np.allclose(exponents, np.round(exponents))
        and len(set(np.round(exponents))) >= _MISREAD_LABELS
        and ((nonzero < 0).any() or (finite == 0).any())
    )


def _calibrated(
    x_ticks: Sequence[Tick],
    y_ticks: Sequence[Tick],
    origin: Point,
    x_read: _InLine,
    y_read: _InLine,
) -> Calibration:
    """Fit a calibration to each axis's ticks, on the scale its labels are read on.

    ``x_read`` and ``y_read`` are the axes' tick labels, as ``_in_line``
    reads them, which say whether each axis is logarithmic or symmetric
    logarithmic, and ``origin`` is the pixel position where the axes cross.
    """
    symlog = (_threshold(x_read, x_ticks), _threshold(y_read, y_ticks))
    x_scaled, y_scaled = (
        ticks
        if threshold is None
        else tuple(
            (pixel, float(to_symlog(value, threshold))) for pixel, value in ticks
        )
        for ticks, threshold in zip((x_ticks, y_ticks), symlog, strict=True)
    )
    fit = Calibration.from_ticks(
        x_scaled, y_scaled, origin, x_log=x_read.log, y_log=y_read.log
    )
    return replace(fit, symlog=symlog)


def _threshold(read: _InLine, ticks: Sequence[Tick]) -> float | None:
    """Return the linear threshold of a symlog axis in the units of its ticks.

    ``read`` holds the axis's tick labels, as ``_in_line`` reads them, and
    ``ticks`` their ticks, whose values are the labels' times a scale
    factor, such as one printed beside the axis or in its title. The
    threshold is None if the axis is not symmetric logarithmic.
    """
    if read.symlog is None:
        return None
    value, tick = next(
        (value, tick)
        for value, (_, tick) in zip(read.values, ticks, strict=True)
        if value
    )
    return read.symlog * tick / value


class MisreadError(ValueError):
    """Tick labels that are left out show that the others may be misread."""


def _check_dropped(
    pixels: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    kept: npt.NDArray[np.bool_],
    name: str,
    *,
    log: bool,
) -> None:
    """Refuse an axis whose left-out labels show that it is misread.

    Labels are left out of an axis when they are not in line with the most
    that are, and most such are stray numbers. But labels that are all
    powers of ten around 0, as ``_powers_around_zero`` finds them, with two
    or more left out, are those of a symmetric logarithmic (symlog) axis
    that ``_symlog_threshold`` could not put in line, such as one drawn with
    another linscale. And on a linear axis, ``_MISREAD_LABELS`` or
    more left out that would be in line with the others if their signs were
    turned show that minus signs were lost, as in a PDF whose font draws
    them as shapes, or that tick marks were read as minus signs. Either way
    the axis would be read wrongly.

    Raises:
        MisreadError: Naming the labels, and what they show.
    """
    dropped = ~kept & np.isfinite(values)
    if np.count_nonzero(dropped) >= _MISREAD_LABELS and _powers_around_zero(values):
        msg = (
            f"the {name}-axis tick labels {_shown(values[dropped])} are powers of "
            "ten around 0, as on a symmetric logarithmic (symlog) axis, but are "
            "not in line on one with a linear threshold of 1, 2 or 5 times a "
            "power of ten, and a linscale of 1; give its reference points with "
            "-p, and --symlog with its linear threshold"
        )
        raise MisreadError(msg)
    if log:
        return
    tolerance = _TICK_TOLERANCE * np.median(np.diff(pixels))
    intercept, slope = np.polynomial.polynomial.polyfit(values[kept], pixels[kept], 1)
    turned = np.abs(slope * -values + intercept - pixels) <= tolerance
    odd = dropped & turned & (values != 0)
    if np.count_nonzero(odd) < _MISREAD_LABELS:
        return
    option = "-p2" if name.startswith("right") else "-p"
    msg = (
        f"the {name}-axis tick labels {_shown(values[odd])} would be in line "
        "with the others if their signs were turned: their minus signs may be "
        "lost, or tick marks read as minus signs; give the axis's reference "
        f"points with {option}"
    )
    raise MisreadError(msg)


def _shown(values: npt.NDArray[np.float64]) -> str:
    """Return tick values as a message lists them."""
    return ", ".join(f"{value:g}" for value in values)


def _values(
    labels: Sequence[_Text], ink: npt.NDArray[np.uint8] | None, height: float
) -> npt.NDArray[np.float64]:
    """Return the values of tick labels, which are numbers or powers.

    OCR often misses superscripts, reading 2^5 as 25. A label that reads as
    digits shows that it is a power if its last digit is drawn raised in the
    ink, and its digits drawn full size are then its base; but not if it is
    slanted ``_SLANT`` degrees or more, as rotated labels are, whose last
    digit lies higher than the others if they rise to the right, nor if the
    ink is None, as the texts of a PDF hold their superscripts. The base of
    the axis is the one most labels shown as powers have, by their text or
    raised digits, or 10 if none are. A label that reads as that base followed
    by digits is a power of it if its last digit is raised, or if most of the
    other labels that read as powers of the base or as it followed by digits
    show that they are powers. One misread label, such as 100 read with a
    degree sign for its last 0, so does not make an axis of 100, 101 and 102
    logarithmic.
    """
    readings = [_reading(label, height) for label in labels]
    # A power may have a minus sign before it, as on a symlog axis. Digits
    # keep their sign, as their value is the same.
    signs = np.array([-1.0 if _unsigned(r) != r else 1.0 for r in readings])
    readings = [_unsigned(reading) for reading in readings]
    written = [_POWER.fullmatch(reading) for reading in readings]
    raised = [
        _exponent(ink, label)
        if ink is not None and _DIGITS.fullmatch(reading) and abs(label.slant) < _SLANT
        else None
        for label, reading in zip(labels, readings, strict=True)
    ]
    bases = Counter(
        [match[2] or "10" for match in written if match]
        + [
            base
            for reading, exponent in zip(readings, raised, strict=True)
            if exponent and (base := _base(reading, exponent[0]))
        ]
    )
    base = bases.most_common(1)[0][0] if bases else "10"
    together = [
        re.fullmatch(rf"{re.escape(base)}(\d+)", reading) for reading in readings
    ]
    of_base = [bool(match and (match[2] or "10") == base) for match in written]
    shown = [
        power or bool(exponent and match)
        for power, exponent, match in zip(of_base, raised, together, strict=True)
    ]
    candidates = [
        index for index, match in enumerate(together) if of_base[index] or match
    ]
    values = []
    for index, reading in enumerate(readings):
        others = [shown[other] for other in candidates if other != index]
        mostly = 2 * sum(others) > len(others)
        exponent = raised[index]
        if match := written[index]:
            power = float(match[2] or 10) ** int(match[3])
            values.append(float(match[1] or 1) * power)
        elif (match := together[index]) and (exponent or mostly):
            sign = exponent[1] if exponent else 1
            values.append(float(base) ** (sign * int(match[1])))
        elif _NUMBER.fullmatch(reading):  # less any % and thousands separators
            values.append(float(_NUMBER.sub(r"\1", reading).replace(",", "")))
        else:  # a number with an SI prefix, a unit or both
            match = _SI.fullmatch(reading)
            assert match is not None  # noqa: S101
            prefix = match[2] or match[4]
            values.append(float(match[1]) * (_PREFIXES[prefix] if prefix else 1))
    signed: npt.NDArray[np.float64] = np.asarray(values, dtype=np.float64) * signs
    return signed


def _base(reading: str, length: int) -> str | None:
    """Return the first ``length`` digits of a reading, with any point among them.

    Returns None unless they make a number and more digits follow them.
    """
    match = re.match(rf"(?:\d\.?){{{length}}}(?=\d)", reading)
    return match[0] if match and _DIGITS.fullmatch(match[0]) else None


def _reading(label: _Text, height: float = math.inf) -> str:
    """Return a label's plain text, with misread digits, without tick marks.

    OCR can read 0 as O or o, and 1 as l, I or |. In a label with a digit,
    these letters are read as digits, but l, I and | only before a digit or
    a point, as after one they may be a unit, such as l for litres.

    Where no axis line joins them, OCR can read a tick mark as a dash: after
    a y-axis label, or before an x-axis label, whose box the tick then makes
    ``_RAISED_TICK`` times taller than the usual ``height`` or more.
    """
    text = label.plain
    if _DIGIT.search(text):
        text = _ZERO.sub("0", _ONE.sub("1", text))
    if match := _TRAILING_DASH.fullmatch(text):
        text = match[1]
    if text.startswith("-") and label.top - label.bottom >= _RAISED_TICK * height:
        text = text[1:]
    return text


def _exponent(ink: npt.NDArray[np.uint8], label: _Text) -> tuple[int, int] | None:
    """Return how long a label's base is and the sign of its exponent, if any.

    The characters are the pieces of ink in the label's box at least a third as
    tall as the tallest, which leaves out points, minus signs and flat tick
    marks. A character is raised if its bottom is ``_RAISED`` of the
    characters' height or more above the lowest bottom. The base is the
    characters that are not raised, leaving out tick marks above the label,
    and the last character, the one ending furthest right, is an exponent if
    it is raised, starts after the middle of the base's last character, and
    is at most ``_SMALL`` as tall as the base's tallest, as exponents are
    drawn smaller: a digit as tall, raised, is slanted, as the 0 of 10 is
    written rising to the right.
    The characters of a label written upwards, as rotated tick labels can
    be, stand one above another, so its last one is raised but no exponent.
    The exponent is negative if a flat piece, at least twice as wide as tall,
    lies level with the exponent and before it, after the middle of the
    base's last character.

    Returns:
        The number of characters in the base and the sign of the exponent, or
        None if the label has no exponent.
    """
    height = ink.shape[0]
    box = ink[
        max(height - math.ceil(label.top), 0) : height - math.floor(label.bottom),
        max(math.floor(label.left), 0) : math.ceil(label.right),
    ]
    stats = cv2.connectedComponentsWithStats(box)[2][1:]  # the first is background
    if not len(stats):
        return None
    left, top, width, tall = stats[:, :4].T
    characters = np.flatnonzero(tall >= tall.max() / 3)
    bottoms = top + tall
    lowest = bottoms[characters].max()  # rows count downwards
    raised = lowest - bottoms >= _RAISED * (lowest - top[characters].min())
    last = characters[np.argmax(left[characters] + width[characters])]
    base = characters[~raised[characters]]
    middles = top + tall / 2
    centres = left + width / 2
    if (
        not raised[last]
        or left[last] <= centres[base].max()
        or tall[last] > _SMALL * tall[base].max()
    ):
        return None
    minus = (
        (tall < tall.max() / 3)
        & (width >= 2 * tall)
        & (top[last] <= middles)
        & (middles <= bottoms[last])
        & (centres[base].max() < centres)
        & (centres < left[last])
    )
    return len(base), -1 if minus.any() else 1


def _most_in_line(
    pixels: npt.NDArray[np.float64], values: npt.NDArray[np.float64], tolerance: float
) -> npt.NDArray[np.bool_]:
    """Return which values lie on the line that the most of them lie close to.

    Each pair of values sets a line, so a misread value cannot skew it. Values
    that are not a number lie on no line.
    """
    best = np.zeros(len(values), dtype=np.bool_)
    for first, second in itertools.combinations(np.flatnonzero(~np.isnan(values)), 2):
        if values[first] == values[second]:
            continue
        per_unit = (pixels[second] - pixels[first]) / (values[second] - values[first])
        expected = pixels[first] + (values - values[first]) * per_unit
        in_line = np.abs(pixels - expected) <= tolerance
        if np.count_nonzero(in_line) > np.count_nonzero(best):
            best = in_line
    return best


def _evenly_stepped(
    pixels: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    in_line: npt.NDArray[np.bool_],
) -> npt.NDArray[np.bool_]:
    """Return which values in line take the even steps that the most of them take.

    Plotting libraries label a linear axis at even steps, such as 0, 250 and
    500, so a value off the steps that the others take, such as 758 read for
    750, is misread, though it may lie close enough to its tick to be in
    line. Each pair of values in line sets a step: their difference over the
    number of ticks between them, counted in the shortest spacing of the
    labels in line. A value takes the steps if it lies within
    ``_STEP_TOLERANCE`` of a step from the first value of the pair. The steps
    that the most values take win, the longest in a tie. Two labels at one
    place, as OCR may read one twice, or of one value, set no step.
    """
    indices = np.flatnonzero(in_line)
    gaps = np.diff(pixels[indices])
    best = np.zeros_like(in_line)
    if not np.any(gaps > 0):
        return best
    spacing = float(gaps[gaps > 0].min())
    longest = 0.0
    for first, second in itertools.combinations(indices, 2):
        ticks = round(float(pixels[second] - pixels[first]) / spacing)
        step = float(abs(values[second] - values[first])) / max(ticks, 1)
        if not ticks or not step:
            continue
        steps = (values - values[first]) / step
        taken = in_line & (np.abs(steps - np.round(steps)) <= _STEP_TOLERANCE)
        if (np.count_nonzero(taken), step) > (np.count_nonzero(best), longest):
            best, longest = taken, step
    return best


def _axis_lines(
    ink: npt.NDArray[np.bool_], x_labels: Sequence[_Text], y_labels: Sequence[_Text]
) -> tuple[float | None, float | None]:
    """Find the x-coordinate of the y-axis line and the y-coordinate of the x-axis's.

    The y-axis line is the leftmost column, from the right of the y-axis tick
    labels to just past the middle of the first x-axis tick label, or to its
    right end, with ink along ``_LINE_COVER`` of the span of the y-axis
    ticks, as a flat stretch of a curve on the first tick seldom has. The
    labels end where most of them do, as OCR can stretch the box of one over
    the axis line, such as the label at the corner beside a wide x-axis
    label. The x-axis line is found the same way, but further past the first
    y-axis tick label, by ``_SNAP_REACH`` of the tick spacing, or to its top,
    as rotated tick labels lie beside their ticks, or end at them, as
    ``_snap`` finds. An axis without such a line gives None.
    """
    height = ink.shape[0]
    first_x, last_x = x_labels[0].x, x_labels[-1].x
    first_y, last_y = y_labels[0].y, y_labels[-1].y
    spacing = float(np.median(np.diff([label.y for label in y_labels])))

    # Columns run from the labels to the plot; so do rows, read bottom to top.
    start = math.ceil(np.median([label.right for label in y_labels]))
    rows = slice(height - math.floor(last_y), height - math.ceil(first_y) + 1)
    end = max(first_x + _AXIS_REACH, x_labels[0].right)
    columns = ink[rows, start : math.floor(end) + 1]
    x = _first_line(columns.sum(axis=0), last_y - first_y, start + 0.5)

    start = math.ceil(np.median([label.top for label in x_labels]))
    end = max(first_y + _AXIS_REACH + _SNAP_REACH * spacing, y_labels[0].top)
    rows = slice(height - math.floor(end), height - start + 1)
    lines = ink[rows, math.ceil(first_x) : math.floor(last_x) + 1][::-1]
    y = _first_line(lines.sum(axis=1), last_x - first_x, start - 0.5)
    return x, y


def _beyond(edges: Sequence[float], first: float, height: float) -> float:
    """Return where a missing axis line lies, beyond its labels' inner edges.

    Tick marks and their padding take ``_TICK_GAP`` of a label's ``height``
    beyond the labels, but the line lies no more than halfway from them to
    ``first``, the first tick of the other axis.
    """
    edge = float(np.median(edges))
    return min(edge + _TICK_GAP * height, (edge + float(first)) / 2)


def _first_line(
    counts: npt.NDArray[np.intp], span: float, start: float
) -> float | None:
    """Return the position of the first count of ``_LINE_COVER`` of the span, if any.

    ``start`` is the position of the centre of the first pixel counted.
    """
    long = np.flatnonzero(counts >= span * _LINE_COVER)
    return float(start + long[0]) if len(long) else None


def _line_end(pixels: npt.NDArray[np.bool_], start: float) -> float:
    """Return where a line ends, running on from ``start``.

    ``pixels`` marks which pixels along the line, from position 0, have ink.
    """
    run = pixels[math.ceil(start) :]
    return math.ceil(start) + (len(run) if run.all() else int(np.argmin(run)))


def _right_column(
    numbers: Sequence[_Text],
    span: tuple[float, float],
    calibration: Calibration,
    ink: npt.NDArray[np.uint8] | None,
    height: float,
) -> _InLine | None:
    """Return the tick labels of a second y-axis, on the right, if there is one.

    Its tick labels are a column of numbers starting within ``span``,
    beyond the right end of the x-axis, aligned on the left, with values in
    line, as ``_in_line`` finds them, which gives their values and whether
    the axis is logarithmic. If the x-axis has a line, the span ends
    ``_RIGHT_REACH`` label heights beyond the line's end, where the
    right-hand axis line is, as a colour bar's labels lie further out,
    beyond the bar. A copy of the left y-axis on the right, with the same
    values, is none. ``ink`` is None for a drawing, which is read from its
    text, and ``height`` is the usual height of a label.
    """
    beyond = [number for number in numbers if span[0] < number.left <= span[1]]
    columns = [
        column
        for column in _groups(beyond, lambda text: text.left)
        if len(column) >= MIN_TICKS
    ]
    # Labels across the span, such as one with a tick mark read into it,
    # which starts before the line, are a second y-axis if they are in line,
    # and if not, may be one that cannot be read.
    near = [n for n in numbers if n.left <= span[1] and n.right > span[0]]
    candidates = [columns[0] if columns else beyond, near]
    for candidate in candidates:
        if len(candidate) < MIN_TICKS:
            continue
        try:
            labels, values, log, _ = _in_line(
                candidate, lambda t: t.y, "right y", ink, height
            )
        except MisreadError:
            raise
        except ValueError:
            continue
        break
    else:
        if len(near) < MIN_TICKS:
            return None
        shown = ", ".join(_reading(label, height) for label in near)
        warnings.warn(
            f"the numbers right of the plot, {shown}, are not read as a second "
            "y-axis, so every curve is written in the units of the left one; "
            "if some are plotted against the right, give it with -p2 and -l2",
            stacklevel=2,
        )
        return None
    heights = np.array([[0.0, label.y] for label in labels])
    left = calibration.to_data(heights)[:, 1]
    if np.allclose(left, values, atol=_TICK_TOLERANCE * np.ptp(values)):
        return None
    return _InLine(labels, values, log)


def _contrast(image: Image) -> npt.NDArray[np.uint8]:
    """Return the ink of an image as what differs from its background colour.

    That is ``_FAINT_LINE`` levels or more from the median of every
    ``_SAMPLES``-th pixel, which keeps light colours, such as the orange of a
    second y-axis's labels, that Otsu's method, as ``ink_mask`` uses, can
    take for background, and so keeps the raised exponents of their powers.
    """
    background = np.median(image.reshape(-1, 3)[::_SAMPLES], axis=0)
    ink = np.max(np.abs(image - background), axis=2) > _FAINT_LINE
    return ink.astype(np.uint8) * 255


def _without_tick(label: _Text, line: float, image: Image) -> _Text:
    """Return a label right of an axis line without a tick mark read as a dash.

    OCR can read a tick mark right of the line, where a second y-axis has
    them, as a minus sign before the label, most often where the mark is
    drawn in a colour, as the label is. Such a mark is joined to the line,
    while a minus sign stands apart, so the dash is the mark if no piece of
    ink apart from the line and its marks lies before the label's first
    character, the leftmost piece at least a third as tall as the tallest,
    and is flat, at least twice as wide as tall. Ink is what differs from
    the box's usual colour by ``_FAINT_LINE`` levels or more, as light
    colours, which Otsu's method can take for background, do.
    """
    text = label.plain
    height = image.shape[0]
    box = image[
        max(height - math.ceil(label.top), 0) : height - math.floor(label.bottom),
        max(math.floor(line), 0) : math.ceil(label.right),
    ]
    if not text.startswith("-") or not box.size:
        return label
    background = np.median(box.reshape(-1, 3), axis=0)
    ink = np.max(np.abs(box - background), axis=2) > _FAINT_LINE
    stats = cv2.connectedComponentsWithStats(ink.astype(np.uint8))[2][1:]
    stats = stats[stats[:, 0] > 0]  # not the line and the marks joined to it
    if not len(stats):
        return label
    left, _, width, tall = stats[:, :4].T
    first = left[tall >= tall.max() / 3].min()
    if ((left < first) & (width >= 2 * tall)).any():
        return label
    return replace(label, text=text[1:])


@dataclass(frozen=True, slots=True)
class _YAxis:
    """A y-axis on the right of a plot, as ``_right_y`` reads it.

    ``line`` is the x-coordinate of its axis line, ``ticks`` its ticks, with
    their values in its units, ``title`` its title, or None, ``offset`` the
    offset printed beside it, which the values include, and ``colour`` the
    colour that marks it, as ``Axes.y_colour`` gives it.
    """

    line: float
    ticks: tuple[Tick, ...]
    title: str | None
    offset: float
    colour: Colour | None


def _right_axes(
    image: Image,
    ink: npt.NDArray[np.uint8],
    column: _InLine,
    words: Sequence[_Text],
    axes: Axes,
) -> Axes:
    """Return the second y-axis of a plot, on the right, as axes of its own.

    Its tick labels, their values and whether it is logarithmic are
    ``column``, as ``_right_column`` finds them, and its other texts are
    among ``words``; it is read as ``_right_y`` reads it. It shares the
    x-axis of ``axes``, and its origin lies where its line meets the x-axis.
    """
    bottom = axes.calibration.origin[1]
    right = _right_y(image, ink, column, words, (axes.x_ticks[-1][0], bottom))
    calibration = Calibration.from_ticks(
        axes.x_ticks,
        right.ticks,
        (right.line, bottom),
        x_log=axes.calibration.x_log,
        y_log=column.log,
    )
    return Axes(
        calibration,
        axes.x_ticks,
        right.ticks,
        axes.x_title,
        right.title or _unit_title(column.labels, "y2"),
        axes.x_offset,
        right.offset,
        y_colour=right.colour,
    )


def _right_y(
    image: Image,
    ink: npt.NDArray[np.uint8],
    column: _InLine,
    words: Sequence[_Text],
    frame: Point,
) -> _YAxis:
    """Read a y-axis on the right of a plot.

    Its tick labels, their values and whether it is logarithmic are
    ``column``, and its other texts are among ``words``. ``frame`` holds
    the position of the last x-axis tick and the height of the x-axis. It
    is read as the left y-axis is, but on the far side of its labels: its
    line is the rightmost column of ink left of them, as ``_right_line``
    finds it, or else lies just beyond them, as by ``_beyond``; its ticks
    lie at the tick marks right of the line, above the x-axis; its scale
    factor or offset is the one ``_right_scale`` finds; and its title is the
    text right of its labels, as ``_right_title`` reads it. Its colour is
    found as the left y-axis's is.
    """
    labels, values = column.labels, column.values
    last, bottom = frame
    height = float(np.median([label.top - label.bottom for label in labels]))
    pixels = np.array([label.y for label in labels])
    found = _right_line(ink > 0, labels, last - _AXIS_REACH)
    if found is None:
        line = -_beyond([-label.left for label in labels], -last, height)
    else:
        line = found
        marks = _y_marks(ink[:, ::-1] > 0, ink.shape[1] - line, bottom - _AXIS_REACH)
        ends = [[label.bottom for label in labels], [label.top for label in labels]]
        rotated = abs(_glyph_slant(ink, labels)) >= _TILT
        pixels = _snap([pixels, *map(np.array, ends)], marks, rotated=rotated)
    scale, offset = _right_scale(words, labels, line)
    words = [word for word in words if not _scaling(word)]
    span = (bottom, max(label.top for label in labels))
    title, factor = _factor(_right_title(words, labels, span, image, ink))
    ticks = tuple(
        (float(pixel), (value * scale + offset) * factor)
        for pixel, value in zip(pixels, values, strict=True)
    )
    colour = _marking(
        _ink_colour(image, ink, labels),
        _ink_colour(image, ink, _beside(words, labels, span, right=True)),
        None if found is None else _line_colour(image, ink, line, labels),
    )
    return _YAxis(line, ticks, title, offset * factor, colour)


def _fit_right(
    image: Image,
    ink: npt.NDArray[np.uint8],
    texts: Sequence[_Text],
    x_axis: _InLine,
    y_axis: _InLine,
) -> Axes:
    """Fit the axes of a plot whose y-axis tick labels lie right of it.

    The x-axis's tick labels, their values and whether it is logarithmic
    are ``x_axis``, and the y-axis's ``y_axis``. The x-axis is read as
    ``_fit_axes`` reads it, and the y-axis as ``_right_y`` reads a second
    y-axis. As the y-axis line lies on the right, the plot starts where the
    x-axis line starts, on the left, or, without one, half a tick spacing
    before the first x-axis tick, and the axes' origin lies there. The
    y-axis tick labels must start beyond the right end of the x-axis line,
    and within ``_RIGHT_REACH`` label heights of it, as ``_right_column``
    finds a second y-axis's: a colour bar's lie further out, beyond the bar.

    Raises:
        _NoTicksError: If the labels do not lie there, so are no y-axis's.
    """
    x_labels, x_values, *_ = x_axis
    y_labels = y_axis.labels
    height = float(np.median([label.top - label.bottom for label in y_labels]))
    _, line = _axis_lines(ink > 0, x_labels, y_labels)  # the x-axis line
    x_pixels = np.array([label.x for label in x_labels])
    if line is None:
        start = float(x_pixels[0] - np.median(np.diff(x_pixels)) / 2)
        origin = (start, _beyond([t.top for t in x_labels], y_labels[0].y, height))
        end, reach = max(label.right for label in x_labels), math.inf
    else:
        row = ink[round(ink.shape[0] - line - 0.5)] > 0
        # Where the line starts, running on leftwards from the first tick.
        start = len(row) - _line_end(row[::-1], len(row) - x_pixels[0]) + 0.5
        origin = (start, line)
        marks = _x_marks(ink > 0, line, start)
        ends = [[label.left for label in x_labels], [label.right for label in x_labels]]
        rotated = abs(_glyph_slant(ink, x_labels)) >= _TILT
        x_pixels = _snap([x_pixels, *map(np.array, ends)], marks, rotated=rotated)
        end = _line_end(row, start)
        reach = end + _RIGHT_REACH * height
    if not end < min(label.left for label in y_labels) <= reach:
        raise _NoTicksError("y")
    every = _without_second_lines(
        [text for text in texts if text not in {*x_labels, *y_labels}], x_labels
    )
    (x_scale, x_offset), _ = _scales(every, origin, x_labels, y_labels)
    right = _right_y(image, ink, y_axis, every, (float(x_pixels[-1]), origin[1]))
    words = [word for word in every if not _scaling(word)]
    x_span = (origin[0], max(end, x_labels[-1].right))
    x_title, x_factor = _factor(
        _x_title(words, x_labels, x_span) or _unit_title(x_labels, "x")
    )
    x_ticks = tuple(
        (float(pixel), (value * x_scale + x_offset) * x_factor)
        for pixel, value in zip(x_pixels, x_values, strict=True)
    )
    return Axes(
        _calibrated(x_ticks, right.ticks, origin, x_axis, y_axis),
        x_ticks,
        right.ticks,
        x_title,
        right.title or _unit_title(y_axis.labels, "y"),
        x_offset * x_factor,
        right.offset,
        y_colour=right.colour,
    )


def _right_line(
    ink: npt.NDArray[np.bool_], labels: Sequence[_Text], stop: float
) -> float | None:
    """Find the x-coordinate of the line of a second y-axis, on the right.

    It is the rightmost column left of the axis's tick labels, as far as
    ``stop``, just short of the last x-axis tick, with ink along
    ``_LINE_COVER`` of the span of the axis's ticks, as ``_axis_lines``
    finds the left y-axis's line; or None if there is none.
    """
    height = ink.shape[0]
    first, last = labels[0].y, labels[-1].y
    rows = slice(height - math.floor(last), height - math.ceil(first) + 1)
    start = math.floor(np.median([label.left for label in labels]))
    # From the labels leftwards, so positions count down from the labels.
    columns = ink[rows, math.ceil(stop) : start][:, ::-1]
    x = _first_line(columns.sum(axis=0), last - first, 0.5 - start)
    return None if x is None else -x


def _right_scale(
    words: Sequence[_Text], labels: Sequence[_Text], line: float
) -> tuple[float, float]:
    """Return the scale factor and offset printed beside a second y-axis, or 1 and 0.

    Plotting libraries print them above the axis's tick labels, ending at
    its ``line``, as they print the left y-axis's starting at its own: so a
    word above the topmost label that ends within a label's height of the
    line, or beyond it, as ``_scales`` reads the left's.

    Raises:
        ValueError: If the text there looks like an offset but does not read
            as one.
    """
    top = max(label.y for label in labels)
    reach = line - np.median([label.top - label.bottom for label in labels])
    found = (1.0, 0.0)
    for word in words:
        if word.y > top and word.right >= reach:
            found = _scale(word) or found
    return found


def _beside(
    words: Sequence[_Text],
    labels: Sequence[_Text],
    span: tuple[float, float],
    *,
    right: bool = False,
) -> list[_Text]:
    """Return the words beyond a y-axis's tick labels, centred within ``span``.

    They are those left of the labels, or right of them if ``right``, as the
    title of a second y-axis, on the right, lies.
    """
    if right:
        edge = max(label.right for label in labels)
        return [w for w in words if w.x > edge and span[0] <= w.y <= span[1]]
    edge = min(label.left for label in labels)
    return [w for w in words if w.x < edge and span[0] <= w.y <= span[1]]


def _marking(*colours: Colour | None) -> Colour | None:
    """Return the first of some colours that is not black or grey, or None.

    A colour is grey if its channels span less than ``_CHROMA`` levels.
    """
    return next(
        (c for c in colours if c is not None and max(c) - min(c) >= _CHROMA), None
    )


def _ink_colour(
    image: Image, ink: npt.NDArray[np.uint8], texts: Sequence[_Text]
) -> Colour | None:
    """Return the colour that texts are drawn in, from the ink in their boxes.

    It is that of the ink furthest from the background, as ``_deepest`` finds
    it, or None if their boxes hold no ink.
    """
    height = image.shape[0]
    pixels: list[npt.NDArray[Any]] = [np.empty((0, 3), dtype=np.uint8)]
    for text in texts:
        rows = slice(
            max(height - math.ceil(text.top), 0), height - math.floor(text.bottom)
        )
        columns = slice(max(math.floor(text.left), 0), math.ceil(text.right))
        pixels.append(image[rows, columns][ink[rows, columns] > 0])
    return _deepest(image, np.vstack(pixels))


def _line_colour(
    image: Image, ink: npt.NDArray[np.uint8], line: float, labels: Sequence[_Text]
) -> Colour | None:
    """Return the colour of a y-axis line at ``line``, along its tick labels' span.

    It is that of the line's ink furthest from the background, as
    ``_deepest`` finds it.
    """
    height = image.shape[0]
    rows = slice(height - math.floor(labels[-1].y), height - math.ceil(labels[0].y) + 1)
    column = round(line - 0.5)
    return _deepest(image, image[rows, column][ink[rows, column] > 0])


def _deepest(image: Image, pixels: npt.NDArray[Any]) -> Colour | None:
    """Return the colour of the half of some pixels furthest from the background.

    Anti-aliasing blends the edges of lines and text with the background, so
    the colour they are drawn in is that of their pixels furthest from it,
    by the median of each channel; or None if there are no pixels. The
    background is the median colour of the image, from at most about
    ``_SAMPLES`` pixels each way, as most of a plot is background.
    """
    if not len(pixels):
        return None
    rows, columns = (max(side // _SAMPLES, 1) for side in image.shape[:2])
    background = np.median(image[::rows, ::columns].reshape(-1, 3), axis=0)
    far = np.abs(pixels.astype(np.float64) - background).sum(axis=1)
    deepest = np.median(pixels[far >= np.median(far)], axis=0)
    red, green, blue = (round(float(level)) for level in deepest)
    return red, green, blue


def _x_marks(
    ink: npt.NDArray[np.bool_], line: float, start: float
) -> npt.NDArray[np.float64]:
    """Return the x-coordinates of the tick marks below the x-axis line.

    ``line`` is the line's lowest row, as ``_axis_lines`` finds it, and a tick
    mark has ink in the ``_MARK_LENGTH`` rows below it. The marks lie right
    of ``start``, where the y-axis tick labels end, as the ink of a label
    there, such as the lowest written at a slant, is no mark.
    """
    row = round(ink.shape[0] - line - 0.5)
    marks = _middles(ink[row + 1 : row + 1 + _MARK_LENGTH].all(axis=0))
    return marks[marks > start]


def _y_marks(
    ink: npt.NDArray[np.bool_], line: float, start: float
) -> npt.NDArray[np.float64]:
    """Return the y-coordinates of the tick marks left of the y-axis line.

    ``line`` is the line's leftmost column, as ``_axis_lines`` finds it, and a
    tick mark has ink in the ``_MARK_LENGTH`` columns left of it. The marks
    lie above ``start``, where the x-axis tick labels end, as the ink of a
    label there, such as the first, is no mark.
    """
    column = round(line - 0.5)
    marked = ink[:, max(column - _MARK_LENGTH, 0) : column].all(axis=1)
    marks = np.asarray(ink.shape[0] - _middles(marked), dtype=np.float64)
    return marks[marks > start]


def _middles(marked: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
    """Return the middles of the runs of marked pixels, as pixel coordinates."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], marked.astype(np.int8), [0]))))
    return (edges[::2] + edges[1::2]) / 2


def _snap(
    anchors: Sequence[npt.NDArray[np.float64]],
    marks: npt.NDArray[np.float64],
    *,
    rotated: bool,
) -> npt.NDArray[np.float64]:
    """Return where the tick of each label lies, from anchors and tick marks.

    The anchors are points of each label by which it may be aligned with its
    tick: first its middle, then its ends. Labels are centred on their ticks
    if their middles lie within ``_SNAP_SLACK`` of the marks, by their median
    distance. Their ticks then lie at their middles: plotting libraries may
    move marks to whole pixels, half a pixel from where the curves are drawn,
    and OCR's box fits a label written across to a pixel. But if the labels
    are ``rotated``, with characters slanting ``_TILT`` degrees or more, as
    ``_glyph_slant`` finds, OCR's boxes can put their middles two pixels
    off, so each moves to the mark nearest its middle. Labels may otherwise lie alike
    to one side of their marks, as
    rotated y-axis labels do: if their middles, moved by the median of the
    distances from each to the mark nearest it, lie within ``_SNAP_SLACK`` of
    the marks, and the move is within ``_SNAP_REACH`` of the tick spacing,
    each label moves to the mark nearest its middle so moved; but not if two
    marks lie less than half the tick spacing apart, as the minor ticks of a
    logarithmic axis do, which could lie alike beside the labels as well.
    Otherwise, if
    the ends at one side lie at most half as far from the marks as the
    middles, and within ``_SNAP_REACH`` of the tick spacing, labels end at
    their ticks, as rotated x-axis labels do, and each moves to the mark
    nearest that end. A label moves only to a mark that close, and otherwise
    stays where it is, as do labels that lie none of these ways.
    """
    middles, *ends = anchors
    spacing = float(np.median(np.diff(np.sort(middles))))
    if len(marks) < MIN_TICKS:
        return middles

    def nearest(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return marks[np.abs(points[:, np.newaxis] - marks).argmin(axis=1)]

    def offsets(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.abs(nearest(points) - points)

    def offset(points: npt.NDArray[np.float64]) -> float:
        return float(np.median(offsets(points)))

    shift = float(np.median(nearest(middles) - middles))
    if offset(middles) <= _SNAP_SLACK:
        if not rotated:
            return middles
        best = middles
    elif (
        offset(middles + shift) <= _SNAP_SLACK
        and abs(shift) <= _SNAP_REACH * spacing
        and 2 * np.diff(np.sort(marks)).min() >= spacing
    ):
        best = middles + shift
    else:
        best = min(ends, key=offset)
        if offset(best) > _SNAP_REACH * spacing or 2 * offset(best) > offset(middles):
            return middles
    return np.where(offsets(best) <= _SNAP_REACH * spacing, nearest(best), best)


def _scales(
    words: Sequence[_Text],
    origin: Point,
    x_labels: Sequence[_Text],
    y_labels: Sequence[_Text],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return the scale factor and offset printed beside each axis, or 1 and 0.

    Plotting libraries print the y-axis's scale factor or offset above its
    tick labels, starting at the axis, and the x-axis's below the axis,
    towards its right end. The y-axis's lies above the middle of the topmost
    label, but beside its top half if that label's tick is at the top of the
    axis. Text elsewhere that looks like one, such as a legend entry of
    1e-3, or the y-axis's scale factor of a plot below, is not one.

    An offset, such as +1e3, is added to the tick values after the scale
    factor, which matplotlib prints before it, as in 1e-7+1e4.

    Raises:
        ValueError: If the text there looks like an offset but does not read
            as one.
    """
    top = max(label.y for label in y_labels)
    middle = (x_labels[0].x + x_labels[-1].x) / 2
    reach = origin[0] + np.median([label.top - label.bottom for label in y_labels])
    scales = [(1.0, 0.0), (1.0, 0.0)]
    for word in words:
        if word.y < origin[1] and word.x > middle:
            axis = 0
        elif word.y > top and word.left <= reach:
            axis = 1
        else:
            continue
        scales[axis] = _scale(word) or scales[axis]
    return scales[0], scales[1]


def _scale(word: _Text) -> tuple[float, float] | None:
    """Return the scale factor and offset that a word reads as, or None if none.

    Raises:
        ValueError: If the word looks like an offset but does not read as one.
    """
    if match := _SCALE.fullmatch(word.plain):
        return 10.0 ** int(match[1]), 0.0
    if match := _OFFSET.fullmatch(word.plain):
        power, sign, base, exponent = match.groups()
        scale = 1.0 if power is None else 10.0 ** int(power)
        return scale, float(f"{sign}{base or 1}e{exponent}")
    if _OFFSET_LIKE.fullmatch(word.plain):
        msg = f"cannot read an axis whose ticks are offset by {word.text}"
        raise ValueError(msg)
    return None


def _scaling(word: _Text) -> bool:
    """Return whether a word reads as a scale factor or offset, as ``_scales`` reads."""
    return bool(_SCALE.fullmatch(word.plain) or _OFFSET.fullmatch(word.plain))


def _without_second_lines(
    words: Sequence[_Text], x_labels: Sequence[_Text]
) -> list[_Text]:
    """Return words without those that are second lines of the x-axis tick labels.

    Tick labels can run over two lines or more, as in 2 above (120), or 0
    above s. Words in the row nearest below the labels whose middles lie
    within the box of a label are its second lines if at least ``MIN_TICKS``
    labels have one, as a title, centred along the axis, does not. So are
    those of each row below that likewise. Other words in such a row, such
    as a scale factor beyond the last label, are kept.
    """
    words = list(words)
    bottom = min(label.bottom for label in x_labels)
    for row in _groups([word for word in words if word.y < bottom], lambda w: -w.y):
        under = {
            word: label
            for word in row
            for label in x_labels
            if label.left <= word.x <= label.right
        }
        if len(set(under.values())) < MIN_TICKS:
            break
        words = [word for word in words if word not in under]
    return words


def _x_title(
    words: Sequence[_Text], x_labels: Sequence[_Text], span: tuple[float, float]
) -> str | None:
    """Return the lines of text nearest below the x-axis tick labels.

    The title is centred within ``span``, along the axis.
    """
    bottom = min(label.bottom for label in x_labels)
    below = [word for word in words if word.y < bottom and span[0] <= word.x <= span[1]]
    return _title(_lines(below))


def _y_title(
    words: Sequence[_Text],
    y_labels: Sequence[_Text],
    span: tuple[float, float],
    image: Image,
    ink: npt.NDArray[np.uint8],
) -> str | None:
    """Return the lines of text nearest left of the y-axis tick labels.

    The title is centred within ``span``, along the axis, and read from the
    words there, nearest the labels first, as ``_upright_title`` reads it,
    turned upright from the image left of the labels.
    """
    beside = _beside(words, y_labels, span)
    if not beside:
        return None
    edge = math.floor(min(label.left for label in y_labels))
    stop = min(math.ceil(max(word.right for word in beside)), edge)
    return _upright_title(
        sorted(beside, key=lambda word: -word.right),
        span,
        lambda: _read_upwards(image, ink, stop),
    )


def _right_title(
    words: Sequence[_Text],
    labels: Sequence[_Text],
    span: tuple[float, float],
    image: Image,
    ink: npt.NDArray[np.uint8],
) -> str | None:
    """Return the lines of text nearest right of a second y-axis's tick labels.

    The title is read as ``_y_title`` reads the left one's, from the words
    right of the labels and the image right of them turned upright. OCR turns
    text that it takes for upside down, so a title written downwards, as
    spreadsheets write that of a second y-axis, is read too.
    """
    beside = _beside(words, labels, span, right=True)
    if not beside:
        return None
    edge = math.ceil(max(label.right for label in labels))
    start = max(math.floor(min(word.left for word in beside)), edge)
    return _upright_title(
        sorted(beside, key=lambda word: word.left),
        span,
        lambda: _read_upwards(image, ink, image.shape[1], left=start),
    )


def _upright_title(
    beside: Sequence[_Text],
    span: tuple[float, float],
    upright: Callable[[], list[_Text]],
) -> str | None:
    """Return the title of a y-axis from the words beside its labels, nearest first.

    OCR can split a title written upwards into pieces, or misread it, so
    unless the words in line with the nearest are ``_WRITTEN`` times wider
    than tall, and so run across, the title is read again from the text
    beside the labels turned upright, as ``upright`` reads it, centred within
    ``span``. If they are about as wide as tall, as a single letter is, the
    title is read whichever way OCR is surer of, upwards if it is as sure.
    So it is if it reads upright as it does as first read but with a
    character twice, as OCR can read a turned capital delta.
    """
    nearest = beside[0]
    column = [
        word for word in beside if abs(word.x - nearest.x) < nearest.right - nearest.x
    ]
    across = _lines(column)
    width = sum(word.right - word.left for word in column)
    height = sum(word.top - word.bottom for word in column)
    if width >= _WRITTEN * height:
        return _title(across)
    read = [text for text in upright() if span[0] <= text.x <= span[1]]
    # Transposed, the lines of a title written upwards run from the last up.
    upwards = _lines(read or map(_transposed, beside))[::-1]
    if height >= _WRITTEN * width and not _doubled(upwards, across):
        return _title(upwards)
    return _title(max(upwards, across, key=_score))


def _doubled(lines: Sequence[_Text], others: Sequence[_Text]) -> bool:
    """Return whether a title reads as another with one of its characters twice."""
    title, other = _title(lines) or "", _title(others) or ""
    return any(
        title[:index] + title[index + 1 :] == other
        for index in range(1, len(title))
        if title[index] == title[index - 1]
    )


def _factor(title: str | None) -> tuple[str | None, float]:
    """Return a title without the scale factor it gives its axis, and the factor.

    The factor is a power of ten, after an opening bracket or a slash, as in
    Current (x10^-3 A), Count (x10^3) or Energy / 10^3 J, with superscript
    exponents, whose values are in units of 10^-3 A, thousands, or 10^3 J.
    The title is left as Current (A), Count or Energy / J, without brackets
    left empty. The prefixes of units, as in Voltage (mV), are kept: values
    stay in the units the title names. A title without a factor has a
    factor of 1.
    """
    match = _TITLE_FACTOR.search(title or "")
    if title is None or match is None:
        return title, 1.0
    exponent = match[2] or match[3].translate(_PLAIN)
    title = title[: match.start()] + match[1] + title[match.end() :]
    return _EMPTY_BRACKETS.sub("", title).strip() or None, 10.0 ** int(exponent)


def _lines(texts: Iterable[_Text]) -> list[_Text]:
    """Return the lines of a title, the topmost first, each as one text.

    The first line is the topmost text and the words level with it, as
    ``_words`` finds them. Each line after it lies below the one before,
    within ``_LINE_SPACING`` times the height of the taller of the two,
    centre to centre, as a line of short letters, such as T, has a short
    box; and aligned with it, the middle of one lying within the other, so
    text further on, such as a caption, is left out.
    """
    remaining = list(texts)
    lines: list[_Text] = []
    while remaining:
        nearest = max(remaining, key=lambda text: text.top)
        half = nearest.top - nearest.y
        level = [text for text in remaining if abs(text.y - nearest.y) < half]
        line = _line(_words(level, nearest))
        if lines and not _follows(line, lines[-1]):
            break
        lines.append(line)
        remaining = [text for text in remaining if text.y <= nearest.y - half]
    return lines


def _words(level: Sequence[_Text], first: _Text) -> list[_Text]:
    """Return the words of the line of a text, among the texts level with it.

    The words run on from the text, each within ``_WORD_SPACING`` times its
    height of the next, so texts further along the same level, such as the
    labels of other plots below a wide one's title, are not words of it.
    """
    gap = _WORD_SPACING * (first.top - first.bottom)
    runs: list[list[_Text]] = []
    end = -math.inf
    for text in sorted(level, key=lambda text: text.left):
        if text.left - end > gap:
            runs.append([])
        runs[-1].append(text)
        end = max(end, text.right)
    return next(run for run in runs if first in run)


def _line(texts: Sequence[_Text]) -> _Text:
    """Return the texts of a line, read from left to right, as one text."""
    return _Text(
        " ".join(text.text for text in sorted(texts, key=lambda text: text.x)),
        min(text.left for text in texts),
        min(text.bottom for text in texts),
        max(text.right for text in texts),
        max(text.top for text in texts),
        float(np.mean([text.score for text in texts])),
        size=max((text.size for text in texts if text.size), default=None),
    )


def _follows(line: _Text, before: _Text) -> bool:
    """Return whether a line carries on a title from the line before it.

    It lies within ``_LINE_SPACING`` times the taller line's height below, or
    ``_SIZE_SPACING`` times its font size, if known, as a drawing's boxes run
    tight around the glyphs, and aligned with it.
    """
    height = max(before.top - before.bottom, line.top - line.bottom)
    size = max(before.size or 0, line.size or 0)
    spacing = max(_LINE_SPACING * height, _SIZE_SPACING * size)
    return before.y - line.y <= spacing and (
        before.left <= line.x <= before.right or line.left <= before.x <= line.right
    )


def _score(texts: Sequence[_Text]) -> float:
    """Return how sure OCR is of texts, such as the lines of a title, on average."""
    return float(np.mean([text.score for text in texts]))


def _title(lines: Sequence[_Text]) -> str | None:
    """Return the lines of a title as one line, or None if there are none."""
    return " ".join(line.text for line in lines) or None
