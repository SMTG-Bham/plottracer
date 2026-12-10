"""Read plots from PDF files exactly, from their vector drawing."""

import ctypes
import functools
import io
import itertools
import math
import os
import re
import warnings
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from . import legends, pdf_figures
from .axes import (
    _AXIS_REACH,
    _LINE_COVER,
    _RIGHT_REACH,
    _SNAP_REACH,
    Axes,
    _beside,
    _beyond,
    _dated,
    _decimal_comma,
    _factor,
    _in_line,
    _lines,
    _lowest_row,
    _marking,
    _normal,
    _NoTicksError,
    _number,
    _reading,
    _right_column,
    _right_of,
    _right_scale,
    _scales,
    _scaling,
    _Text,
    _title,
    _transposed,
    _unit_title,
    _with_decimal_points,
    _without_second_lines,
    _x_title,
    _y_column,
    _YAxis,
    categorised,
    with_dates,
)
from .calibration import Calibration, Point
from .digitize import (
    _MATCH_DISTANCE,
    AXIS_MARGIN,
    Colour,
    Image,
    Series,
    Style,
    _bar_series,
    _Box,
    _curve_colours,
    ink_mask,
    remove_grid,
    trace_curves,
)
from .errorbars import ErrorBars
from .masks import painted
from .panels import _LINED_UP, _boxes, _in_order, _parts
from .panels import _written as _digits

type Box = pdf_figures.Box

"""A rectangle's left, bottom, right and top edges, in points."""

PREVIEW_SCALE = 2
"""Pixels per point in a page drawn as an image, as for a preview."""

_MIN_SAMPLE, _MAX_SAMPLE = 3, 60  # legend sample length in points
_FLAT = 1e-3  # a line whose ends are this many points apart across it is straight
_AXIS_SEGMENTS = 3  # a path of this many horizontal and vertical lines is axes
_TURNED = 1  # characters turned this many degrees apart or more are on separate lines
_ACROSS = 45  # legend labels are written within this many degrees of across
_MINUS_FLAT = 0.25  # a minus sign drawn as a shape is at most this tall for its width
_MINUS_GAP = 0.6  # ems at most between a minus sign drawn as a shape and its number
# A power whose raised minus sign is drawn as a shape, leaving a gap, as 10 ⁵
_POWER_GAP = re.compile(r"(\d+) ([\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+)")
_GAP = 0.6  # characters this many font sizes apart or more are in separate texts
_SPACE = 0.2  # characters this many font sizes apart or more have a space between
_BASELINE = 0.6  # characters this many font sizes above or below a line are not on it
_SMALL = 0.85  # characters this fraction of a line's font size or less, and
_RISE = 0.15  # this many font sizes above or below it, are superscripts or subscripts
_MARK_REACH = 0.1  # a tick mark reaches to within this many label heights of its axis
_CENTRED = 0.5  # labels this many label heights or less from their marks centre on them
_SLACK = 0.01  # a point this many points beyond the axes or a clip lies on them
_MARKER_SIZE = 36  # a marker is at most this many points across
_SAME_SHAPE = 0.01  # outlines whose points lie this many points apart are the same
_LABEL_REACH = 4  # a legend's label lies within this many of its heights of its key
_KEY_REACH = 10  # a key lies within this many points of the marker it picks
_DOT = 2  # a dash at most this many line widths long is a dot
_CHAIN = 3  # a line carries on one ending this many times the longer's length away,
_BEND = 30  # turning by this many degrees or less from the ends of both
_ON_BAR = 0.01  # a point this many points or less from a straight line lies on it
_CROSSINGS = 1 << 20  # where lines cross edges is found this many pairs at a time
_WHITE: Colour = (255, 255, 255)
_SUPERSCRIPTS = str.maketrans(
    "0123456789+-\u2212=()ni",
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
    "\u207a\u207b\u207b\u207c\u207d\u207e\u207f\u2071",
)
_SUBSCRIPTS = str.maketrans(
    "0123456789+-\u2212=()aehklmnopstx",
    "\u2080\u2081\u2082\u2083\u2084\u2085\u2086\u2087\u2088\u2089"
    "\u208a\u208b\u208b\u208c\u208d\u208e"
    "\u2090\u2091\u2095\u2096\u2097\u2098\u2099\u2092\u209a\u209b\u209c\u2093",
)


@dataclass(frozen=True, slots=True)
class _Path:
    """A path drawn on a page, in points from the bottom-left corner of the page.

    ``subpaths`` holds the points that each subpath passes through, without
    the control points of its curved pieces, and ``closed`` whether each is
    closed. ``segments`` holds the ends of each straight piece, as rows of x
    and y at one end and x and y at the other. ``stroke`` and ``fill`` are
    the colours of the path's outline and inside, or None if it has none,
    and ``clip`` is the box beyond which it is hidden. ``anchor`` is where
    the origin of the form that holds the path lies, or None if the page
    holds it; a form drawn as a marker is placed with its origin at the
    point it marks. ``width`` is the width of its outline, and ``dashes``
    the lengths of the dashes and gaps that it is stroked with, in turn from
    a dash, both in points on the page; a solid line has no dashes.
    """

    subpaths: tuple[npt.NDArray[np.float64], ...]
    closed: tuple[bool, ...]
    segments: npt.NDArray[np.float64]
    stroke: Colour | None
    fill: Colour | None
    clip: Box
    anchor: Point | None
    width: float = 1
    dashes: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class _Marker:
    """A marker drawn on a page, in points from the bottom-left corner of the page.

    ``centre`` is the point it marks, and ``outline`` the points its paths
    pass through, and the middles of their straight pieces, less the middle
    of their box, the same for markers of one shape wherever they lie.
    ``stroke``, ``fill`` and ``clip`` are those of its paths, as ``_Path``
    gives them.
    """

    centre: Point
    outline: npt.NDArray[np.float64]
    stroke: Colour | None
    fill: Colour | None
    clip: Box

    @property
    def colour(self) -> Colour:
        """Return the colour that tells its series apart.

        That is its fill, or its outline's colour if it has no fill or a
        white one, as open markers have.
        """
        shown = [c for c in (self.fill, self.stroke) if c is not None and c != _WHITE]
        return shown[0] if shown else _WHITE


@dataclass(frozen=True, slots=True)
class _Picture:
    """An image drawn on a page, on white, the box it fills, and its clip, in points."""

    image: Image
    box: Box
    clip: Box


@dataclass(frozen=True, slots=True)
class Drawing:
    """What is drawn on a page of a PDF, as ``load_pdf`` reads it.

    Positions on the page are in points, 72 to the inch, from the bottom-left
    corner of the page, as PDF files give them.

    Attributes:
        path: The source file.
        page: The number of the page, from 1.
        box: The left, bottom, right and top edges of the part of the page
            read, such as one figure on it.
        texts: The lines of text on the page, for plottracer's own use.
        paths: The paths drawn on the page, for plottracer's own use.
        pictures: The images drawn on the page, for plottracer's own use.
    """

    path: str
    page: int
    box: Box
    texts: tuple[_Text, ...] = field(repr=False)
    paths: tuple[_Path, ...] = field(repr=False)
    pictures: tuple[_Picture, ...] = field(repr=False)
    masks: tuple[Box, ...] = ()
    # Converted PostScript needs its PDF again when a preview is rendered.
    pdf_bytes: bytes | None = field(default=None, repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class _Char:
    """A character on a page, in points from the bottom-left corner.

    ``box`` runs along the text over the character's advance, the space it
    takes, and across the text over its ink. ``advance`` is how far along the
    text the next character starts, or None if the text is slanted, so that
    the box cannot show it. ``angle`` is the angle in degrees, anticlockwise
    from across, at which the text runs, ``size`` its font size, and
    ``colour`` the colour it is filled in, or None if not known.
    """

    text: str
    box: Box
    origin: Point
    size: float
    angle: float
    advance: float | None
    colour: Colour | None = None


@dataclass(frozen=True, slots=True)
class _Series:
    """A curve in a plot: its colour, its points, and its length, in points.

    ``style`` and ``width`` are those of ``Series``.
    """

    colour: Colour
    points: npt.NDArray[np.float64]
    length: float
    style: Style = "solid"
    width: float = 0

    def public(self) -> Series:
        """Return the curve as a ``Series``."""
        return Series(self.colour, self.style, self.width, self.points)


@dataclass(frozen=True, slots=True)
class _Chain:
    """Paths stroked in one style that draw one line, as ``find_pdf_series`` joins them.

    ``paths`` holds their indices among the paths of a page, in the order
    they are drawn, ``colour`` and ``width`` are the colour and width of
    their outlines, and ``pattern`` the dashes they are drawn with, as
    ``_pattern`` gives them.
    """

    colour: Colour
    width: float
    pattern: tuple[float, ...]
    paths: list[int]


@functools.cache
def _pdfium() -> Any:
    """Return the PDF library, pypdfium2, which the ``pdf`` extra installs."""
    try:
        # Imported here, as it is an optional dependency.
        import pypdfium2  # noqa: PLC0415
        import pypdfium2.raw  # noqa: PLC0415
    except ModuleNotFoundError as error:
        msg = "reading PDF files needs the pdf extra: pip install 'plottracer[pdf]'"
        raise ModuleNotFoundError(msg) from error
    return pypdfium2


def load_pdf(
    path: str | os.PathLike[str],
    page: int = 1,
    box: Box | None = None,
    *,
    figure: str | None = None,
) -> Drawing:
    """Read what is drawn on a page of a PDF: its text, paths and images.

    Text is read character by character, and characters next to one another
    along a line, less than ``_GAP`` font sizes apart, make a text, with a
    space where they lie ``_SPACE`` font sizes apart or more. Characters at
    most ``_SMALL`` the size of the line's largest, and ``_RISE`` of its size
    or more above or below it, are written as superscripts or subscripts, so
    that 10 with a small 2 raised beside it reads as 10 squared. Paths are
    read with the points they pass through, leaving out the control points
    of curved pieces, and images on white, with any transparency, as they
    are shown.

    A page that viewers turn, as its ``/Rotate`` entry says, such as a
    landscape figure drawn sideways on portrait paper, is read as they show
    it, turned as ``_upright`` turns it, so positions are measured from the
    bottom-left corner of the page as shown.

    The PDF is read with pypdfium2, which the ``pdf`` extra installs.

    Args:
        path: The PDF file.
        page: The number of the page to read, from 1.
        box: The left, bottom, right and top edges of the part of the page
            to read, in points from its bottom-left corner, such as one figure
            on it. Text whose middle lies outside it is left out, and so are
            paths and images wholly outside it; the rest is hidden beyond it,
            as though clipped. Defaults to the whole page.
        figure: Label of a captioned figure, such as 2 or S1, to select by
            its caption instead of measuring a box. When several figures
            are found, give a label or a box to choose between them.

    Returns:
        What is drawn on the page, within the box.

    Raises:
        ModuleNotFoundError: If the ``pdf`` extra is not installed.
        ValueError: If the file cannot be read as a PDF, has no such page, or
            the box lies off the page.
    """
    return _load_pdf(os.fspath(path), page, box, figure)


def _load_pdf(
    path: str,
    page: int,
    box: Box | None,
    figure: str | None,
    content: bytes | None = None,
) -> Drawing:
    """Read a PDF on disk or the PDF produced by converting the named source."""
    pdfium = _pdfium()
    try:
        document = pdfium.PdfDocument(path if content is None else content)
    except pdfium.PdfiumError as error:
        msg = f"cannot read PDF {os.fspath(path)!r}: {error}"
        raise ValueError(msg) from None
    if not 1 <= page <= len(document):
        msg = f"{os.fspath(path)!r} has no page {page}, only {len(document)}"
        raise ValueError(msg)
    sheet = document[page - 1]
    if sheet.get_rotation():
        content = _upright(document, sheet)
        sheet = pdfium.PdfDocument(content)[page - 1]
    bounds = _edges(sheet.get_bbox())
    texts = _texts(sheet)
    if box is None:
        box = pdf_figures.select_figure(texts, _graphics(sheet), bounds, page, figure)
    elif figure is not None:
        msg = "choose --box or --figure"
        raise ValueError(msg)
    area = bounds if box is None else _overlap(bounds, box)
    if area is None:
        msg = f"the box {_written(box)} lies off the page, {_written(bounds)}"
        raise ValueError(msg)
    texts = [text for text in texts if _holds(area, (text.x, text.y))]
    paths: list[_Path] = []
    pictures: list[_Picture] = []
    for drawn, matrix, clip, anchor in _objects(sheet, area):
        if drawn.type == pdfium.raw.FPDF_PAGEOBJ_PATH:
            paths += _path(drawn.raw, matrix, clip, anchor)
        elif drawn.type == pdfium.raw.FPDF_PAGEOBJ_IMAGE:
            pictures += _picture(drawn, matrix, clip)
    texts = _signed(texts, paths)
    return Drawing(
        path, page, area, tuple(texts), tuple(paths), tuple(pictures), pdf_bytes=content
    )


def _signed(texts: Sequence[_Text], paths: Sequence[_Path]) -> list[_Text]:
    """Return texts with the minus signs that are drawn as shapes in or before them.

    matplotlib 3.10 and older draw a minus sign as a form, a shape called by
    name, rather than as text, so the text read has no sign. Such a minus is
    a filled shape in a form, no taller than ``_MINUS_FLAT`` times its width,
    nor wider than an em, as ``_minus_bars`` finds them. One between two
    texts on a line, within ``_MINUS_GAP`` ems of each, as in a title such
    as time - offset, joins them. One that ends within ``_MINUS_GAP`` ems of
    the start of a text that starts with a digit, level with its middle,
    gives it a minus sign. One in the gap before the raised digits of a
    power, such as 10 ⁵, above its middle, is a raised minus, as in 10⁻⁵.
    """
    signed = list(texts)
    bars = []
    for bar in _minus_bars(paths):
        first = next((t for t in signed if _by_bar(t, bar, before=True)), None)
        then = next((t for t in signed if _by_bar(t, bar, before=False)), None)
        if first is None or then is None:
            bars.append(bar)
            continue
        joined = replace(
            first,
            text=f"{first.text} \u2212 {then.text}",
            right=then.right,
            bottom=min(first.bottom, then.bottom),
            top=max(first.top, then.top),
        )
        signed[signed.index(first)] = joined
        signed.remove(then)
    for index, text in enumerate(signed):
        em = text.size or text.top - text.bottom
        raised = _POWER_GAP.fullmatch(text.text)
        for left, right, middle in bars:
            if (
                text.text[:1].isdigit()
                and right - left <= em
                and 0 <= text.left - right <= _MINUS_GAP * em
                and text.bottom < middle < text.top
            ):
                signed[index] = replace(text, text="\u2212" + text.text, left=left)
                break
            if (
                raised
                and text.left < left < right < text.right
                and (text.bottom + text.top) / 2 < middle < text.top
            ):
                signed[index] = replace(text, text=f"{raised[1]}\u207b{raised[2]}")
                break
    return signed


def _minus_bars(paths: Sequence[_Path]) -> list[tuple[float, float, float]]:
    """Return the left, right and middle height of minus signs drawn as forms."""
    bars = []
    for drawn in paths:
        if drawn.anchor is None or drawn.fill is None or drawn.stroke is not None:
            continue
        points = np.vstack(drawn.subpaths)
        (left, bottom), (right, top) = points.min(axis=0), points.max(axis=0)
        if top - bottom <= _MINUS_FLAT * (right - left):
            bars.append((float(left), float(right), float((bottom + top) / 2)))
    return bars


def _by_bar(text: _Text, bar: tuple[float, float, float], *, before: bool) -> bool:
    """Return whether a text across ends just before a minus bar, or starts just after.

    That is within ``_MINUS_GAP`` ems of it, level with the text's middle,
    and the bar no wider than an em.
    """
    left, right, middle = bar
    em = text.size or text.top - text.bottom
    gap = left - text.right if before else text.left - right
    return (
        text.slant == 0
        and right - left <= em
        and 0 <= gap <= _MINUS_GAP * em
        and text.bottom < middle < text.top
    )


def _upright(document: Any, sheet: Any) -> bytes:
    """Return a PDF document with a page turned as viewers turn it, unturned.

    Viewers turn a page clockwise by its rotation. Its content is turned so
    instead, about its box, which is turned too, with its bottom-left corner
    at 0, 0, and its rotation set to 0, so that what is read, and what a
    preview draws, lies where the page shows it.
    """
    left, bottom, right, top = sheet.get_bbox()
    width, height = right - left, top - bottom
    a, b, c, d, e, f, size = {
        90: (0, -1, 1, 0, -bottom, left + width, (height, width)),
        180: (-1, 0, 0, -1, left + width, bottom + height, (width, height)),
        270: (0, 1, -1, 0, bottom + height, -left, (height, width)),
    }[sheet.get_rotation()]
    raw = _pdfium().raw
    turn = raw.FS_MATRIX(a, b, c, d, e, f)
    raw.FPDFPage_TransFormWithClip(sheet.raw, ctypes.byref(turn), None)
    sheet.set_mediabox(0, 0, *size)
    sheet.set_cropbox(0, 0, *size)
    sheet.set_rotation(0)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _graphics(sheet: Any) -> Iterator[pdf_figures.Graphic]:
    """Yield top-level forms, images and paths with their page-space bounds."""
    raw = _pdfium().raw
    kinds = (raw.FPDF_PAGEOBJ_FORM, raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_PATH)
    for obj in sheet.get_objects(filter=kinds, max_depth=1):
        yield pdf_figures.Graphic(
            _edges(obj.get_bounds()), obj.type != raw.FPDF_PAGEOBJ_PATH
        )


MAX_RENDER_PIXELS = 10**8
"""The most pixels a page may be drawn with, about 300 MB, as a poster of A0
is drawn at two pixels to the point with a third of them."""


def check_render_size(box: Box, scale: float) -> None:
    """Refuse to draw a box that would take more than ``MAX_RENDER_PIXELS``.

    Raises:
        ValueError: If the box is not finite, or too large to draw at
            ``scale`` pixels to the point, naming its size and ``--box``.
    """
    width, height = (box[2] - box[0]) * scale, (box[3] - box[1]) * scale
    if math.isfinite(width * height) and width * height <= MAX_RENDER_PIXELS:
        return
    msg = (
        f"the page read is {box[2] - box[0]:g} by {box[3] - box[1]:g} points, "
        f"too large to draw at {scale:g} pixels to the point; "
        "read a part of it with --box"
    )
    raise ValueError(msg)


def render_pdf(drawing: Drawing, scale: float = PREVIEW_SCALE) -> Image:
    """Draw the part of a page that was read as an image, as for a preview.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        scale: Pixels per point.

    Returns:
        A ``(height, width, 3)`` ``uint8`` array of red, green and blue
        levels, whose bottom-left corner is that of the drawing's box.

    Raises:
        ValueError: If the image would have more than ``MAX_RENDER_PIXELS``.
    """
    check_render_size(drawing.box, scale)
    source = drawing.path if drawing.pdf_bytes is None else drawing.pdf_bytes
    sheet = _pdfium().PdfDocument(source)[drawing.page - 1]
    left, bottom, right, top = _edges(sheet.get_bbox())
    edges = drawing.box
    crop = (edges[0] - left, edges[1] - bottom, right - edges[2], top - edges[3])
    bitmap = sheet.render(scale=scale, crop=crop, rev_byteorder=True)
    return np.array(bitmap.to_numpy()[..., :3], dtype=np.uint8)


def remove_pdf_grid(drawing: Drawing) -> Drawing:
    """Paint over long horizontal and vertical lines in the images on a page.

    Grid lines drawn as paths are left out of the curves anyway. Those in
    images are painted over as ``remove_grid`` paints them over.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.

    Returns:
        The drawing with grid lines painted over in its images.
    """
    pictures = tuple(
        replace(picture, image=remove_grid(picture.image))
        for picture in drawing.pictures
    )
    return replace(drawing, pictures=pictures)


def read_pdf_axes(drawing: Drawing) -> Axes:
    """Read the ticks and titles of a plot's axes from the text and lines on a page.

    The tick labels are found and read as ``read_axes`` finds and reads them
    in an image, but from the text that the PDF holds, so they need no OCR,
    and superscripts are known from the sizes and heights of the characters.
    The x-axis line is the lowest straight horizontal line above the x-axis
    tick labels that runs along ``_LINE_COVER`` of their span, and the y-axis
    line the leftmost vertical line right of the y-axis tick labels that runs
    along theirs. Without one, its place is taken to be just beyond the tick
    labels and their tick marks, as in an image.

    The ticks lie at the tick marks, which are straight lines across an axis
    that reach to within ``_MARK_REACH`` label heights of it, such as grid
    lines, so they are exact. Each label is aligned with its tick by its
    middle, or, if the ends at one side of the labels lie nearer the marks,
    as those of rotated labels do, by that end, and its tick is the mark
    nearest that point, within ``_SNAP_REACH`` of the tick spacing; a label
    without a mark that near keeps its tick at its middle.

    The titles are found as ``read_axes`` finds them, from the text beyond
    the tick labels. A y-axis title written upwards or downwards is read
    along its lines, as written. Tick labels that are dates, such as 2020-03
    or Mar 2020, are read as days from 1970, as ``_dated`` reads them, at
    any steps, as months differ in length. Without a row of numbers for the
    x-axis, a row of words below the plot is read as categories, as
    ``categorised`` reads them.

    A second y-axis, on the right, with other values than the left's, is
    read as axes of its own, as ``_right_axes`` reads it. If the only column
    of y-axis tick labels lies right of the plot, the y-axis is read there,
    as ``_read_right`` reads it. The colour that
    marks each y-axis, if any, is that of most of its tick labels, or else
    of its title, or else of its axis line, as the file gives them.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.

    Returns:
        The axes, with a calibration fitted to their ticks, whose positions
        are in points from the bottom-left corner of the page.

    Raises:
        ValueError: If an axis has too few tick labels in line, the x-axis
            has them above the plot, or text where its offset would be does
            not read as one.
    """
    texts, days = _dated(drawing.texts)
    axes = categorised(lambda chosen: _read_pdf_axes(drawing, chosen), texts)
    return with_dates(axes, days)


def _read_pdf_axes(drawing: Drawing, texts: list[_Text]) -> Axes:
    """Read a plot's axes from the texts on a page, as ``read_pdf_axes`` does."""
    if _decimal_comma(texts):
        texts = [_with_decimal_points(text) for text in texts]
    numbers = [text for text in texts if _number(_reading(text))]
    x_row = _lowest_row(numbers)
    above = [text for text in numbers if text.y > max(t.top for t in x_row)]
    y_column = _y_column(numbers, above, x_row)
    height = float(np.median([text.top - text.bottom for text in y_column]))
    x_read = _in_line(x_row, lambda t: t.x, "x", None, height)
    y_read = _in_line(y_column, lambda t: t.y, "y", None, height)
    if _right_of(y_column, x_row):
        return _read_right(drawing, texts, x_read, y_read, height)
    (x_labels, x_values, x_log), (y_labels, y_values, y_log) = x_read, y_read

    lines = np.vstack(
        [np.empty((0, 4)), *(path.segments for path in drawing.paths if path.stroke)]
    )
    across = lines[:, [1, 0, 3, 2]]  # x and y swapped, so the y-axis runs along x
    x_axis = _axis_line(lines, [(t.x, t.top) for t in x_labels])
    y_axis = _axis_line(across, [(t.y, t.right) for t in y_labels])
    origin = (
        y_axis[0]
        if y_axis
        else _beyond([t.right for t in y_labels], x_labels[0].x, height),
        x_axis[0]
        if x_axis
        else _beyond([t.top for t in x_labels], y_labels[0].y, height),
    )
    x_ends = [
        [t.x for t in x_labels],
        [t.left for t in x_labels],
        [t.right for t in x_labels],
    ]
    y_ends = [
        [t.y for t in y_labels],
        [t.bottom for t in y_labels],
        [t.top for t in y_labels],
    ]
    x_positions = _ticks(lines, origin[1], x_ends, height)
    y_positions = _ticks(across, origin[0], y_ends, height)

    every = _without_second_lines(
        [text for text in texts if text not in {*x_labels, *y_labels}], x_labels
    )
    (x_scale, x_offset), (y_scale, y_offset) = _scales(
        every, origin, x_labels, y_labels
    )
    words = [word for word in every if not _scaling(word)]
    end = x_axis[2] if x_axis else max(t.right for t in x_labels)
    top = y_axis[2] if y_axis else max(t.top for t in y_labels)
    x_span = (origin[0], max(end, x_labels[-1].right))
    y_span = (origin[1], max(top, y_labels[-1].top))
    x_title, x_factor = _factor(
        _x_title(words, x_labels, x_span) or _unit_title(x_labels, "x")
    )
    y_title, y_factor = _factor(
        _y_title(words, y_labels, y_span) or _unit_title(y_labels, "y")
    )
    x_ticks = tuple(
        (float(position), (value * x_scale + x_offset) * x_factor)
        for position, value in zip(x_positions, x_values, strict=True)
    )
    y_ticks = tuple(
        (float(position), (value * y_scale + y_offset) * y_factor)
        for position, value in zip(y_positions, y_values, strict=True)
    )
    calibration = Calibration.from_ticks(
        x_ticks, y_ticks, origin, x_log=x_log, y_log=y_log
    )
    axes = Axes(
        calibration,
        x_ticks,
        y_ticks,
        x_title,
        y_title,
        x_offset * x_factor,
        y_offset * y_factor,
        y_colour=_marking(
            _text_colour(y_labels),
            _text_colour(_beside(words, y_labels, y_span)),
            _line_colour(drawing, origin[0], y_labels),
        ),
    )
    reach = end + _RIGHT_REACH * height if x_axis else math.inf
    right = _right_column(numbers, (end, reach), calibration, None, height)
    if right is None:
        return axes
    others = [word for word in every if word not in right[0]]
    return replace(axes, right=_right_axes(drawing, right, others, axes, height))


def _right_axes(
    drawing: Drawing,
    column: tuple[list[_Text], list[float], bool],
    words: Sequence[_Text],
    axes: Axes,
    height: float,
) -> Axes:
    """Return the second y-axis of a plot on a page, on the right, as axes of its own.

    Its tick labels, their values and whether it is logarithmic are
    ``column``, as ``_right_column`` finds them, and its other texts are
    among ``words``; it is read as ``_right_y`` reads it, ``height`` being
    the usual height of a label. It shares the x-axis of ``axes``, and its
    origin lies where its line meets the x-axis.
    """
    bottom = axes.calibration.origin[1]
    frame = (axes.x_ticks[-1][0], bottom)
    right = _right_y(drawing, column, words, frame, height)
    calibration = Calibration.from_ticks(
        axes.x_ticks,
        right.ticks,
        (right.line, bottom),
        x_log=axes.calibration.x_log,
        y_log=column[2],
    )
    return Axes(
        calibration,
        axes.x_ticks,
        right.ticks,
        axes.x_title,
        right.title or _unit_title(column[0], "y2"),
        axes.x_offset,
        right.offset,
        y_colour=right.colour,
    )


def _right_y(
    drawing: Drawing,
    column: tuple[list[_Text], list[float], bool],
    words: Sequence[_Text],
    frame: Point,
    height: float,
) -> _YAxis:
    """Read a y-axis on the right of a plot on a page.

    Its tick labels, their values and whether it is logarithmic are
    ``column``, and its other texts are among ``words``. ``frame`` holds
    the position of the last x-axis tick and the height of the x-axis, and
    ``height`` is the usual height of a label. It is read as the left
    y-axis is, but on the far side of its labels: its line is the rightmost
    vertical line left of them that runs along their span, as far as just
    short of the last x-axis tick, or else lies just beyond them; its ticks
    lie at the tick marks that reach to within ``_MARK_REACH`` label heights
    of the line; its scale factor or offset is the one ``_right_scale``
    finds; and its title is the text right of its labels, as ``_y_title``
    reads it. Its colour is found as the left y-axis's is.
    """
    labels, values, _ = column
    last, bottom = frame
    lines = np.vstack(
        [np.empty((0, 4)), *(path.segments for path in drawing.paths if path.stroke)]
    )
    # x and y swapped, and x turned about, so the axis runs along x, as the
    # left y-axis does once swapped, with its labels above it.
    mirrored = lines[:, [1, 0, 3, 2]] * np.array([1, -1, 1, -1])
    # Its line lies beyond the last x-axis tick, so the left one is not it.
    beyond = np.maximum(lines[:, 0], lines[:, 2]) >= last - _AXIS_REACH
    found = _axis_line(mirrored[beyond], [(t.y, -t.left) for t in labels])
    if found is None:
        line = -_beyond([-label.left for label in labels], -last, height)
    else:
        line = -found[0]
    anchors = [
        [t.y for t in labels],
        [t.bottom for t in labels],
        [t.top for t in labels],
    ]
    positions = _ticks(mirrored, -line, anchors, height)
    scale, offset = _right_scale(words, labels, line)
    words = [word for word in words if not _scaling(word)]
    top = max(found[2], labels[-1].top) if found else labels[-1].top
    span = (bottom, top)
    title, factor = _factor(_y_title(words, labels, span, right=True))
    ticks = tuple(
        (float(position), (value * scale + offset) * factor)
        for position, value in zip(positions, values, strict=True)
    )
    colour = _marking(
        _text_colour(labels),
        _text_colour(_beside(words, labels, span, right=True)),
        _line_colour(drawing, line, labels),
    )
    return _YAxis(line, ticks, title, offset * factor, colour)


def _read_right(
    drawing: Drawing,
    texts: Sequence[_Text],
    x_read: tuple[list[_Text], list[float], bool],
    y_read: tuple[list[_Text], list[float], bool],
    height: float,
) -> Axes:
    """Read the axes of a plot on a page whose y-axis tick labels lie right of it.

    The x-axis's tick labels, their values and whether it is logarithmic
    are ``x_read``, the y-axis's ``y_read``, and ``height`` is the usual
    height of a label. The x-axis is read as ``read_pdf_axes`` reads it,
    and the y-axis as ``_right_y`` reads a second y-axis. As the y-axis line
    lies on the right, the plot starts where the x-axis line starts, on the
    left, or, without one, half a tick spacing before the first x-axis tick,
    and the axes' origin lies there. The y-axis tick labels must start
    beyond the right end of the x-axis line, and within ``_RIGHT_REACH``
    label heights of it, as ``_right_column`` finds a second y-axis's: a
    colour bar's lie further out, beyond the bar.

    Raises:
        _NoTicksError: If the labels do not lie there, so are no y-axis's.
    """
    x_labels, x_values, x_log = x_read
    y_labels = y_read[0]
    lines = np.vstack(
        [np.empty((0, 4)), *(path.segments for path in drawing.paths if path.stroke)]
    )
    x_axis = _axis_line(lines, [(t.x, t.top) for t in x_labels])
    if x_axis is None:
        spacing = float(np.median(np.diff([t.x for t in x_labels])))
        bottom = _beyond([t.top for t in x_labels], y_labels[0].y, height)
        origin = (x_labels[0].x - spacing / 2, bottom)
        end, reach = max(t.right for t in x_labels), math.inf
    else:
        origin = (x_axis[1], x_axis[0])
        end, reach = x_axis[2], x_axis[2] + _RIGHT_REACH * height
    if not end < min(label.left for label in y_labels) <= reach:
        raise _NoTicksError("y")
    x_ends = [
        [t.x for t in x_labels],
        [t.left for t in x_labels],
        [t.right for t in x_labels],
    ]
    x_positions = _ticks(lines, origin[1], x_ends, height)
    every = _without_second_lines(
        [text for text in texts if text not in {*x_labels, *y_labels}], x_labels
    )
    (x_scale, x_offset), _ = _scales(every, origin, x_labels, y_labels)
    frame = (float(x_positions[-1]), origin[1])
    right = _right_y(drawing, y_read, every, frame, height)
    words = [word for word in every if not _scaling(word)]
    x_span = (origin[0], max(end, x_labels[-1].right))
    x_title, x_factor = _factor(
        _x_title(words, x_labels, x_span) or _unit_title(x_labels, "x")
    )
    x_ticks = tuple(
        (float(position), (value * x_scale + x_offset) * x_factor)
        for position, value in zip(x_positions, x_values, strict=True)
    )
    return Axes(
        Calibration.from_ticks(
            x_ticks, right.ticks, origin, x_log=x_log, y_log=y_read[2]
        ),
        x_ticks,
        right.ticks,
        x_title,
        right.title or _unit_title(y_read[0], "y"),
        x_offset * x_factor,
        right.offset,
        y_colour=right.colour,
    )


def _text_colour(texts: Sequence[_Text]) -> Colour | None:
    """Return the colour that most of some texts are drawn in, or None if none."""
    colours = Counter(text.colour for text in texts if text.colour is not None)
    return colours.most_common(1)[0][0] if colours else None


def _line_colour(drawing: Drawing, x: float, labels: Sequence[_Text]) -> Colour | None:
    """Return the colour of the y-axis line at ``x``, as drawn last, if any.

    The line is a straight vertical piece of a stroked path that runs along
    ``_LINE_COVER`` of the span of the axis's tick labels; of several drawn
    over one another, as those of matplotlib's twin axes are, the one drawn
    last shows.
    """
    first, last = labels[0].y, labels[-1].y
    stroked = [path for path in drawing.paths if path.stroke is not None]
    lines = np.vstack([np.empty((0, 4)), *(path.segments for path in stroked)])
    owners = np.repeat(np.arange(len(stroked)), [len(p.segments) for p in stroked])
    low = np.minimum(lines[:, 1], lines[:, 3])
    high = np.maximum(lines[:, 1], lines[:, 3])
    found = owners[
        (np.abs(lines[:, 0] - x) <= _FLAT)
        & (np.abs(lines[:, 2] - x) <= _FLAT)
        & (
            np.minimum(high, last) - np.maximum(low, first)
            >= _LINE_COVER * (last - first)
        )
    ]
    return stroked[found.max()].stroke if len(found) else None


def find_pdf_colours(
    drawing: Drawing, count: int = 1, origin: Point = (0, 0)
) -> list[Colour]:
    """Find the colours of the curves in a plot on a page of a PDF.

    The curves, and series of markers, are told apart by colour; see
    ``trace_pdf_curves`` for which paths, markers and images make them.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        count: How many curves to find.
        origin: Position where the axes cross, in points.

    Returns:
        The colours of the ``count`` longest curves, longest first, by the
        length of the lines through their points.

    Raises:
        ValueError: If there are fewer than ``count`` curves.
    """
    series = _colour_series(drawing, origin)
    if len(series) < count:
        msg = f"found only {len(series)} of {count} curves"
        raise ValueError(msg if series else "no curve found")
    return [curve.colour for curve in series[:count]]


def trace_pdf_curves(
    drawing: Drawing, colours: Sequence[Colour], origin: Point = (0, 0)
) -> list[npt.NDArray[np.float64]]:
    """Find the curves of the given colours in a plot on a page of a PDF.

    The curve of a colour is the points that the paths stroked in it, and
    not filled, pass through, in the order they are drawn, without the
    control points of curved pieces. A subpath whose points all lie along
    one straight horizontal or vertical line, such as an axis line, a tick
    mark, a grid line or the line in a legend's key, is left out, and so is
    a closed one, such as a frame. Points left of or below the axes, or
    hidden by a clip, as those beyond the limits of the axes are, are left
    out too. Curves drawn in images, as plots of many points often are, are
    traced as ``trace_curves`` traces them, from where the axes cross, if
    they cross the image, and placed on the page where the image is shown.

    A colour drawn as markers, as in a scatter plot or a line with markers,
    gives the points that its markers mark instead, in the order they are
    drawn, and its lines are left out, as a line through markers passes
    through the same points. A marker is a shape at most ``_MARKER_SIZE``
    points across, other than a straight horizontal or vertical line, such
    as the cap of an error bar, drawn at least twice; nor is an arrowhead
    lying wholly beyond one end of a straight line whose other end lies at a
    marker, as one-sided error bars have. A form holding it, as
    matplotlib draws markers, marks the point where the form's origin lies,
    if within the shape; otherwise the shape must be filled or closed, as a
    piece of a curve is not, and marks the middle of its box. Paths drawn
    one after another that mark the same point, such as the inside and the
    outline of a marker drawn apart, make one marker. Its colour is its
    fill, or its outline's colour if it has no fill or a white one, as open
    markers have. Markers in a legend are left out; see
    ``find_pdf_markers``.

    Each colour picks the curve whose colour is nearest, up to 96 levels
    away.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        colours: The colour of each curve, such as ``find_pdf_colours``
            returns.
        origin: Position where the axes cross, in points.

    Returns:
        One ``(n, 2)`` array per colour, of the ``(x, y)`` positions in points
        of the points the curve passes through, or that the markers mark.
        Those of curves traced in images are those of pixel centres, sorted
        by x, then y.

    Raises:
        ValueError: If no curve has one of the colours, or two of them match
            the same curve.
    """
    series = _colour_series(drawing, origin)
    indices = _matched([curve.colour for curve in series], colours)
    return [series[index].points for index in indices]


def find_pdf_series(drawing: Drawing, origin: Point = (0, 0)) -> list[Series]:
    """Find every curve and series of markers in a plot on a page of a PDF.

    Curves are told apart by how they are drawn, as well as by colour: by
    the colour, width and dashes of the paths' outlines. Their style is
    solid without dashes, dotted if each dash is at most ``_DOT`` times the
    width long, as dots are, dashed if none is, and dashdot if some are.
    Paths drawn in one style make one curve where each carries on the last,
    starting where it ends, or as the dashes of a line drawn one by one do,
    at most ``_CHAIN`` times the longer one's length beyond its end, in a
    direction that turns by at most ``_BEND`` degrees from where each runs
    there; other paths, such as two solid black lines drawn apart, are
    curves of their own. Markers are told apart by their colours and shape,
    as ``find_pdf_markers`` tells them apart, and curves drawn in images by
    colour. A line in a colour drawn with markers, which ``trace_pdf_curves``
    leaves out, is a curve of its own, as a fit to the markers is, unless it
    passes through their centres alone, as a line through markers does, by
    ``_through``. See ``trace_pdf_curves`` for which paths, markers and
    images make the curves and series of markers.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        origin: Position where the axes cross, in points.

    Returns:
        Every curve and series of markers, longest first, by the length of
        the lines through their points, as ``trace_pdf_curves`` gives their
        points, but a line in a colour drawn with markers after them. The
        width of a curve is that of its outline, and of a series of markers
        the size of the largest, both in points.
    """
    return [curve.public() for curve in _series(drawing, origin)]


def trace_pdf_series(
    drawing: Drawing, colours: Sequence[Colour], origin: Point = (0, 0)
) -> list[list[Series]]:
    """Find the curves and series of markers of each colour in a plot on a PDF's page.

    They are told apart as ``find_pdf_series`` tells them apart, and each
    colour picks the series whose colour is nearest, as in
    ``trace_pdf_curves``.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        colours: The colours of the series.
        origin: Position where the axes cross, in points.

    Returns:
        For each colour, its curves and series of markers, longest first.

    Raises:
        ValueError: If no series has one of the colours, or two of them
            match the same series.
    """
    series = _series(drawing, origin)
    found = list(dict.fromkeys(curve.colour for curve in series))
    return [
        [curve.public() for curve in series if curve.colour == found[index]]
        for index in _matched(found, colours)
    ]


def find_pdf_area_colours(
    drawing: Drawing, count: int = 1, origin: Point = (0, 0)
) -> list[Colour]:
    """Find the colours that fill areas in a plot on a page of a PDF.

    They are the colours of the shapes that ``trace_pdf_areas`` and
    ``trace_pdf_bars`` find, as ``_fills`` finds them.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        count: How many colours to find.
        origin: Position where the axes cross, in points.

    Returns:
        The ``count`` colours whose shapes fill the most area, in all, most
        first.

    Raises:
        ValueError: If fewer than ``count`` colours fill areas.
    """
    colours = _fill_colours(_fills(drawing, origin))
    if len(colours) < count:
        msg = f"found only {len(colours)} of {count} colours that fill areas"
        raise ValueError(msg if colours else "no colour fills areas")
    return colours[:count]


def trace_pdf_areas(
    drawing: Drawing, colours: Sequence[Colour], origin: Point = (0, 0)
) -> list[Series]:
    """Trace the area that each of the given colours fills in a plot on a PDF's page.

    The area of a colour is the shapes that paths fill in it, as ``_fills``
    finds them, and gives a point at each corner of their outlines, within
    their clips, on its upper edge: the highest point where an upright line
    through the corner crosses them. It bounds the point below by the
    lowest, so a band gives its lower edge too, and a layer of a stack the
    upper edge of the layer below. The edges, straight between the corners,
    are exact. Each colour picks the colour filled nearest to it, up to 96
    levels away.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        colours: The colour of each area, such as ``find_pdf_area_colours``
            returns.
        origin: Position where the axes cross, in points.

    Returns:
        For each colour, a ``Series`` in the style ``"area"``, whose points
        lie on the area's upper edge, as ``(x, y)`` positions in points,
        sorted by x, and whose bounds are the lower and upper edges, with
        NaN for x.

    Raises:
        ValueError: If no colour filled has one of the colours, or two of
            them match the same one.
    """
    fills = _fills(drawing, origin)
    found = _fill_colours(fills)
    areas = []
    for index in _matched(found, colours):
        shapes = [
            (points, shown) for colour, points, shown in fills if colour == found[index]
        ]
        left = min(shown[0] for _, shown in shapes)
        right = max(shown[2] for _, shown in shapes)
        corners = np.vstack([points for points, _ in shapes])[:, 0]
        xs = np.unique(
            corners[(corners >= left - _SLACK) & (corners <= right + _SLACK)]
        )
        upper, lower = _crossings([points for points, _ in shapes], xs)
        bottom = min(shown[1] for _, shown in shapes)
        top = max(shown[3] for _, shown in shapes)
        upper, lower = np.clip(upper, bottom, top), np.clip(lower, bottom, top)
        nowhere = np.full((len(xs), 2), np.nan)
        areas.append(
            Series(
                found[index],
                "area",
                0,
                np.column_stack([xs, upper]),
                np.column_stack([lower, upper, nowhere]),
            )
        )
    return areas


def trace_pdf_bars(
    drawing: Drawing, colours: Sequence[Colour], origin: Point = (0, 0)
) -> list[Series]:
    """Find the bars drawn in each of the given colours in a plot on a PDF's page.

    The bars are the shapes that paths fill, as ``_fills`` finds them, that
    are rectangles with upright sides, within their clips, as ``_rectangle``
    finds them; they run up from the x-axis, or across from the y-axis, and
    each bar's value is its end away from their baseline, as
    ``trace_bars`` finds them in an image. Each colour picks the colour
    filled nearest to it, up to 96 levels away.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        colours: The colour of each series of bars, such as
            ``find_pdf_area_colours`` returns.
        origin: Position where the axes cross, in points.

    Returns:
        For each colour, a ``Series`` in the style ``"bars"``, as
        ``trace_bars`` returns it, in points.

    Raises:
        ValueError: If no colour filled has one of the colours, or two of
            them match the same one.
    """
    fills = _fills(drawing, origin)
    found = _fill_colours(fills)
    picked = [found[index] for index in _matched(found, colours)]
    boxes = [
        np.array(
            [
                box
                for colour, points, shown in fills
                if colour == wanted and (box := _rectangle(points, shown))
            ],
            dtype=np.float64,
        ).reshape(-1, 4)
        for wanted in picked
    ]
    return _bar_series(picked, boxes, _SLACK, origin)


def _fills(
    drawing: Drawing, origin: Point
) -> list[tuple[Colour, npt.NDArray[np.float64], Box]]:
    """Return the shapes filled in a plot on a page, with their colours and clips.

    Each is a subpath of a path filled in a colour, closed or not, as
    filling closes it, with the box it is shown in: its clip, right of and
    above the axes. Those filled in the colour of a background, as
    ``_backgrounds`` finds them, such as a legend's frame, that fill no area,
    as lines do, that a form holds as a marker, at most ``_MARKER_SIZE``
    points across, that lie wholly beyond the box they are shown in, or whose
    box's middle lies in a mask, as a legend's keys do, are left out.
    """
    backgrounds = _backgrounds(drawing, origin)
    fills = []
    corner = (origin[0], origin[1], math.inf, math.inf)
    for path in drawing.paths:
        shown = _overlap(path.clip, corner)
        if path.fill is None or path.fill in backgrounds or shown is None:
            continue
        for points in path.subpaths:
            low, high = points.min(axis=0), points.max(axis=0)
            middle = (float((low[0] + high[0]) / 2), float((low[1] + high[1]) / 2))
            if (
                (high - low).min() <= _FLAT
                or (path.anchor is not None and (high - low).max() <= _MARKER_SIZE)
                or _overlap((*low, *high), shown) is None
            ):
                continue
            if not any(_holds(mask, middle) for mask in drawing.masks):
                fills.append((path.fill, points, shown))
    return fills


def _backgrounds(drawing: Drawing, origin: Point) -> set[Colour]:
    """Return the colours that fill the backgrounds of a plot on a page.

    A background is a filled rectangle that holds the corner where the axes
    cross, and reaches as far as the straight lines drawn from there along
    the axes, the axis lines, as the backgrounds of the page and of the axes
    do. Areas and bars that start in the corner reach less far.
    """
    ends = np.array(origin, dtype=np.float64)  # how far the axis lines reach
    for path in drawing.paths:
        for points in path.subpaths if path.stroke else ():
            low, high = points.min(axis=0), points.max(axis=0)
            near = np.abs(np.array([low, high]) - origin) <= _SLACK
            if near[:, 1].all() and near[0, 0]:  # along the x-axis, from the corner
                ends[0] = max(ends[0], high[0])
            if near[:, 0].all() and near[0, 1]:  # up the y-axis
                ends[1] = max(ends[1], high[1])
    colours = set()
    whole = (-math.inf, -math.inf, math.inf, math.inf)
    for path in drawing.paths:
        if path.fill is None or not path.subpaths:
            continue
        box = _rectangle(path.subpaths[0], whole)
        if box is not None and np.all(
            (np.array(box[:2]) <= np.add(origin, _SLACK))
            & (np.array(box[2:]) >= ends - _SLACK)
        ):
            colours.add(path.fill)
    return colours


def _fill_colours(
    fills: Sequence[tuple[Colour, npt.NDArray[np.float64], Box]],
) -> list[Colour]:
    """Return the colours of filled shapes, as ``_fills`` finds them, most first."""
    areas: dict[Colour, float] = {}
    for colour, points, _ in fills:
        x, y = points.T
        twice = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
        areas[colour] = areas.get(colour, 0) + abs(float(twice)) / 2
    return sorted(areas, key=lambda colour: -areas[colour])


def _crossings(
    shapes: Sequence[npt.NDArray[np.float64]], xs: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the highest and lowest points where upright lines cross shapes' outlines.

    ``xs`` holds where each line lies, and each shape the points that its
    outline passes through, closed. An upright piece of an outline, along a
    line, crosses it at both ends.
    """
    pieces = np.vstack(
        [np.hstack([points, np.roll(points, -1, axis=0)]) for points in shapes]
    )
    x0, y0, x1, y1 = pieces.T
    left, right = np.minimum(x0, x1), np.maximum(x0, x1)
    run = x1 - x0
    slope = np.divide(y1 - y0, run, out=np.zeros_like(run), where=run != 0)
    highest, lowest = [], []
    step = max(1, _CROSSINGS // len(pieces))
    for start in range(0, len(xs), step):
        x = xs[start : start + step, np.newaxis]
        crossing = (left <= x) & (x <= right)
        at = y0 + (x - x0) * slope
        other = np.where(run == 0, y1, at)  # the other end of an upright piece
        highest.append(np.where(crossing, np.maximum(at, other), -np.inf).max(axis=1))
        lowest.append(np.where(crossing, np.minimum(at, other), np.inf).min(axis=1))
    return np.concatenate([np.empty(0), *highest]), np.concatenate(
        [np.empty(0), *lowest]
    )


def _rectangle(points: npt.NDArray[np.float64], shown: Box) -> Box | None:
    """Return the box of a shape within the box it is shown in, if a rectangle.

    It is one if its sides are upright and across, so each of its points
    lies at a corner of its box, within ``_FLAT``, and it has all four
    corners; otherwise None.
    """
    low, high = points.min(axis=0), points.max(axis=0)
    at_low, at_high = np.abs(points - low) <= _FLAT, np.abs(points - high) <= _FLAT
    corners = {(bool(x), bool(y)) for x, y in at_low}
    if not np.all(at_low ^ at_high) or corners != set(
        itertools.product((False, True), repeat=2)
    ):
        return None
    return _overlap((*low, *high), shown)


def find_pdf_markers(
    drawing: Drawing,
    keys: Sequence[Point],
    origin: Point = (0, 0),
    *,
    key_drawing: Drawing | None = None,
) -> list[npt.NDArray[np.float64]]:
    """Find the markers of each series in a plot on a page of a PDF, by their shapes.

    Each key is the position of a series' marker in the legend, or of any of
    its markers. The marker nearest it, within ``_KEY_REACH`` points, picks
    the series: the markers of the same shape, whose outlines lie within
    ``_SAME_SHAPE`` of one another, and the same colours inside and out. See
    ``trace_pdf_curves`` for which shapes are markers and what they mark.

    Markers in a legend are left out: those with a label beside them, a
    text right of and above the axes whose middle lies within half its
    height of the marker's centre heightwise, and whose nearer end lies
    within ``_LABEL_REACH`` of its heights of it. So are markers left of or
    below the axes, or hidden by a clip.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        keys: The position of a marker of each series, such as that in its
            legend key, in points.
        origin: Position where the axes cross, in points.

        key_drawing: Whole figure when the legend is outside the panel.

    Returns:
        One ``(n, 2)`` array per key, of the ``(x, y)`` positions in points
        of the points that the markers mark, in the order they are drawn. A
        series whose markers are all hidden gives an empty array.

    Raises:
        ValueError: If there is no marker near a key, or two keys pick
            markers of the same series.
    """
    markers = _markers(drawing)
    key_markers = markers if key_drawing is None else _markers(key_drawing)
    picked = [_picked(key_markers, key) for key in keys]
    for (first, marker), (second, other) in itertools.combinations(
        zip(keys, picked, strict=True), 2
    ):
        if _same_style(marker, other):
            msg = (
                f"the markers near {first[0]:g},{first[1]:g} and "
                f"{second[0]:g},{second[1]:g} belong to the same series"
            )
            raise ValueError(msg)
    plotted = [
        marker
        for marker in markers
        if _unmasked_marker(marker, drawing.masks)
        and not _in_legend(marker, drawing.texts, origin)
    ]
    return [
        _dots(
            key.colour,
            [marker for marker in plotted if _same_style(marker, key)],
            origin,
        ).points
        for key in picked
    ]


def find_pdf_error_bars(
    drawing: Drawing, points: Sequence[npt.NDArray[np.float64]]
) -> list[ErrorBars]:
    """Find the error bars through the points of each series in a plot on a page.

    Error bars are straight vertical or horizontal lines, stroked but not
    filled, that pass through a point, to within ``_ON_BAR`` points across
    and between their ends; matplotlib draws each as a subpath of its own.
    Their ends are the bounds, exactly as drawn, even beyond the limits of
    the axes. A one-sided bar, as matplotlib draws with ``lolims`` or
    ``uplims``, ends at its point. Caps across the ends of bars, and the
    arrowheads of one-sided bars, add nothing.

    Bars are matched to points by where they lie, not by colour, so bars
    drawn in another colour than their markers are found too. Colour only
    settles which point a bar belongs to where it is in doubt, as where
    series share an x: a bar through several points belongs to those with a
    marker drawn in its colour, if any, and a point with several bars one
    way takes the one through it alone, or else the one in its marker's
    colour; if that leaves more than one, the point has no bar that way.
    Lines that run from one edge of their clip to the other, as grid lines
    and reference lines do across the axes, are not bars.

    Args:
        drawing: What is drawn on the page, as ``load_pdf`` returns it.
        points: The points of each series, in points, such as
            ``trace_pdf_curves`` or ``find_pdf_markers`` returns.

    Returns:
        The error bars of each series, through the points given, with the
        ends of their bars in points, or NaN where a point has no bar that
        way.
    """
    every = np.vstack([np.empty((0, 2)), *points])
    low, high = np.full_like(every, np.nan), np.full_like(every, np.nan)
    markers = _markers(drawing)
    centres = np.array([marker.centre for marker in markers]).reshape(-1, 2)
    near = np.abs(every[:, np.newaxis] - centres).max(axis=2) <= _ON_BAR
    colours = [
        markers[int(np.argmax(row))].colour if row.any() else None for row in near
    ]
    for along, (lines, line_colours) in enumerate(_straight_lines(drawing)):
        chosen = _bars_through(every, colours, lines, line_colours, along)
        low[chosen >= 0, along] = lines[chosen[chosen >= 0], 1]
        high[chosen >= 0, along] = lines[chosen[chosen >= 0], 2]
    ends = np.cumsum([0, *(len(series) for series in points)])
    return [
        ErrorBars(every[start:end], low[start:end], high[start:end])
        for start, end in itertools.pairwise(ends)
    ]


def _texts(sheet: Any) -> list[_Text]:
    """Return the lines of text on a page, joining characters next to one another.

    Characters run on a line in the order they are drawn, as the text of a
    label or title is, and those that PDFium makes up, such as line breaks
    between characters placed one by one, are left out.
    """
    raw = _pdfium().raw
    textpage = sheet.get_textpage()
    chars = [
        _char(textpage.raw, index)
        for index in range(textpage.count_chars())
        if not raw.FPDFText_IsGenerated(textpage.raw, index)
    ]
    texts = [_joined(run) for run in _runs(chars)]
    return [text for text in texts if text.text]


def _char(textpage: Any, index: int) -> _Char:
    """Return a character of a page's text, as ``_Char`` describes it.

    The angle and font size are those of the character's matrix, which takes
    in any scaling and turning of its text, and the colour is its fill.
    """
    raw = _pdfium().raw
    matrix = raw.FS_MATRIX()
    raw.FPDFText_GetMatrix(textpage, index, matrix)
    angle = math.degrees(math.atan2(matrix.b, matrix.a))
    scale = math.sqrt(abs(matrix.a * matrix.d - matrix.b * matrix.c))
    x, y = ctypes.c_double(), ctypes.c_double()
    raw.FPDFText_GetCharOrigin(textpage, index, x, y)
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    raw.FPDFText_GetCharBox(textpage, index, left, right, bottom, top)
    ink = (left.value, bottom.value, right.value, top.value)
    loose = raw.FS_RECTF()  # the advance along the text, and the font's height
    raw.FPDFText_GetLooseCharBox(textpage, index, loose)
    box, advance = ink, None
    if abs(math.sin(math.radians(angle))) < _FLAT:  # across
        box = (loose.left, ink[1], loose.right, ink[3])
        advance = loose.right - loose.left
    elif abs(math.cos(math.radians(angle))) < _FLAT:  # upwards or downwards
        box = (ink[0], loose.bottom, ink[2], loose.top)
        advance = loose.top - loose.bottom
    levels = [ctypes.c_uint() for _ in range(4)]
    filled = raw.FPDFText_GetFillColor(textpage, index, *levels)
    red, green, blue, _ = (level.value for level in levels)
    return _Char(
        chr(raw.FPDFText_GetUnicode(textpage, index)),
        box,
        (x.value, y.value),
        raw.FPDFText_GetFontSize(textpage, index) * scale,
        angle,
        advance,
        (red, green, blue) if filled else None,
    )


def _runs(chars: Sequence[_Char]) -> Iterator[list[_Char]]:
    """Split characters into runs of those next to one another, by ``_next_to``."""
    run: list[_Char] = []
    for char in chars:
        if run and not _next_to(run, char):
            yield run
            run = []
        run.append(char)
    if run:
        yield run


def _next_to(run: Sequence[_Char], char: _Char) -> bool:
    """Return whether a character carries on a run of characters along its line.

    It does if it runs the same way as the last, starts less than ``_GAP``
    font sizes from where the last ends, or, in slanted text, after its start
    and within that of a font size beyond it, or where the last starts, in
    the same box, as PDFium places the later letters of a ligature such as
    fi; and lies within ``_BASELINE`` of the line's font size of its line,
    which superscripts do.
    """
    last, base = run[-1], _base(run)
    if abs((char.angle - last.angle + 180) % 360 - 180) >= _TURNED:
        return False
    along, up = _directions(base.angle)
    size = max(char.size, last.size)
    step = float(np.dot(char.origin, along) - np.dot(last.origin, along))
    if last.advance is None:
        near = 0 < step < (1 + _GAP) * size
    else:
        near = abs(step - last.advance) < _GAP * size
    ligature = char.origin == last.origin and char.box == last.box
    rise = float(np.dot(char.origin, up) - np.dot(base.origin, up))
    return (near or ligature) and abs(rise) < _BASELINE * base.size


def _joined(run: Sequence[_Char]) -> _Text:
    """Return a run of characters as a text, with its box and slant.

    A space parts characters ``_SPACE`` font sizes apart or more, unless one
    is a space already, and small characters raised or lowered from the
    line, by ``_SMALL`` and ``_RISE``, are written as superscripts or
    subscripts, where Unicode has them. Its colour is that of most of its
    characters other than spaces.
    """
    base = _base(run)
    along, up = _directions(base.angle)
    parts = [run[0].text]
    for last, char in itertools.pairwise(run):
        gap = np.dot(char.origin, along) - np.dot(last.origin, along)
        if (
            last.advance is not None
            and gap - last.advance >= _SPACE * max(char.size, last.size)
            and not (last.text.isspace() or char.text.isspace())
        ):
            parts.append(" ")
        rise = float(np.dot(char.origin, up) - np.dot(base.origin, up))
        text = char.text
        if char.size <= _SMALL * base.size and rise >= _RISE * base.size:
            text = text.translate(_SUPERSCRIPTS)
        elif char.size <= _SMALL * base.size and rise <= -_RISE * base.size:
            text = text.translate(_SUBSCRIPTS)
        parts.append(text)
    inked = [char for char in run if not char.text.isspace()] or [run[0]]
    colours = Counter(char.colour for char in inked)
    return _Text(
        _normal("".join(parts)),
        min(char.box[0] for char in inked),
        min(char.box[1] for char in inked),
        max(char.box[2] for char in inked),
        max(char.box[3] for char in inked),
        slant=base.angle,
        colour=colours.most_common(1)[0][0],
        size=base.size,
    )


def _base(run: Sequence[_Char]) -> _Char:
    """Return the first of the largest characters of a run, which sets its line."""
    return max(run, key=lambda char: char.size)


def _directions(
    angle: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return unit vectors along and up from text that runs at an angle, in degrees."""
    turn = math.radians(angle)
    return (
        np.array([math.cos(turn), math.sin(turn)]),
        np.array([-math.sin(turn), math.cos(turn)]),
    )


def _objects(
    sheet: Any, area: Box
) -> Iterator[tuple[Any, npt.NDArray[np.float64], Box | None, Point | None]]:
    """Yield each object drawn on a page, its matrix, its box, and its form's origin.

    The matrix maps from the object's own space to the page's. The box is
    where ``area`` and the boxes around the object's clip and those of the
    forms that hold it overlap, or None if the object is hidden. The origin
    is where that of the form that holds the object lies on the page, or
    None if the page holds it. Forms hold the figures that documents take in
    from other PDF files, and markers drawn many times, and PDFium gives an
    object's clip in the space of the form that holds it.
    """
    forms: list[tuple[npt.NDArray[np.float64], Box | None]] = [(np.eye(3), area)]
    for drawn in sheet.get_objects():
        del forms[drawn.level + 1 :]  # the page, and the forms that hold it
        outer, shown = forms[-1]
        a, b, c, d, e, f = drawn.get_matrix().get()
        matrix = outer @ np.array([[a, c, e], [b, d, f], [0, 0, 1]])
        clip = None if shown is None else _clip(drawn.raw, outer, shown)
        yield drawn, matrix, clip, _mapped(outer, (0, 0)) if drawn.level else None
        forms.append((matrix, clip))  # a form's objects come next, a level deeper


def _path(
    handle: Any,
    matrix: npt.NDArray[np.float64],
    clip: Box | None,
    anchor: Point | None,
) -> list[_Path]:
    """Return a path drawn on a page, or none if it is not shown.

    ``matrix`` maps from the path's own space to the page's, ``clip`` is the
    box it is shown in, or None if it is hidden, and ``anchor`` where the
    origin of the form that holds it lies, as ``_Path`` has it. PDFium gives
    the width of its outline and its dashes in its own space too, which the
    matrix scales by the square root of its determinant.
    """
    raw = _pdfium().raw
    fill, stroke = ctypes.c_int(), ctypes.c_int()
    raw.FPDFPath_GetDrawMode(handle, fill, stroke)
    stroke_colour = (
        _colour(raw.FPDFPageObj_GetStrokeColor, handle) if stroke.value else None
    )
    fill_colour = _colour(raw.FPDFPageObj_GetFillColor, handle) if fill.value else None
    subpaths, closed, segments = _outline(handle, matrix)
    points = np.vstack(subpaths)
    if (
        (stroke_colour is None and fill_colour is None)
        or clip is None
        or _overlap(clip, (*points.min(axis=0), *points.max(axis=0))) is None
    ):
        return []
    width = ctypes.c_float()
    raw.FPDFPageObj_GetStrokeWidth(handle, width)
    count = max(raw.FPDFPageObj_GetDashCount(handle), 0)
    dashes = (ctypes.c_float * count)()
    raw.FPDFPageObj_GetDashArray(handle, dashes, count)
    scale = math.sqrt(abs(np.linalg.det(matrix[:2, :2])))
    return [
        _Path(
            subpaths,
            closed,
            segments,
            stroke_colour,
            fill_colour,
            clip,
            anchor,
            width.value * scale,
            tuple(dash * scale for dash in dashes),
        )
    ]


def _outline(
    handle: Any, matrix: npt.NDArray[np.float64]
) -> tuple[
    tuple[npt.NDArray[np.float64], ...], tuple[bool, ...], npt.NDArray[np.float64]
]:
    """Return the subpaths of a path, whether each is closed, and its straight pieces.

    The subpaths, pieces and closed flags are those of ``_Path``. PDFium
    gives the points in the path's own space, which ``matrix`` maps to the
    page's, and each curved piece as three points: two control points and
    its end. Each subpath starts with a move.
    """
    raw = _pdfium().raw
    subpaths: list[list[Point]] = []
    closed: list[bool] = []
    segments: list[tuple[float, float, float, float]] = []
    x, y = ctypes.c_float(), ctypes.c_float()
    controls = 0
    for index in range(raw.FPDFPath_CountSegments(handle)):
        segment = raw.FPDFPath_GetPathSegment(handle, index)
        raw.FPDFPathSegment_GetPoint(segment, x, y)
        point = _mapped(matrix, (x.value, y.value))
        kind = raw.FPDFPathSegment_GetType(segment)
        if kind == raw.FPDF_SEGMENT_MOVETO:
            subpaths.append([point])
            closed.append(False)
        elif kind == raw.FPDF_SEGMENT_BEZIERTO:
            controls = (controls + 1) % 3
            if not controls:
                subpaths[-1].append(point)
        else:
            segments.append((*subpaths[-1][-1], *point))
            subpaths[-1].append(point)
        if raw.FPDFPathSegment_GetClose(segment):
            closed[-1] = True
            segments.append((*point, *subpaths[-1][0]))
    return (
        tuple(np.array(subpath, dtype=np.float64) for subpath in subpaths),
        tuple(closed),
        np.array(segments, dtype=np.float64).reshape(-1, 4),
    )


def _picture(
    drawn: Any, matrix: npt.NDArray[np.float64], clip: Box | None
) -> list[_Picture]:
    """Return an image drawn on a page, on white, or none if it is not shown.

    An image fills the square of side 1 in its own space, which ``matrix``
    maps to the page's, and ``clip`` is the box it is shown in, or None if it
    is hidden. PDFium draws it as it is shown, with any mask, at about as
    many pixels as it has.
    """
    corners = matrix @ np.array([[0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]])
    box = (*corners[:2].min(axis=1), *corners[:2].max(axis=1))
    if clip is None or _overlap(box, clip) is None:
        return []
    shown = drawn.get_bitmap(render=True).to_numpy().astype(np.float64)
    alpha = shown[..., 3:] / 255  # PDFium draws blue, green, red and alpha
    on_white = shown[..., 2::-1] * alpha + 255 * (1 - alpha)
    return [_Picture(np.round(on_white).astype(np.uint8), box, clip)]


def _colour(getter: Callable[..., int], handle: Any) -> Colour | None:
    """Return an object's stroke or fill colour, or None if it is transparent."""
    red, green, blue, alpha = (ctypes.c_uint() for _ in range(4))
    getter(handle, red, green, blue, alpha)
    if not alpha.value:
        return None
    return red.value, green.value, blue.value


def _clip(handle: Any, outer: npt.NDArray[np.float64], area: Box) -> Box | None:
    """Return the box that an object is shown in, or None if it is hidden.

    That is where ``area`` and the box around each path of the object's clip
    overlap. PDFium gives the clip in the space of the form that holds the
    object, which ``outer`` maps to the page's, and leaves out a clip that
    the object lies within.
    """
    raw = _pdfium().raw
    clip = raw.FPDFPageObj_GetClipPath(handle)
    x, y = ctypes.c_float(), ctypes.c_float()
    boxes = [area]
    for index in range(raw.FPDFClipPath_CountPaths(clip)):
        points = []
        for number in range(raw.FPDFClipPath_CountPathSegments(clip, index)):
            segment = raw.FPDFClipPath_GetPathSegment(clip, index, number)
            raw.FPDFPathSegment_GetPoint(segment, x, y)
            points.append(_mapped(outer, (x.value, y.value)))
        edges = np.array(points)
        boxes.append((*edges.min(axis=0), *edges.max(axis=0)))
    return _overlap(*boxes)


def _axis_line(
    lines: npt.NDArray[np.float64], labels: Sequence[Point]
) -> tuple[float, float, float] | None:
    """Return where an axis line lies across its axis, and where it runs along it.

    With the axis along x, as the x-axis is and the y-axis is once x and y
    are swapped, the line is the lowest straight horizontal one at or above
    the median inner edge of the labels, which are given as their positions
    along the axis and their inner edges, that runs along ``_LINE_COVER`` of
    the labels' span. It starts at its left and ends at its right. An axis
    without such a line gives None.
    """
    first, last = labels[0][0], labels[-1][0]
    edge = float(np.median([inner for _, inner in labels]))
    flat = lines[np.abs(lines[:, 1] - lines[:, 3]) <= _FLAT]
    starts = np.minimum(flat[:, 0], flat[:, 2])
    ends = np.maximum(flat[:, 0], flat[:, 2])
    covered = np.minimum(ends, last) - np.maximum(starts, first)
    found = np.flatnonzero(
        (covered >= _LINE_COVER * (last - first)) & (flat[:, 1] >= edge)
    )
    if not len(found):
        return None
    lowest = found[np.argmin(flat[found, 1])]
    return float(flat[lowest, 1]), float(starts[lowest]), float(ends[lowest])


def _ticks(
    lines: npt.NDArray[np.float64],
    axis: float,
    anchors: Sequence[Sequence[float]],
    height: float,
) -> npt.NDArray[np.float64]:
    """Return where the tick of each label lies along its axis.

    With the axis along x, as for ``_axis_line``, the tick marks are the
    straight vertical lines that reach to within ``_MARK_REACH`` of a label's
    ``height`` of the axis, at ``axis``. The anchors are the points along the
    axis by which each label may be aligned with its tick: first its middle,
    then its ends. The labels centre on their ticks if their middles lie
    within ``_CENTRED`` label heights of the marks, by their median distance,
    as a label's box can stretch to take in a superscript, and a log axis
    has minor tick marks that an end may lie nearer. Otherwise they are
    aligned by the ends that lie nearest the marks, as those of rotated
    labels do. Each tick lies at the mark nearest its anchor, if within
    ``_SNAP_REACH`` of the tick spacing, or else at the label's middle.
    """
    middles, *ends = (np.array(points, dtype=np.float64) for points in anchors)
    upright = lines[np.abs(lines[:, 0] - lines[:, 2]) <= _FLAT]
    reach = _MARK_REACH * height
    low = np.minimum(upright[:, 1], upright[:, 3]) - reach
    high = np.maximum(upright[:, 1], upright[:, 3]) + reach
    marks = np.unique(upright[(low <= axis) & (axis <= high), 0])
    if not len(marks):
        return middles

    def offsets(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        distances = np.abs(points[:, np.newaxis] - marks).min(axis=1)
        return np.asarray(distances, dtype=np.float64)

    best = middles
    if np.median(offsets(middles)) > _CENTRED * height:
        best = min(ends, key=lambda points: float(np.median(offsets(points))))
    nearest = marks[np.abs(best[:, np.newaxis] - marks).argmin(axis=1)]
    spacing = float(np.median(np.diff(middles)))
    return np.where(offsets(best) <= _SNAP_REACH * spacing, nearest, middles)


def _y_title(
    words: Sequence[_Text],
    y_labels: Sequence[_Text],
    span: tuple[float, float],
    *,
    right: bool = False,
) -> str | None:
    """Return the lines of text nearest left of the y-axis tick labels.

    The title is centred within ``span``, along the axis. If the text nearest
    the labels is written upwards, the title is the lines written upwards,
    read from the leftmost, as they are written, and if downwards, the lines
    written downwards, read from the rightmost; if neither, it is the lines
    written across, in line with the nearest. The title of a second y-axis,
    on the right, as ``right`` says, is the text nearest right of its
    labels, read likewise.
    """
    beside = _beside(words, y_labels, span, right=right)
    if not beside:
        return None
    if right:
        nearest = min(beside, key=lambda word: word.left)
    else:
        nearest = max(beside, key=lambda word: word.right)
    if abs(nearest.slant - 90) < _TURNED:
        upwards = [word for word in beside if abs(word.slant - 90) < _TURNED]
        # Transposed, the lines of a title written upwards run from the last up.
        return _title(_lines(map(_transposed, upwards))[::-1])
    if abs(nearest.slant + 90) < _TURNED:
        downwards = [word for word in beside if abs(word.slant + 90) < _TURNED]
        # Turned back upright, the lines of a title written downwards run down.
        return _title(_lines(map(_turned_back, downwards)))
    column = [
        word for word in beside if abs(word.x - nearest.x) < nearest.right - nearest.x
    ]
    return _title(_lines(column))


def _turned_back(text: _Text) -> _Text:
    """Return a text written downwards as though turned a quarter turn back.

    Turned so, it runs across from left to right, and the lines of a title
    written downwards, which run from right to left, run downwards.
    """
    return replace(
        text, left=-text.top, bottom=text.left, right=-text.bottom, top=text.right
    )


def _colour_series(drawing: Drawing, origin: Point) -> list[_Series]:
    """Return the curves in a plot on a page, longest first, by colour.

    See ``trace_pdf_curves`` for which paths, markers and points make the
    curves. Curves in a colour with no points shown are left out.
    """
    marked: dict[Colour, list[_Marker]] = {}
    for marker in _plotted(drawing, origin):
        marked.setdefault(marker.colour, []).append(marker)
    drawn: dict[Colour, list[int]] = {}
    for chain in _chains(drawing, marked):
        drawn.setdefault(chain.colour, []).extend(chain.paths)
    series = [
        _Series(colour, *_line(drawing, sorted(paths), origin))
        for colour, paths in drawn.items()
    ]
    series += [_dots(colour, markers, origin) for colour, markers in marked.items()]
    series += _traced(drawing, origin)
    return _longest(series)


def _series(drawing: Drawing, origin: Point) -> list[_Series]:
    """Return the curves and series of markers in a plot on a page, longest first.

    See ``find_pdf_series`` for how they are told apart. Series with no
    points shown are left out.
    """
    styles: list[list[_Marker]] = []  # the markers of each style
    for marker in _plotted(drawing, origin):
        for markers in styles:
            if _same_style(markers[0], marker):
                markers.append(marker)
                break
        else:
            styles.append([marker])
    series = [_dots(markers[0].colour, markers, origin) for markers in styles]
    marked: dict[Colour, list[_Marker]] = {}
    for markers in styles:
        marked.setdefault(markers[0].colour, []).extend(markers)
    series += [
        _Series(
            chain.colour,
            *_line(drawing, chain.paths, origin),
            _dash_style(chain.pattern, chain.width),
            chain.width,
        )
        for chain in _chains(drawing, ())
        if not _through(drawing, chain, marked.get(chain.colour, []))
    ]
    series += _traced(drawing, origin)
    # A line in a colour drawn with markers comes after them.
    marking: dict[Colour, float] = {}
    for curve in series[: len(styles)]:
        marking[curve.colour] = max(marking.get(curve.colour, 0), curve.length)

    def rank(curve: _Series) -> tuple[float, bool]:
        if curve.style == "markers" or curve.colour not in marking:
            return -curve.length, False
        return -min(curve.length, marking[curve.colour]), True

    return sorted((curve for curve in series if len(curve.points)), key=rank)


def _through(drawing: Drawing, chain: _Chain, markers: Sequence[_Marker]) -> bool:
    """Return whether a line passes through the centres of markers alone.

    It does if each point its paths' pieces of a curve pass through lies
    within ``_SAME_SHAPE`` of a marker's centre, across and along, as a line
    through markers does.
    """
    if not markers:
        return False
    centres = np.array([marker.centre for marker in markers], dtype=np.float64)
    points = np.vstack(
        [piece for index in chain.paths for piece in _pieces(drawing.paths[index])]
    )
    apart = np.abs(points[:, np.newaxis] - centres).max(axis=2).min(axis=1)
    return bool(np.all(apart <= _SAME_SHAPE))


def _longest(series: Sequence[_Series]) -> list[_Series]:
    """Return the series with points shown, longest first."""
    return sorted(
        (curve for curve in series if len(curve.points)),
        key=lambda curve: -curve.length,
    )


def _unmasked_marker(marker: _Marker, masks: Sequence[Box]) -> bool:
    """Whether the marker centre lies outside all excluded page rectangles."""
    x, y = marker.centre
    return not any(
        left <= x <= right and bottom <= y <= top for left, bottom, right, top in masks
    )


def _plotted(drawing: Drawing, origin: Point) -> list[_Marker]:
    """Return the markers drawn on a page, less those in a legend, in drawing order."""
    return [
        marker
        for marker in _markers(drawing)
        if _unmasked_marker(marker, drawing.masks)
        and not _in_legend(marker, drawing.texts, origin)
    ]


def _chains(drawing: Drawing, marked: Collection[Colour]) -> list[_Chain]:
    """Return the paths drawn as lines, joined as ``find_pdf_series`` joins them.

    The paths are those stroked and not filled, in colours not drawn with
    markers, that have pieces of a curve, as ``_pieces`` finds them. Each
    path carries on the line of its style whose last path it carries on
    nearest, by ``_gap``, or else starts a line of its own.
    """
    chains: list[_Chain] = []
    for index, path in enumerate(drawing.paths):
        stroke = path.stroke
        if stroke is None or path.fill is not None or stroke in marked:
            continue
        if not _pieces(path):
            continue
        pattern = _pattern(path.dashes)
        gaps = [
            (gap, chain)
            for chain in chains
            if (chain.colour, chain.width, chain.pattern)
            == (stroke, path.width, pattern)
            and (gap := _gap(drawing.paths[chain.paths[-1]], path)) is not None
        ]
        if gaps:
            min(gaps, key=lambda pair: pair[0])[1].paths.append(index)
        else:
            chains.append(_Chain(stroke, path.width, pattern, [index]))
    return chains


def _pieces(path: _Path) -> list[npt.NDArray[np.float64]]:
    """Return the subpaths of a path that may be pieces of a curve.

    Those left out are closed, such as frames, or lie along one straight
    horizontal or vertical line, such as axis lines, tick marks, grid lines
    and the lines in a legend's keys, or are ``_AXIS_SEGMENTS`` such lines
    or fewer, one after another, as axis lines drawn as one path are: an L
    of the two axes, or an axis line with a tick mark at each end, as
    d3-axis draws it.
    """
    return [
        points
        for points, closed in zip(path.subpaths, path.closed, strict=True)
        if not closed
        and np.ptp(points, axis=0).min() > _FLAT
        and not _axis_lines(points)
    ]


def _axis_lines(points: npt.NDArray[np.float64]) -> bool:
    """Return whether a subpath is a few horizontal and vertical lines alone."""
    steps = np.diff(points, axis=0)
    steps = steps[np.abs(steps).max(axis=1) > _FLAT]  # not points drawn twice
    return len(steps) <= _AXIS_SEGMENTS and bool(
        (np.abs(steps).min(axis=1) <= _FLAT).all()
    )


def _gap(first: _Path, then: _Path) -> float | None:
    """Return how far a path starts from where another ends, if it carries it on.

    It does if it starts where the other ends, or at most ``_CHAIN`` times the
    longer one's length beyond its end, in a direction that turns by at most
    ``_BEND`` degrees from where each runs at that end, as the dashes of a
    line drawn one by one do. Lengths are those of the paths' pieces of a
    curve, and None means that it does not carry it on.
    """
    end, start = _pieces(first)[-1], _pieces(then)[0]
    gap = start[0] - end[-1]
    distance = float(np.linalg.norm(gap))
    if distance <= _SLACK:
        return distance
    longest = max(
        sum(
            float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
            for points in pieces
        )
        for pieces in (_pieces(first), _pieces(then))
    )
    if (
        distance <= _CHAIN * longest
        and _turn(_heading(end), gap) <= _BEND
        and _turn(_heading(start[::-1]), -gap) <= _BEND
    ):
        return distance
    return None


def _heading(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the way a line through points runs at its end, from a point before."""
    apart = np.flatnonzero(np.any(points != points[-1], axis=1))
    return np.asarray(points[-1] - points[apart[-1]], dtype=np.float64)


def _turn(first: npt.NDArray[np.float64], second: npt.NDArray[np.float64]) -> float:
    """Return the angle between two directions, in degrees."""
    cosine = np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
    return math.degrees(math.acos(float(np.clip(cosine, -1, 1))))


def _line(
    drawing: Drawing, paths: Sequence[int], origin: Point
) -> tuple[npt.NDArray[np.float64], float]:
    """Return the points of paths on a page that are shown, and the length between.

    The points are those of the paths' pieces of a curve, as ``_pieces``
    finds them, that are shown, and the length that of the lines between
    neighbouring points of a piece that are both shown.
    """
    points: list[npt.NDArray[np.float64]] = []
    length = 0.0
    for index in paths:
        path = drawing.paths[index]
        for piece in _pieces(path):
            shown = _shown(piece, path.clip, origin)
            for left, bottom, right, top in drawing.masks:
                x, y = piece.T
                shown &= ~((x >= left) & (x <= right) & (y >= bottom) & (y <= top))
            points.append(piece[shown])
            length += _length(piece, shown)
    return np.vstack(points), length


def _pattern(dashes: Sequence[float]) -> tuple[float, ...]:
    """Return the lengths of the dashes and gaps of a line, in turn from a dash.

    An odd number of lengths repeats, as in a PDF file, and a line without
    gaps is solid, with none.
    """
    pattern = tuple(dashes) * (1 + len(dashes) % 2)
    return pattern if any(gap > 0 for gap in pattern[1::2]) else ()


def _dash_style(pattern: Sequence[float], width: float) -> Style:
    """Return the style of a line drawn with a pattern of dashes, as ``_pattern`` gives.

    A line without dashes is solid, and one whose dashes are each at most
    ``_DOT`` times its width long dotted, as round dots are; one with no such
    dash is dashed, and one with both dashdot.
    """
    if not pattern:
        return "solid"
    dots = [dash <= _DOT * width for dash in pattern[::2]]
    if all(dots):
        return "dotted"
    return "dashdot" if any(dots) else "dashed"


def _traced(drawing: Drawing, origin: Point) -> list[_Series]:
    """Return the curves traced in the images on a page, by colour.

    Each image that reaches beyond where the axes cross is traced as
    ``trace_curves`` traces an image of a plot, from where the axes cross in
    it, or from its edges if they cross outside it or within a pixel of its
    edges, as axes drawn as lines around an image of curves do. Pixel
    positions are placed on the page where the image is shown.
    """
    found = []
    for picture in drawing.pictures:
        left, bottom, right, top = picture.box
        if right <= origin[0] or top <= origin[1]:
            continue
        height, width = picture.image.shape[:2]
        scale = np.array([(right - left) / width, (top - bottom) / height])
        corner = np.array([left, bottom])
        inner = (np.array(origin) - corner) / scale
        inner[inner < 1] = -AXIS_MARGIN  # so no pixels are left out for the axes
        start = (float(inner[0]), float(inner[1]))
        masks = [
            (
                (x0 - left) / scale[0],
                (y0 - bottom) / scale[1],
                (x1 - left) / scale[0],
                (y1 - bottom) / scale[1],
            )
            for x0, y0, x1, y1 in drawing.masks
        ]
        image = painted(picture.image, masks)
        colours = _curve_colours(image, start)
        for colour, curve in zip(
            colours, trace_curves(image, colours, start), strict=True
        ):
            points = corner + curve * scale
            shown = _shown(points, picture.clip, origin)
            found.append(_Series(colour, points[shown], _length(points, shown)))
    return found


def _markers(drawing: Drawing) -> list[_Marker]:
    """Return the markers drawn on a page, in the order they are drawn.

    See ``trace_pdf_curves`` for which shapes are markers and which points
    they mark.
    """
    markers: list[_Marker] = []
    last = -1  # the index of the path that gave the last marker
    lines = _straight_lines(drawing)
    centres = [m.centre for m in map(_marker, drawing.paths) if m is not None]
    for index, path in enumerate(drawing.paths):
        marker = _marker(path)
        if marker is None or _arrowhead(path, lines, centres):
            continue
        if markers and last == index - 1 and markers[-1].centre == marker.centre:
            first = markers.pop()  # one marker, drawn in two paths
            marker = _Marker(
                marker.centre,
                np.vstack([first.outline, marker.outline]),
                first.stroke or marker.stroke,
                first.fill or marker.fill,
                first.clip,
            )
        markers.append(marker)
        last = index
    shapes: list[list[int]] = []  # the indices of the markers of each shape
    for index, marker in enumerate(markers):
        for shape in shapes:
            if _same_shape(markers[shape[0]].outline, marker.outline):
                shape.append(index)
                break
        else:
            shapes.append([index])
    repeated = sorted(index for shape in shapes if len(shape) > 1 for index in shape)
    return [markers[index] for index in repeated]


def _marker(path: _Path) -> _Marker | None:
    """Return the marker that a path draws, or None if it is not one.

    See ``trace_pdf_curves`` for which shapes are markers, leaving aside
    whether they are drawn more than once, and which points they mark.
    """
    points = np.vstack(path.subpaths)
    low, high = points.min(axis=0), points.max(axis=0)
    if (high - low).max() > _MARKER_SIZE or (high - low).min() <= _FLAT:
        return None
    middle = (low + high) / 2
    if path.anchor is not None and _holds((*low, *high), path.anchor):
        centre = path.anchor
    elif path.fill is not None or any(path.closed):
        centre = (float(middle[0]), float(middle[1]))
    else:
        return None
    # With the middles of its straight pieces, a square's outline is not a cross's.
    outline = np.vstack([points, (path.segments[:, :2] + path.segments[:, 2:]) / 2])
    return _Marker(centre, outline - middle, path.stroke, path.fill, path.clip)


def _straight_lines(
    drawing: Drawing,
) -> list[tuple[npt.NDArray[np.float64], list[Colour]]]:
    """Return the straight lines on a page that may be error bars, and their colours.

    The lines run along x, then along y: those level, then those upright.
    Each way, a row of each line holds where it lies across that way, and
    where it starts and ends along it. See ``find_pdf_error_bars`` for which
    lines may be error bars.
    """
    found: list[list[tuple[float, float, float]]] = [[], []]
    colours: list[list[Colour]] = [[], []]
    for path in drawing.paths:
        if path.stroke is None or path.fill is not None:
            continue
        for points, closed in zip(path.subpaths, path.closed, strict=True):
            spans = np.ptp(points, axis=0)
            if closed or np.count_nonzero(spans <= _FLAT) != 1:
                continue
            along = int(np.argmax(spans))
            start, end = points[:, along].min(), points[:, along].max()
            clip = path.clip[along], path.clip[along + 2]
            if start <= clip[0] + _SLACK and end >= clip[1] - _SLACK:
                continue  # across the axes, as a grid line
            found[along].append((float(points[0, 1 - along]), start, end))
            colours[along].append(path.stroke)
    return [
        (np.array(lines, dtype=np.float64).reshape(-1, 3), way)
        for lines, way in zip(found, colours, strict=True)
    ]


def _bars_through(
    points: npt.NDArray[np.float64],
    colours: Sequence[Colour | None],
    lines: npt.NDArray[np.float64],
    line_colours: Sequence[Colour],
    along: int,
) -> npt.NDArray[np.intp]:
    """Return the index of the error bar through each point one way, or -1 if none.

    ``lines`` are those along x, if ``along`` is 0, or y, as
    ``_straight_lines`` gives them, and ``colours`` those of the markers at
    the points, or None. See ``find_pdf_error_bars`` for which bar a point
    takes.
    """
    if not len(lines):
        return np.full(len(points), -1, dtype=np.intp)
    on = (
        (np.abs(points[:, 1 - along, np.newaxis] - lines[:, 0]) <= _ON_BAR)
        & (lines[:, 1] - _ON_BAR <= points[:, along, np.newaxis])
        & (points[:, along, np.newaxis] <= lines[:, 2] + _ON_BAR)
    )
    same = np.array(
        [[colour == other for other in line_colours] for colour in colours],
        dtype=np.bool_,
    ).reshape(on.shape)
    # A bar through several points keeps those of its colour, if any.
    on = np.where((on & same).any(axis=0), on & same, on)
    # A point with several bars keeps those through it alone, or of its colour.
    alone = on & (np.count_nonzero(on, axis=0) == 1)
    on = np.where(alone.any(axis=1, keepdims=True), alone, on)
    on = np.where((on & same).any(axis=1, keepdims=True), on & same, on)
    return np.where(np.count_nonzero(on, axis=1) == 1, on.argmax(axis=1), -1)


def _arrowhead(
    path: _Path,
    lines: Sequence[tuple[npt.NDArray[np.float64], list[Colour]]],
    centres: Sequence[Point],
) -> bool:
    """Return whether a path is the arrowhead of a one-sided error bar.

    That is a shape in a form whose origin lies at an end of a straight line
    that may be an error bar, as ``_straight_lines`` gives them, and which
    lies wholly beyond that end, while the line's other end lies at the
    centre of a marker, one of ``centres``: matplotlib draws the arrowheads
    of bars with ``lolims`` or ``uplims`` so, from the points they bound.
    """
    if path.anchor is None:
        return False
    points = np.vstack(path.subpaths)
    anchor = np.array(path.anchor)
    marked = np.array(centres, dtype=np.float64).reshape(-1, 2)
    for along, (found, _) in enumerate(lines):
        at = found[np.abs(found[:, 0] - anchor[1 - along]) <= _ON_BAR]
        start, end = points[:, along].min(), points[:, along].max()
        past_end = (np.abs(at[:, 2] - anchor[along]) <= _ON_BAR) & (
            start >= at[:, 2] - _ON_BAR
        )
        past_start = (np.abs(at[:, 1] - anchor[along]) <= _ON_BAR) & (
            end <= at[:, 1] + _ON_BAR
        )
        tails = np.empty((len(at), 2))
        tails[:, 1 - along] = anchor[1 - along]
        tails[:, along] = np.where(past_end, at[:, 1], at[:, 2])
        tails = tails[past_end | past_start]
        if np.any(np.abs(tails[:, np.newaxis] - marked).max(axis=2) <= _ON_BAR):
            return True
    return False


def _same_shape(
    first: npt.NDArray[np.float64], second: npt.NDArray[np.float64]
) -> bool:
    """Return whether each point of two outlines lies near one of the other's.

    Near is within ``_SAME_SHAPE`` points across and along. Outlines whose
    widths or heights differ by more than that twice over are not compared
    point by point, which is slower.
    """
    if np.abs(np.ptp(first, axis=0) - np.ptp(second, axis=0)).max() > 2 * _SAME_SHAPE:
        return False
    apart = np.abs(first[:, np.newaxis] - second).max(axis=2)
    return bool(max(apart.min(axis=0).max(), apart.min(axis=1).max()) <= _SAME_SHAPE)


def _same_style(first: _Marker, second: _Marker) -> bool:
    """Return whether two markers have the same shape and colours."""
    return (
        first.fill == second.fill
        and first.stroke == second.stroke
        and _same_shape(first.outline, second.outline)
    )


def _in_legend(marker: _Marker, texts: Sequence[_Text], origin: Point) -> bool:
    """Return whether a marker is a legend's key, with its label beside it.

    See ``find_pdf_markers`` for where the label lies.
    """
    x, y = marker.centre
    for text in texts:
        height = text.top - text.bottom
        gap = text.left - x if text.x > x else x - text.right
        if (
            text.x >= origin[0]
            and text.y >= origin[1]
            and abs(text.y - y) <= height / 2
            and 0 <= gap <= _LABEL_REACH * height
        ):
            return True
    return False


def _picked(markers: Sequence[_Marker], key: Point) -> _Marker:
    """Return the marker nearest a key, within ``_KEY_REACH`` points."""
    distances = [math.dist(marker.centre, key) for marker in markers]
    if not distances or min(distances) > _KEY_REACH:
        msg = f"found no marker near {key[0]:g},{key[1]:g}"
        raise ValueError(msg)
    return markers[int(np.argmin(distances))]


def _dots(colour: Colour, markers: Sequence[_Marker], origin: Point) -> _Series:
    """Return the points that markers mark, those shown, as a series of a colour.

    Its width is the size of the largest marker, across its box.
    """
    points = np.array([marker.centre for marker in markers], dtype=np.float64)
    clips = np.array([marker.clip for marker in markers], dtype=np.float64)
    points, clips = points.reshape(-1, 2), clips.reshape(-1, 4)
    shown = _shown(points, clips, origin)
    size = max((float(np.ptp(m.outline, axis=0).max()) for m in markers), default=0)
    return _Series(colour, points[shown], _length(points, shown), "markers", size)


def _shown(
    points: npt.NDArray[np.float64],
    clip: Box | npt.NDArray[np.float64],
    origin: Point,
) -> npt.NDArray[np.bool_]:
    """Return which points are shown within a clip, and right of and above the axes.

    ``clip`` is one box for all the points, or a row of edges for each.
    """
    edges = np.asarray(clip, dtype=np.float64)
    low = np.maximum(origin, edges[..., :2]) - _SLACK
    high = edges[..., 2:] + _SLACK
    return np.all((low <= points) & (points <= high), axis=1)


def _length(points: npt.NDArray[np.float64], shown: npt.NDArray[np.bool_]) -> float:
    """Return the length of the lines between neighbouring points that are shown."""
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return float(steps[shown[1:] & shown[:-1]].sum())


def _matched(found: Sequence[Colour], colours: Sequence[Colour]) -> list[int]:
    """Return the index of the colour found nearest to each colour.

    Raises:
        ValueError: If no colour found lies within ``_MATCH_DISTANCE`` of
            one of the colours, or two of them pick the same.
    """
    indices = [_nearest(found, colour) for colour in colours]
    for (first, index), (second, other) in itertools.combinations(
        zip(colours, indices, strict=True), 2
    ):
        if index == other:
            msg = (
                f"colours #{bytes(first).hex()} and #{bytes(second).hex()} both "
                f"match the curve of colour #{bytes(found[index]).hex()}"
            )
            raise ValueError(msg)
    return indices


def _nearest(found: Sequence[Colour], colour: Colour) -> int:
    """Return the index of the colour found nearest to ``colour``."""
    distances = [math.dist(colour, other) for other in found]
    if not distances or min(distances) > _MATCH_DISTANCE:
        msg = f"no curve of colour #{bytes(colour).hex()} found"
        raise ValueError(msg)
    return int(np.argmin(distances))


def _mapped(matrix: npt.NDArray[np.float64], point: Point) -> Point:
    """Return a point mapped by a matrix that maps from one space to another."""
    x, y, _ = matrix @ (point[0], point[1], 1)
    return float(x), float(y)


def _edges(box: Sequence[float]) -> Box:
    """Return the left, bottom, right and top edges of a box, as floats."""
    left, bottom, right, top = (float(edge) for edge in box)
    return left, bottom, right, top


def _overlap(*boxes: Box) -> Box | None:
    """Return the box where boxes overlap, or None if they do not."""
    left, bottom = max(box[0] for box in boxes), max(box[1] for box in boxes)
    right, top = min(box[2] for box in boxes), min(box[3] for box in boxes)
    return (left, bottom, right, top) if left <= right and bottom <= top else None


def _holds(box: Box, point: Point) -> bool:
    """Return whether a point lies in a box."""
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def _written(box: Box | None) -> str:
    """Return a box's edges as they are written for --box."""
    return ",".join(f"{edge:g}" for edge in box or ())


def pdf_legend(drawing: Drawing) -> list[legends.Entry]:
    """Associate vector text with nearby short horizontal strokes and markers.

    Text turned ``_ACROSS`` degrees or more is left out, as legends write
    their labels across, while an axis's title written upwards, long in its
    height, would reach the tick marks beside it.
    """
    samples: list[tuple[Box, Colour]] = []
    for path in drawing.paths:
        if path.stroke is None or not path.subpaths:
            continue
        points = np.vstack(path.subpaths)
        lo, hi = points.min(axis=0), points.max(axis=0)
        if _MIN_SAMPLE <= hi[0] - lo[0] <= _MAX_SAMPLE and hi[1] - lo[1] < _FLAT:
            samples.append(((lo[0], lo[1], hi[0], hi[1]), path.stroke))
    for marker in _markers(drawing):
        x, y = marker.centre
        w, h = np.ptp(marker.outline, axis=0)
        samples.append(((x - w / 2, y - h / 2, x + w / 2, y + h / 2), marker.colour))
    entries = []
    for text in drawing.texts:
        if abs(text.slant) >= _ACROSS:
            continue
        em = text.top - text.bottom
        candidates = [
            (box, ink)
            for box, ink in samples
            if 0 <= text.left - box[2] <= 2.5 * em
            and abs(text.y - (box[1] + box[3]) / 2) < 0.55 * em
        ]
        if candidates:
            (left, bottom, right, top), colour = max(
                candidates, key=lambda pair: pair[0][2]
            )
            entries.append(
                legends.Entry(
                    text.text,
                    colour,
                    ((left + right) / 2, (bottom + top) / 2),
                    (
                        left - 1,
                        min(bottom, text.bottom) - 1,
                        text.right + 1,
                        max(top, text.top) + 1,
                    ),
                    right - left,
                    top - bottom,
                )
            )
    return legends.grouped(entries)


def legend_panels(drawing: Drawing) -> list[tuple[str, Drawing]]:
    """Split distinctly clipped panels of a vector figure, retaining their tick text."""
    ox, oy, right, top = drawing.box
    clips = sorted(
        {
            path.clip
            for path in drawing.paths
            if path.stroke is not None
            and path.clip != drawing.box
            and path.clip[2] - path.clip[0] > 0.12 * (right - ox)
            and path.clip[3] - path.clip[1] > 0.12 * (top - oy)
        },
        key=lambda box: (-round(box[3]), box[0]),
    )
    if len(clips) <= 1 or any(
        _overlap(a, b) for a, b in itertools.combinations(clips, 2)
    ):
        return []
    panels = []
    for n, clip in enumerate(clips, 1):
        left, bottom, end, ceiling = clip
        # The space following the preceding panel contains this panel's
        # axis title and tick labels. Its far edge is the next panel's origin.
        before = [
            b[2] for b in clips if b[2] <= left and b[1] < ceiling and b[3] > bottom
        ]
        after = [
            b[0] for b in clips if b[0] >= end and b[1] < ceiling and b[3] > bottom
        ]
        below = [b[3] for b in clips if b[3] <= bottom and b[0] < end and b[2] > left]
        above = [b[1] for b in clips if b[1] >= ceiling and b[0] < end and b[2] > left]
        area = (
            max(before, default=ox),
            max(below, default=oy),
            min(after, default=right),
            min(above, default=top),
        )
        texts = tuple(t for t in drawing.texts if _holds(area, (t.x, t.y)))
        label = min(
            (t for t in texts if re.fullmatch(r"\([a-zA-Z]\)", t.text)),
            key=lambda t: abs(t.x - (left + end) / 2) + abs(t.y - ceiling),
            default=None,
        )
        name = label.text[1] if label else str(n)
        paths = tuple(
            p
            for p in drawing.paths
            if p.clip == clip
            or (
                p.clip == drawing.box
                and p.subpaths
                and _holds(
                    area,
                    (
                        float(np.vstack(p.subpaths)[:, 0].mean()),
                        float(np.vstack(p.subpaths)[:, 1].mean()),
                    ),
                )
            )
        )
        pictures = tuple(p for p in drawing.pictures if _overlap(p.box, clip))
        panels.append(
            (
                name,
                replace(drawing, box=area, texts=texts, paths=paths, pictures=pictures),
            )
        )
    return panels


def split_panels(
    drawing: Drawing, image: Image, scale: float
) -> list[tuple[str, Drawing, Box]]:
    """Split a vector figure into its plots, found as in an image of it.

    The plots' boxes, and the part of the figure that belongs to each, are
    found in ``image``, the drawing's box drawn ``scale`` pixels to the
    point, as ``read_panels`` finds them in an image, by axis lines that
    meet. Each plot holds the text whose middle lies in its part, the paths
    whose points lie there, by their mean, and the images that overlap it.
    It is named by the label nearest the top of its box above it, such as
    (a), or else by its number, in reading order.

    Returns:
        The name, drawing and box of each plot, in points, or none if the
        figure holds one plot or none.
    """
    ink = ink_mask(image)
    boxes = _in_order(_boxes(ink))
    if len(boxes) <= 1:
        return []
    height = image.shape[0]
    left, bottom = drawing.box[:2]

    def page(box: _Box) -> Box:
        return (
            left + box.left / scale,
            bottom + (height - box.bottom) / scale,
            left + box.right / scale,
            bottom + (height - box.top) / scale,
        )

    panels = []
    for number, (box, part) in enumerate(
        zip(boxes, _parts(ink > 0, boxes), strict=True), 1
    ):
        frame, area = page(box), page(part)
        texts = tuple(t for t in drawing.texts if _holds(area, (t.x, t.y)))
        label = min(
            (
                t
                for t in texts
                if re.fullmatch(r"\([a-zA-Z]\)", t.text) and t.y > frame[3]
            ),
            key=lambda t: abs(t.x - (frame[0] + frame[2]) / 2) + t.y - frame[3],
            default=None,
        )
        paths = tuple(
            path
            for path in drawing.paths
            if path.subpaths
            and _holds(area, tuple(np.vstack(path.subpaths).mean(axis=0)))
        )
        pictures = tuple(p for p in drawing.pictures if _overlap(p.box, area))
        panel = replace(drawing, box=area, texts=texts, paths=paths, pictures=pictures)
        panels.append((label.text[1] if label else str(number), panel, frame))
    return panels


def read_panel_axes(panels: Sequence[tuple[str, Drawing, Box]]) -> dict[int, Axes]:
    """Read the axes of each plot of a figure, as ``split_panels`` splits it.

    An axis without tick labels, as plots sharing it often have, is taken
    from the plot read nearest it that lines up with it along that axis, as
    ``_read_sharing`` takes it, so the plots are read again while more are
    read. A plot whose axes cannot be read otherwise is left out, with a
    warning.

    Returns:
        The axes of each plot read, by its place in ``panels``.

    Raises:
        ValueError: If the axes of none of the plots can be read.
    """
    read: dict[int, Axes] = {}
    errors: dict[int, ValueError] = {}
    unread = list(range(len(panels)))
    while unread:
        errors = {}
        for index in unread:
            try:
                read[index] = _read_sharing(index, panels, read)
            except ValueError as error:
                errors[index] = error
        if len(errors) == len(unread):
            break
        unread = list(errors)
    for index, problem in sorted(errors.items()):
        name, _, frame = panels[index]
        msg = (
            f"left out the panel {name} at {_written(frame)}, as its axes cannot "
            f"be read: {problem}"
        )
        warnings.warn(msg, stacklevel=2)
    if not read:
        msg = f"cannot read the axes of any of the {len(panels)} panels found"
        raise ValueError(msg)
    return read


def _read_sharing(
    index: int, panels: Sequence[tuple[str, Drawing, Box]], read: dict[int, Axes]
) -> Axes:
    """Read a plot's axes, taking an axis without tick labels from a plot sharing it.

    The axis is taken from the plot read nearest it whose box lines up with
    its own along that axis, within ``_LINED_UP`` of its size: the ticks of
    that plot are placed as tick labels just beyond the plot's box, below it
    for the x-axis and left of it for the y-axis, and read with its own, and
    the axis takes that plot's title too.

    Raises:
        ValueError: If the axes cannot be read, as for ``read_pdf_axes``, or
            an axis without tick labels is shared with no plot read.
    """
    _, drawing, frame = panels[index]
    labels: list[_Text] = []
    titles: dict[str, str | None] = {}
    while True:
        try:
            axes = read_pdf_axes(replace(drawing, texts=(*drawing.texts, *labels)))
        except _NoTicksError as error:
            along = 0 if error.axis == "x" else 1
            reach = _LINED_UP * (frame[along + 2] - frame[along])
            lined_up = [
                other
                for other in read
                if abs(panels[other][2][along] - frame[along]) <= reach
                and abs(panels[other][2][along + 2] - frame[along + 2]) <= reach
            ]
            if not lined_up or error.axis in titles:
                raise
            donor = min(
                lined_up,
                key=lambda other: abs(panels[other][2][1 - along] - frame[1 - along]),
            )
            shared = read[donor]
            texts = panels[donor][1].texts
            size = float(np.median([text.top - text.bottom for text in texts]))
            if error.axis == "x":
                labels += [
                    _Text(
                        _digits(value),
                        x - size / 2,
                        frame[1] - size,
                        x + size / 2,
                        frame[1],
                    )
                    for x, value in shared.x_ticks
                ]
                titles["x"] = shared.x_title
            else:
                labels += [
                    _Text(
                        _digits(value),
                        frame[0] - size,
                        y - size / 2,
                        frame[0],
                        y + size / 2,
                    )
                    for y, value in shared.y_ticks
                ]
                titles["y"] = shared.y_title
        else:
            return replace(
                axes,
                x_title=titles.get("x", axes.x_title),
                y_title=titles.get("y", axes.y_title),
            )


def pdf_references(
    drawing: Drawing, calibration: Calibration
) -> list[tuple[str, float, Colour]]:
    """Read full-width or full-height clipped reference paths at page resolution."""
    found = set()
    for path in drawing.paths:
        if path.stroke is None or path.fill is not None or path.clip == drawing.box:
            continue
        for points in path.subpaths:
            low, high = points.min(axis=0), points.max(axis=0)
            for axis in range(2):
                along = 1 - axis
                centre = float((high[axis] + low[axis]) / 2)
                if (
                    high[axis] - low[axis] < _FLAT
                    and path.clip[axis] + 1 < centre < path.clip[axis + 2] - 1
                    and low[along] <= path.clip[along] + 1
                    and high[along] >= path.clip[along + 2] - 1
                ):
                    value = float(calibration.to_data([(centre, centre)])[0, axis])
                    found.add(("xy"[axis], value, path.stroke))
    return sorted(found)
