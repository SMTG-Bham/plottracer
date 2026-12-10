"""Find the plots in an image of several, such as the panels of a figure."""

import math
import re
import string
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal

import cv2
import numpy as np
import numpy.typing as npt

from .axes import Axes, _NoTicksError, _read_axes, _read_text, _Text
from .calibration import Point
from .digitize import AXIS_MARGIN, Image, _Box, _framed_area, ink_mask

_LINE_LENGTH = 0.1  # axis lines span this fraction of the image's shorter side or more
_LABEL_REACH = 0.25  # a label lies this fraction of its axes' size from their corner
_LINED_UP = 0.05  # boxes whose ends lie this fraction of their size apart line up
_DOMINANT = 4  # a plot's box is this many times a legend frame's area beside it
_TICK_RUN = 2  # tick marks run on this many columns or more from a plot's box
_LABEL_PAD = 2  # tick labels lie within this many times their marks' length
# A label, such as (a), a), a. or a, or a character or none in brackets, as
# OCR reads some labels, such as (c) as ().
_LABEL = re.compile(r"[(\[]?([a-z])[)\].]?|[(\[]\S?[)\]]", re.IGNORECASE)
_MISREAD = {"b": "p", "d": "p"}  # OCR reads the labels (b) and (d) as (p)


@dataclass(frozen=True, slots=True, eq=False)
class Panel:
    """A plot in an image of one or more, such as a panel of a figure.

    Pixel positions in a panel are measured from the bottom-left corner of
    its image, as in any image, so add ``offset`` to place them in the whole
    image.

    Attributes:
        label: The letter of the panel's label, such as ``a`` for (a), or
            None if it has none that could be read, or is an inset.
        image: The panel's part of the whole image, in which to trace its
            curves: the whole image if it is the only panel, or else a part
            that runs up to the top and right of the panel's axes, as the
            image beyond them belongs to other panels. Its label is painted
            over in the background colour, inside its axes, as it is usually
            drawn in a curve's colour. An inset's part lies inside the axes
            of the panel it is an inset of, and runs up to the top and right
            of its own.
        offset: The pixel position, in the whole image, of the bottom-left
            corner of ``image``.
        axes: The panel's axes, in pixels of ``image``.
        inset_of: The panel inside whose axes this one is drawn, as an inset,
            or None if it is not an inset.
    """

    label: str | None
    image: Image
    offset: Point
    axes: Axes
    inset_of: Panel | None = None
    texts: tuple[_Text, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class _Piece:
    """A plot's part of an image of several, and the text read in it.

    Attributes:
        box: The box around the plot's axes, in the whole image, or an
            inset's in the image of its plot.
        part: The plot's part of that image, as ``_parts`` finds it.
        image: The image of the part.
        texts: The lines of text in the part, less the labels of other plots.
        label: The plot's label, or None if it has none.
    """

    box: _Box
    part: _Box
    image: Image
    texts: list[_Text]
    label: _Text | None

    @property
    def inside(self) -> _Box:
        """Return the box around the plot's axes, measured in its part."""
        return self.box.within(self.part)

    @property
    def traced(self) -> Image:
        """Return the image in which to trace the plot's curves, as ``Panel`` has it."""
        inside = self.inside
        painted = _painted(self.image, self.label, inside)
        return painted[inside.top :, : inside.right]


def read_panels(image: Image) -> list[Panel]:
    """Find the plots in an image, such as the panels of a figure, and read their axes.

    The plots are found by their axes, as ``_boxes`` finds them: a horizontal
    and a vertical axis line that meet, as frames do too. An image with one,
    or none, such as a plot without axis lines, is one plot, whose axes are
    read from the whole image, as ``read_axes`` reads them.

    In an image of several, each plot's axes are read from its part of the
    image, as ``_parts`` finds it, which holds its tick labels and titles
    but no other plot's axes. Each plot's label, such as (a), is the text
    nearest the top-left corner of its axes written as a letter, as
    ``_label`` finds it, and the labels of other plots in its part are not
    read as its titles. OCR misreads labels, such as (b) as (p), or misses
    them, but plots are labelled in reading order, so the letters read are
    taken for the alphabet in that order if most of them are, as
    ``_in_sequence`` finds. A plot with an axis whose ticks are labelled
    only on a plot beside it, as plots that share an axis often are, takes
    that axis from the plot, as ``_read_sharing`` reads it. A plot whose axes
    cannot be read, such as a colour bar, is left out with a warning. If
    none of them can be read, and one box is far larger than the others, as
    ``_one_dominant`` finds, the others may be no plots' axes, such as a
    legend's frame beside the axes of one plot, and the image is read as
    one plot, with a warning, if it can be.

    Each plot's label is painted over in the background colour, inside its
    axes, in the image of the plot in which its curves are traced, so it is
    not traced as part of a curve of the same colour.

    A plot drawn inside another's axes, in a frame, as an inset is, is a
    plot of its own, read from its part of the other's plot area, as
    ``_insets`` finds it, while it is painted out of the other's when its
    curves are traced. A frame whose axes cannot be read, such as a
    legend's, is no plot, and is left out without a warning.

    The text is read with RapidOCR, which the ``ocr`` extra installs.

    Args:
        image: Colour image of one or more plots.

    Returns:
        The plots, in reading order: in rows from the top, each from the
        left, and each followed by its insets, in reading order too.

    Raises:
        ModuleNotFoundError: If the ``ocr`` extra is not installed.
        ValueError: If the image is one plot whose axes cannot be read, as
            for ``read_axes``, or the axes of none of its plots can be read.
    """
    ink = ink_mask(image)
    boxes = _in_order(_boxes(ink))
    if len(boxes) <= 1:
        return _one_plot(image, boxes[0] if boxes else None)

    pieces = [
        _piece(image, box, part, boxes)
        for box, part in zip(boxes, _parts(ink > 0, boxes), strict=True)
    ]
    # Read the plots left unread again while more are read, as a plot can
    # share an axis with one read after it.
    read: dict[int, Axes] = {}
    errors: dict[int, ValueError] = {}
    unread = list(range(len(pieces)))
    while unread:
        errors = {}
        for index in unread:
            try:
                read[index] = _read_sharing(pieces[index], pieces, read)
            except ValueError as error:
                errors[index] = error
        if len(errors) == len(unread):
            break
        unread = list(errors)
    if not read and _one_dominant(boxes):
        # The small boxes may be no plots' axes, such as a legend's frame
        # beside one plot, whose part they cut short of its tick labels.
        try:
            plots = _one_plot(image, None)
        except ValueError:
            pass
        else:
            warnings.warn(
                f"read the image as one plot, as none of the {len(boxes)} panels "
                "found could be read, the others smaller than one, as a legend's "
                "frame is",
                stacklevel=2,
            )
            return plots
    height = image.shape[0]
    for index, problem in sorted(errors.items()):
        box = pieces[index].box
        named = f"({letter}) " if (letter := _letter(pieces[index].label)) else ""
        msg = (
            f"left out the panel {named}at {box.left},{height - box.bottom}, "
            f"as its axes cannot be read: {problem}"
        )
        warnings.warn(msg, stacklevel=2)
    if not read:
        msg = f"cannot read the axes of any of the {len(boxes)} panels found"
        raise ValueError(msg)
    found = sorted(read)
    letters = _in_sequence([_letter(pieces[index].label) for index in found])
    plots = []
    for letter, index in zip(letters, found, strict=True):
        piece = pieces[index]
        offset = (piece.part.left, height - piece.part.bottom)
        texts = [text for text in piece.texts if text != piece.label]
        panel = Panel(letter, piece.traced, offset, read[index], texts=tuple(texts))
        plots += [panel, *_insets(panel, texts)]
    return plots


def _piece(image: Image, box: _Box, part: _Box, boxes: Sequence[_Box]) -> _Piece:
    """Read the text in a plot's part of an image of several, and find its label.

    The labels of the other plots, by their boxes, are left out of the text:
    the label of a plot below, above its axes, as matplotlib draws a title,
    lies in the part, below the x-axis tick labels, where it could be taken
    for the x-axis title.
    """
    piece = image[part.top : part.bottom, part.left : part.right]
    height = piece.shape[0]
    texts = _read_text(piece)
    others = {
        _label(texts, other.within(part), height) for other in boxes if other != box
    }
    texts = [text for text in texts if text not in others]
    return _Piece(box, part, piece, texts, _label(texts, box.within(part), height))


def _one_dominant(boxes: Sequence[_Box]) -> bool:
    """Return whether one box is ``_DOMINANT`` times the area of every other.

    A plot's axes and a legend's frame beside them are such boxes, while
    the panels of a figure are mostly alike in size.
    """
    areas = sorted(
        ((box.bottom - box.top) * (box.right - box.left) for box in boxes), reverse=True
    )
    return areas[0] >= _DOMINANT * areas[1]


def _one_plot(image: Image, box: _Box | None) -> list[Panel]:
    """Read an image as one plot, with its insets, as ``read_panels`` does.

    ``box`` is the box around the plot's axes, beside which its label lies,
    or None if it is not known.
    """
    texts = _read_text(image)
    axes = _read_axes(image, texts)
    label = _label(texts, box, image.shape[0]) if box else None
    painted = _painted(image, label, box) if box else image
    panel = Panel(
        _letter(label),
        painted,
        (0, 0),
        axes,
        texts=tuple(t for t in texts if t != label),
    )
    return [panel, *_insets(panel, [text for text in texts if text != label])]


def _insets(panel: Panel, texts: Sequence[_Text]) -> list[Panel]:
    """Return the insets of a plot, each read as a plot of its own.

    An inset is a frame in the plot area whose axes can be read. The frames
    are those that ``_framed_area`` finds, which are painted out when the
    plot's curves are traced. A frame whose axes cannot be read, such as a
    legend's, or an inset's without tick labels, just stays painted out,
    without a warning, and frames inside another, such as an inset's
    legend, belong to that one.

    Each inset is read from its part of the plot area, found as ``_parts``
    finds the part of each plot in an image of several, so it holds the
    inset's tick labels and titles but no other inset's axes, and its image,
    in which to trace its curves, runs up to the top and right of its frame.
    Its text is that of ``texts``, read in the plot's image and measured in
    it, that lies in the part, as reading the part again would take about as
    long as reading the plot.

    Returns:
        The insets, in reading order.
    """
    try:
        area, frames = _framed_area(panel.image, panel.axes.calibration.origin)
    except ValueError:
        return []  # the axes leave no plot area
    frames = _in_order(_outermost(frames))
    ink = ink_mask(panel.image)[area.top : area.bottom, area.left : area.right] > 0
    height = panel.image.shape[0]
    insets = []
    for frame, inside in zip(frames, _parts(ink, frames), strict=True):
        part = inside.placed(area)
        piece = _Piece(
            frame.placed(area),
            part,
            panel.image[part.top : part.bottom, part.left : part.right],
            _in_part(texts, part, height),
            None,
        )
        try:
            axes = _read_axes(piece.image, piece.texts)
        except ValueError:
            continue  # a legend, say
        offset = (panel.offset[0] + part.left, panel.offset[1] + height - part.bottom)
        insets.append(
            Panel(None, piece.traced, offset, axes, panel, tuple(piece.texts))
        )
    return insets


def _in_part(texts: Sequence[_Text], part: _Box, height: int) -> list[_Text]:
    """Return the texts whose middles lie in a part of an image, measured in it.

    ``height`` is that of the image, to measure the part from the bottom.
    """
    bottom = height - part.bottom
    return [
        replace(
            text,
            left=text.left - part.left,
            bottom=text.bottom - bottom,
            right=text.right - part.left,
            top=text.top - bottom,
        )
        for text in texts
        if part.left <= text.x < part.right and bottom <= text.y < height - part.top
    ]


def _read_sharing(
    piece: _Piece, pieces: Sequence[_Piece], read: Mapping[int, Axes]
) -> Axes:
    """Read a plot's axes, taking an axis without tick labels from a plot sharing it.

    Plots that share an axis, such as a column of plots sharing the x-axis,
    often label its ticks on only one of them, such as the lowest. An axis of
    the plot without tick labels is taken from the plot read nearest it that
    lines up with it along that axis, as ``_sharing`` finds it: the ticks of
    that plot are placed beside the plot's own axis as tick labels, as
    ``_shared_labels`` places them, and read with the plot's other labels,
    and the axis takes that plot's title too.

    Args:
        piece: The plot's part of the image.
        pieces: The parts of all the plots in the image.
        read: The axes of the plots read so far, by their place in ``pieces``.

    Raises:
        ValueError: If the axes cannot be read, as for ``read_axes``, or an
            axis without tick labels is shared with no plot read.
    """
    labels: list[_Text] = []
    titles: dict[str, str | None] = {}
    while True:
        try:
            # Shared ticks come from another panel in the original image.
            axes = _read_axes(piece.image, [*piece.texts, *labels], retry_small=False)
        except _NoTicksError as error:
            index = _sharing(piece, error.axis, pieces, read)
            if index is None or error.axis in titles:
                raise
            shared = read[index]
            labels += _shared_labels(piece, pieces[index], shared, error.axis)
            titles[error.axis] = shared.x_title if error.axis == "x" else shared.y_title
        else:
            return replace(
                axes,
                x_title=titles.get("x", axes.x_title),
                y_title=titles.get("y", axes.y_title),
            )


def _sharing(
    piece: _Piece, axis: str, pieces: Sequence[_Piece], read: Mapping[int, Axes]
) -> int | None:
    """Return the plot read nearest a plot that lines up with it along an axis.

    Along the x-axis, plots line up in a column, as plots sharing it do: the
    left and right ends of their boxes lie within ``_LINED_UP`` of the
    plot's width of its own, which allows for tick marks at a box's corner.
    Along the y-axis, they line up in a row likewise.

    Returns:
        The plot's place in ``pieces``, or None if no plot read lines up.
    """
    box = piece.box
    if axis == "x":
        reach = _LINED_UP * (box.right - box.left)
        ends = [
            (other.box.left - box.left, other.box.right - box.right) for other in pieces
        ]
        distances = [abs(other.box.top - box.top) for other in pieces]
    else:
        reach = _LINED_UP * (box.bottom - box.top)
        ends = [
            (other.box.top - box.top, other.box.bottom - box.bottom) for other in pieces
        ]
        distances = [abs(other.box.left - box.left) for other in pieces]
    lined_up = [
        index
        for index in read
        if abs(ends[index][0]) <= reach and abs(ends[index][1]) <= reach
    ]
    return min(lined_up, key=distances.__getitem__, default=None)


def _shared_labels(piece: _Piece, other: _Piece, axes: Axes, axis: str) -> list[_Text]:
    """Return tick labels for an axis of a plot, from the ticks of a plot sharing it.

    Each tick of the other plot's axis, ``axes``, gives a label, placed in
    the plot's part of the image where the tick lies in the whole image, just
    beyond the plot's box: below it for the x-axis, and left of it for the
    y-axis, ending at the box. The labels are squares as tall as the other
    plot's lines of text, by their median, and their texts are the ticks'
    values, written as ``_written`` writes them.
    """
    size = float(np.median([text.top - text.bottom for text in other.texts]))
    inside = piece.inside
    if axis == "x":
        shift = other.part.left - piece.part.left
        top = piece.image.shape[0] - inside.bottom
        return [
            _Text(
                _written(value),
                x + shift - size / 2,
                top - size,
                x + shift + size / 2,
                top,
            )
            for x, value in axes.x_ticks
        ]
    # Heights are measured from the bottom of each part.
    shift = piece.part.bottom - other.part.bottom
    return [
        _Text(
            _written(value),
            inside.left - size,
            y + shift - size / 2,
            inside.left,
            y + shift + size / 2,
        )
        for y, value in axes.y_ticks
    ]


def _written(value: float) -> str:
    """Return a number written as digits and a power of ten, such as 25e-2 for 0.25.

    It has neither a decimal point nor a comma, so that it reads alike with
    either, and does not sway which a plot's labels are read with.
    """
    sign, digits, exponent = Decimal(repr(value)).as_tuple()
    return f"{'-' * sign}{''.join(map(str, digits))}e{exponent}"


def _boxes(ink: npt.NDArray[np.uint8]) -> list[_Box]:
    """Find the boxes around the axes of the plots in an image, by their lines.

    A plot's axes are a horizontal line and a vertical one, each at least
    ``_LINE_LENGTH`` of the image's shorter side long, that meet, with the
    other lines that meet them, such as the rest of a frame, or grid lines.
    The box around them takes in the tick marks that run on from the lines
    at the corners. Boxes within another's, such as an inset's, or a
    legend's with square corners, are left out, as ``_insets`` finds the
    insets of each plot among the frames painted out of its plot area.
    """
    # An odd length, as OpenCV shifts what an even one keeps by a pixel.
    length = round(_LINE_LENGTH * min(ink.shape)) | 1
    horizontal, vertical = (
        cv2.morphologyEx(
            ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, shape)
        )
        for shape in ((length, 1), (1, length))
    )
    _, pieces, stats, _ = cv2.connectedComponentsWithStats(
        cv2.bitwise_or(horizontal, vertical)
    )
    both = set(np.unique(pieces[horizontal > 0])) & set(np.unique(pieces[vertical > 0]))
    return _outermost(
        [
            _Box(int(top), int(top + rows), int(left), int(left + columns))
            for left, top, columns, rows, _ in stats[sorted(both)]
        ]
    )


def _outermost(boxes: Sequence[_Box]) -> list[_Box]:
    """Return the boxes that lie within no other."""
    return [
        box
        for box in boxes
        if not any(other is not box and other.holds(box) for other in boxes)
    ]


def _in_order(boxes: Sequence[_Box]) -> list[_Box]:
    """Return boxes in reading order: in rows from the top, each from the left.

    A box is in the row of the topmost box above it if its top lies above
    that box's middle, so a tall box beside two short ones comes before both.
    """
    rows: list[list[_Box]] = []
    for box in sorted(boxes, key=lambda box: box.top):
        if rows and 2 * box.top < rows[-1][0].top + rows[-1][0].bottom:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [box for row in rows for box in sorted(row, key=lambda box: box.left)]


def _parts(ink: npt.NDArray[np.bool_], boxes: Sequence[_Box]) -> list[_Box]:
    """Return the part of the image in which to read the axes of each plot.

    A plot's part runs to the edges of the image, but no further than
    ``AXIS_MARGIN`` short of the boxes of the plots above, below and left of
    it, so it holds all its tick labels and titles, including the last
    x-axis tick label, which can stick out right of its axes, and text above
    them, such as a scale factor. It also holds text of the plots around it,
    such as the x-axis tick labels and title of the plot above, which lie
    neither below its x-axis tick labels nor left of its y-axis ones, where
    its titles are read. Between it and a plot on its right, the parts meet
    as ``_between`` shares out the text between them, so that plot's y-axis
    tick labels are not read as its second y-axis, nor its second y-axis's
    tick labels as that plot's y-axis.
    """
    height, width = ink.shape
    parts = []
    for box in boxes:
        top, bottom, left, right = 0, height, 0, width
        for other in boxes:
            across = other.left < box.right and box.left < other.right
            level = other.top < box.bottom and box.top < other.bottom
            if across and other.bottom <= box.top:
                top = max(top, min(other.bottom + AXIS_MARGIN, box.top))
            elif across and box.bottom <= other.top:
                bottom = min(bottom, max(other.top - AXIS_MARGIN, box.bottom))
            elif level and other.right <= box.left:
                left = max(left, _between(ink, other, box)[1])
            elif level and box.right <= other.left:
                right = min(right, _between(ink, box, other)[0])
        parts.append(_Box(top, bottom, left, right))
    return parts


def _between(ink: npt.NDArray[np.bool_], box: _Box, other: _Box) -> tuple[int, int]:
    """Return where the parts of a plot and of the plot on its right end and start.

    The text between them is the other plot's, from the first column with
    ink in the rows that both span, past any ink that runs on from the box,
    such as its frame, unless the box has tick marks on its right, ink
    running on ``_TICK_RUN`` columns or more, and text within
    ``_LABEL_PAD`` times their length of them: that is the plot's second
    y-axis's tick labels, and its title, if it has one, which run on to the
    widest gap after them, wider than the one before them, as panels lie
    further apart than an axis's title from its labels; and the other
    plot's part starts after it. Otherwise the
    other plot's part starts ``AXIS_MARGIN`` right of the box.
    """
    rows = slice(max(box.top, other.top), min(box.bottom, other.bottom))
    inked = ink[rows, box.right : other.left].any(axis=0)
    start = len(inked) if inked.all() else int(np.argmin(inked))
    ahead = np.flatnonzero(inked[start:])
    if not len(ahead):
        return box.right + len(inked), min(box.right + AXIS_MARGIN, other.left)
    text = start + int(ahead[0])
    pad = text - start
    if start < _TICK_RUN or pad > _LABEL_PAD * start:
        return box.right + text, min(box.right + AXIS_MARGIN, other.left)
    gaps = np.flatnonzero(~inked[text:])
    runs = np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1)
    wide = [run for run in runs if len(run) > pad]
    widest = max(wide, key=len) if wide else None
    end = (
        box.right + text + (int(widest[0]) if widest is not None else len(inked) - text)
    )
    return end, end


def _label(texts: Sequence[_Text], box: _Box, height: int) -> _Text | None:
    """Return the label of a plot, or None if it has none.

    The label is the text nearest the top-left corner of the plot's box, by
    its middle, written as a label, as ``_LABEL`` matches, and lying within
    ``_LABEL_REACH`` of the box's width and height of that corner, as labels
    lie inside the axes, above them or left of them. ``height`` is that of
    the image, to measure the box in pixels from the bottom.
    """
    corner = (box.left, height - box.top)
    reach = (
        _LABEL_REACH * (box.right - box.left),
        _LABEL_REACH * (box.bottom - box.top),
    )
    labels = [
        text
        for text in texts
        if _LABEL.fullmatch(text.plain)
        and abs(text.x - corner[0]) <= reach[0]
        and abs(text.y - corner[1]) <= reach[1]
    ]
    return min(
        labels, key=lambda label: math.dist((label.x, label.y), corner), default=None
    )


def _letter(label: _Text | None) -> str | None:
    """Return the letter of a label, or None if it has none that can be read."""
    match = _LABEL.fullmatch(label.plain) if label else None
    return match[1] if match else None


def _in_sequence(letters: Sequence[str | None]) -> list[str | None]:
    """Return the letters of plots' labels, or of the alphabet if most are those.

    The letters, of the plots in reading order, are None where no label was
    read. Plots are labelled in reading order, so if more than half the
    letters read are those of the alphabet in that order, ignoring case, or
    letters that OCR misreads them as, each plot takes its letter of the
    alphabet, as a capital if most of those read are. Otherwise a letter
    read for more than one plot is dropped.
    """
    alphabet = string.ascii_lowercase
    if len(letters) <= len(alphabet):
        expected = alphabet[: len(letters)]
        matched = [
            letter
            for letter, wanted in zip(letters, expected, strict=True)
            if letter is not None
            and letter.lower() in {wanted, _MISREAD.get(wanted, wanted)}
        ]
        if 2 * len(matched) > len(letters) - letters.count(None):
            capitals = 2 * sum(letter.isupper() for letter in matched) > len(matched)
            return list(expected.upper() if capitals else expected)
    counts = Counter(letters)
    return [letter if counts[letter] == 1 else None for letter in letters]


def _painted(image: Image, text: _Text | None, box: _Box) -> Image:
    """Return an image with a text's box painted in its median colour, if any.

    Only the part of the text's box inside a plot's box, ``AXIS_MARGIN``
    clear of its edges, is painted, as the box of a label inside the axes
    can take in their lines, which mark where the plot area ends.
    """
    if text is None:
        return image
    height = image.shape[0]
    top = max(height - math.ceil(text.top), box.top + AXIS_MARGIN)
    bottom = min(height - math.floor(text.bottom), box.bottom - AXIS_MARGIN)
    left = max(math.floor(text.left), box.left + AXIS_MARGIN)
    right = min(math.ceil(text.right), box.right - AXIS_MARGIN)
    painted = image.copy()
    painted[top : max(bottom, top), left : max(right, left)] = np.median(
        image.reshape(-1, 3), axis=0
    )
    return painted
