"""Command-line interface."""

import argparse
import contextlib
import csv
import io
import itertools
import math
import os
import re
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TextIO

import cv2
import numpy as np
import numpy.typing as npt

from . import (
    __version__,
    annotations,
    class_view,
    dates,
    interactive,
    legends,
    metadata,
)
from .axes import SMALL_IMAGE, Axes, _Text
from .calibration import MIN_POINTS, Calibration, Point, _fit_axis
from .classification import classify, legend_objects, reference_objects
from .digitize import (
    FILLED,
    STYLES,
    Colour,
    Image,
    Series,
    Style,
    _area_colours,
    _greyscale,
    _left_out,
    _stroke_ranges,
    axes_corner,
    find_error_bars,
    find_marker_error_bars,
    find_marker_series,
    load_image,
    remove_grid,
    series_and_markers,
    trace_areas,
    trace_bars,
    trace_curves,
    trace_series,
)
from .errorbars import ErrorBars
from .level import LEVEL_THRESHOLD, Levelling, level_image
from .masks import painted
from .panels import Panel, read_panels
from .pdf import (
    PREVIEW_SCALE,
    Box,
    Drawing,
    _fill_colours,
    _fills,
    find_pdf_error_bars,
    find_pdf_markers,
    find_pdf_series,
    legend_panels,
    load_pdf,
    pdf_legend,
    pdf_references,
    read_panel_axes,
    read_pdf_axes,
    remove_pdf_grid,
    render_pdf,
    split_panels,
    trace_pdf_areas,
    trace_pdf_bars,
    trace_pdf_curves,
    trace_pdf_series,
)
from .plot_objects import PlotObject, without_objects
from .postscript import load_postscript
from .svg import load_svg, render_svg

type TraceRanges = list[dict[Point, Point]]

type Ring = tuple[Point, int, Colour]
"""A ring to draw in the preview: its centre, its radius and its colour."""

PLACE_PIXELS = 5
"""Pixels across which the x positions of markers are rounded, when printed."""

BOUNDS = ("y_low", "y_high", "x_low", "x_high")
"""The columns that --error-bars adds to the CSV, after x and y."""

_SNIFF = 4096  # a file that is not named as one is an SVG file by this many bytes
_FIGURES = 6  # significant figures written in the CSV
_MOST_FIGURES = 15  # at most, for an axis with an offset; a double holds about 16
_CAP = 3  # an error bar's cap runs this many pixels each side of it in the preview
_AXIS_INK = 64  # a curve this far from the colour of a y-axis or less is drawn like it
_BYTES_PER_PIXEL = 100  # about the most memory reading an image takes per pixel
_MEMINFO = Path("/proc/meminfo")  # where Linux says how much memory is available
_XY = ("x", "y")  # the columns of every curve's rows, before any bounds
_WORD = re.compile(r"\w+")

SERIES_COLOURS: list[Colour] = [  # matplotlib's, to draw series of markers in
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
]


@dataclass(frozen=True, slots=True)
class _Selector:
    """The curve that a -c option picks.

    Attributes:
        colour: The colour of the curve.
        style: The style it is drawn in, or None for every curve of the
            colour, as one.
        number: Which of the curves of that colour and style it is, from 1,
            longest first.
    """

    colour: Colour
    style: Style | None = None
    number: int = 1


@dataclass(frozen=True, slots=True, eq=False)
class _Plot:
    """A plot to trace: the whole image, or one of its panels.

    Attributes:
        name: The name of the panel, the letter of its label or its number,
            or None if the image is one plot; an inset's is named after its
            panel, such as a_inset, or inset in an image of one plot.
        image: The plot's image, in which to trace its curves.
        offset: The pixel position, in the whole image, of the bottom-left
            corner of ``image``.
        calibration: The map from pixels of ``image`` to data.
        pixels: The pixel position of each reference point or tick, to ring
            in the preview.
        columns: The names of the x and y columns: the axis titles, or x and
            y.
        axes: The axes read, or None if calibrated by reference points.
        texts: The text read in the plot, or None if none was read.
        right: The map from pixels of ``image`` to data for curves plotted
            against a second y-axis, on the right, or None if there is none.
    """

    name: str | None
    image: Image
    offset: Point
    calibration: Calibration
    pixels: list[Point]
    columns: tuple[str, str]
    axes: Axes | None = None
    texts: tuple[_Text, ...] | None = None
    right: Calibration | None = None


@dataclass(frozen=True, slots=True, eq=False)
class _Table:
    """The data rows and labels from one plot, ready to write as CSV.

    ``columns`` names the x and y columns, and a third for the curves
    plotted against a second y-axis, on the right, if any are, as ``sides``
    says of each curve; ``figures`` gives the significant figures of each.
    ``dates`` says whether x is a date, and ``categories`` names the
    categories along x, if it is one's number, as ``_at_categories`` writes
    the curves.
    """

    source: str | None
    panel: str | None
    columns: tuple[str, ...]
    curves: Sequence[npt.NDArray[np.float64]]
    ranges: TraceRanges | None = None
    names: tuple[str | None, ...] = ()
    figures: tuple[int, ...] = (_FIGURES, _FIGURES)
    sides: tuple[bool, ...] = ()
    dates: bool = False
    categories: tuple[str, ...] = ()


@dataclass
class _PagePreview:
    """Page coordinates from every panel of a vector preview."""

    curves: list[npt.NDArray[np.float64]] = field(default_factory=list)
    colours: list[Colour] = field(default_factory=list)
    rings: list[Ring] = field(default_factory=list)
    objects: list[PlotObject] = field(default_factory=list)


_INPUT_ERRORS = (
    ImportError,
    OSError,
    ValueError,
    ArithmeticError,
    MemoryError,
    cv2.error,
)
"""The errors that end the reading of one input, as an ``error:`` line."""


def _described(error: BaseException) -> str:
    """Return the message for an error, saying what it is if it has none."""
    if isinstance(error, MemoryError):
        return f"out of memory{': ' if str(error) else ''}{error}"
    if isinstance(error, ArithmeticError):
        return f"cannot compute: {error}"
    return str(error)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: The arguments, excluding the program name. Defaults to
            ``sys.argv[1:]``.

    Returns:
        The exit status.
    """
    parser = _build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    arguments = parser.parse_intermixed_args(raw)
    arguments.argv = raw
    if arguments.axes_from and arguments.points:
        parser.error("choose --axes-from or -p")
    if arguments.locations and not arguments.points:
        parser.error("give the reference points of the -l locations with -p")
    if 0 < len(arguments.points) < MIN_POINTS:
        parser.error(f"give at least {MIN_POINTS} reference points with -p")
    if error := _scales_error(arguments):
        parser.error(error)
    thresholds = dict(arguments.symlog)
    arguments.thresholds = (thresholds.get("x"), thresholds.get("y"))
    if arguments.points2 and not arguments.points:
        parser.error("give the reference points of the left y-axis with -p, too")
    if arguments.locations2 and not arguments.points2:
        parser.error("give the reference points of the -l2 locations with -p2")
    if len(arguments.points2) == 1:
        parser.error("give at least 2 reference points with -p2")
    if arguments.log_y2 and not arguments.points2:
        parser.error("--log-y2 needs -p2")
    arguments.dates = any(
        isinstance(x, dates.Day) for x, _ in (*arguments.points, *arguments.points2)
    ) or bool(arguments.axes_from and metadata.recorded_dates(arguments.axes_from))
    if error := _dates_error(arguments) or _filled_error(arguments):
        parser.error(error)
    sources = arguments.images
    if len(sources) == 1 and (
        error := _input_error(_input_kind(Path(sources[0])), arguments)
    ):
        parser.error(error)
    try:
        return _run(arguments, _protected_paths(arguments, parser))
    except _INPUT_ERRORS as failure:
        print(f"plottracer: error: {_described(failure)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _protected_paths(
    arguments: argparse.Namespace, parser: argparse.ArgumentParser
) -> set[Path]:
    """Protect the sources and metadata from all generated filenames."""
    inputs = {Path(source).resolve() for source in arguments.images}
    outputs = {
        "-o": arguments.output,
        "--preview": arguments.preview,
        "--classes": arguments.classes,
        "--metadata": arguments.metadata,
    }
    if arguments.axes_from:
        inputs.add(arguments.axes_from.resolve())
    destinations: dict[Path, str] = {}
    for option, path in outputs.items():
        if path is None:
            continue
        resolved = path.resolve()
        if resolved in inputs:
            what = (
                "calibration"
                if arguments.axes_from and resolved == arguments.axes_from.resolve()
                else "image"
            )
            parser.error(f"{option} would overwrite the {what}")
        if resolved in destinations:
            parser.error(f"{destinations[resolved]} and {option} name the same file")
        destinations[resolved] = option
    if arguments.metadata:
        inputs.add(arguments.metadata.resolve())
    return inputs


def _scales_error(arguments: argparse.Namespace) -> str | None:
    """Return why --log or --symlog cannot be given so, if they can't."""
    if arguments.log and not arguments.points:
        return (
            "--log needs -p; plottracer finds logarithmic axes itself when reading them"
        )
    axes = [axis for axis, _ in arguments.symlog]
    if axes and not arguments.points:
        return (
            "--symlog needs -p; plottracer finds symlog axes itself when reading them"
        )
    if len(set(axes)) < len(axes):
        return "give --symlog once for each axis"
    if both := sorted(set(axes) & set(arguments.log)):
        return f"the {both[0]}-axis cannot be both --log and --symlog"
    if "x" in axes and any(
        isinstance(x, dates.Day) for x, _ in (*arguments.points, *arguments.points2)
    ):
        return "--symlog x cannot be used with dates"
    return None


def _dates_error(arguments: argparse.Namespace) -> str | None:
    """Return why reference points given as dates cannot be so, if they can't."""
    dated = [
        isinstance(x, dates.Day) for x, _ in (*arguments.points, *arguments.points2)
    ]
    if any(dated) and not all(dated):
        return "give the x of every -p and -p2 point as a date, or of none"
    if any(dated) and "x" in arguments.log:
        return "--log x cannot be used with dates"
    return None


def _filled_error(arguments: argparse.Namespace) -> str | None:
    """Return why the options for bars and areas cannot be given so, if they can't."""
    if arguments.error_bars and _filling(arguments):
        return "--error-bars reads markers; bars and areas have bounds of their own"
    if arguments.stacked and not _filling(arguments):
        return "--stacked needs --bars, --areas, or -c with :bars or :area"
    return None


def _input_error(kind: str, arguments: argparse.Namespace) -> str | None:
    """Return the reason a file cannot use the given options, if any."""
    if arguments.figure and kind in {"image", "svg"}:
        return "--figure chooses a captioned figure on a PDF page or in EPS, PS or AI"
    if arguments.page and kind == "svg":
        return "--page chooses a page of a PDF file; an SVG file has only one"
    if (arguments.page or arguments.box) and kind == "image":
        return "--page and --box choose what to read in a PDF, SVG, EPS, PS or AI file"
    if arguments.level is not None and kind != "image":
        return "--level and --no-level level images, not PDF, SVG, EPS, PS or AI files"
    return None


def _run(options: argparse.Namespace, inputs: set[Path]) -> int:
    """Collect tables from successful inputs, reusing clicks and series choices."""
    batch = len(options.images) > 1
    records: list[metadata.InputRecord] = []
    visual_outputs = [path for path in (options.preview, options.classes) if path]
    if batch:
        for path in visual_outputs:
            path.mkdir(parents=True, exist_ok=True)
    previews = set() if batch else {path.resolve() for path in visual_outputs}
    selections: dict[str | None, list[_Selector]] = {}
    tables: list[_Table] = []
    status = 0
    for source in options.images:
        arguments = argparse.Namespace(**vars(options))
        arguments.image = Path(source)
        arguments.kind = _input_kind(arguments.image)
        arguments.source = source if batch else None
        arguments.selections = selections.copy()
        arguments.measured = {}
        arguments.legend = []
        arguments.legend_names = ()
        arguments.keys = [f"{x:g},{y:g}" for x, y in options.markers]
        arguments.saved_annotations = None
        arguments.saved_legend = None
        arguments.calibration_source = "points" if options.locations else "clicked"
        arguments.record = (
            _start_record(arguments, source) if options.metadata else None
        )
        if arguments.record:
            records.append(arguments.record)
        try:
            _check_exists(arguments.image, source)
            if arguments.record:
                arguments.record.sha256 = metadata.digest(arguments.image)
            if batch:
                _prepare_batch_input(arguments, options, previews, inputs)
            tables.extend(_dated_tables(arguments, dated=options.dates))
            selections.update(arguments.selections)
            if arguments.record:
                _finish_record(arguments.record, arguments)
        except _INPUT_ERRORS as error:
            if arguments.record:
                arguments.record.error = _described(error)
                arguments.record.locations = list(arguments.locations)
                arguments.record.locations2 = list(arguments.locations2)
            if not batch and not options.metadata:
                raise
            prefix = f"{source}: " if batch else ""
            print(f"plottracer: {prefix}error: {_described(error)}", file=sys.stderr)
            status = 1
    if tables:
        _write(options.output, tables, inputs | previews)
    if options.metadata:
        metadata.save(options.metadata, options.argv, records)
    return status


def _check_exists(path: Path, source: str) -> None:
    """Report a missing input alike for every kind of file."""
    if not path.exists():
        msg = f"no such file: {source!r}"
        raise FileNotFoundError(msg)


def _prepare_batch_input(
    arguments: argparse.Namespace,
    options: argparse.Namespace,
    previews: set[Path],
    inputs: set[Path],
) -> None:
    """Validate input-specific options and choose a distinct preview destination."""
    if error := _input_error(arguments.kind, arguments):
        raise ValueError(error)
    for name in ("preview", "classes"):
        directory = getattr(options, name)
        if directory:
            path = _preview_path(directory, arguments.image, previews, suffix=name)
            if path.resolve() in inputs or (
                options.output and path.resolve() == options.output.resolve()
            ):
                raise ValueError(f"conflicting {name} path: {path}")
            setattr(arguments, name, path)


def _start_record(arguments: argparse.Namespace, source: str) -> metadata.InputRecord:
    """Retain original image coordinates before levelling or collecting clicks."""
    return metadata.InputRecord(
        source,
        arguments.kind,
        page=arguments.page,
        box=arguments.box,
        points=arguments.points,
        locations=list(arguments.locations),
        points2=arguments.points2,
        locations2=list(arguments.locations2),
        markers=arguments.markers,
        dates=arguments.dates,
    )


def _finish_record(record: metadata.InputRecord, arguments: argparse.Namespace) -> None:
    """Keep the options needed to repeat a single plot."""
    record.locations = list(arguments.locations)
    record.locations2 = list(arguments.locations2)
    if (
        record.plot_count == 1
        and len(record.plots) == 1
        and record.plots[0].panel is None
    ):
        extra: list[str] = []
        if arguments.log:
            extra.extend(("--log", arguments.log))
        for axis, threshold in arguments.symlog:
            extra.extend(("--symlog", f"{axis}={threshold!r}"))
        if arguments.no_annotations:
            extra.append("--no-annotations")
        if arguments.remove_grid:
            extra.append("--remove-grid")
        for mask in arguments.mask:
            extra.extend(("--mask", ",".join(map(str, mask))))
        if arguments.error_bars:
            extra.append("--error-bars")
        if arguments.trace_range:
            extra.append("--trace-range")
        if arguments.log_y2:
            extra.append("--log-y2")
        if arguments.stacked:
            extra.append("--stacked")
        record.reproduce = metadata.reproduce(record, arguments.metadata, extra)


def _preview_path(
    directory: Path, image: Path, used: set[Path], *, suffix: str = "preview"
) -> Path:
    """Choose a distinct preview name when inputs share their stem."""
    path = directory / f"{image.stem}.{suffix}.png"
    number = 1
    while path.resolve() in used:
        number += 1
        path = directory / f"{image.stem}.{number}.{suffix}.png"
    used.add(path.resolve())
    return path


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="plottracer",
        description="Recover curves from a plot image or a PDF, SVG, EPS, PS or AI "
        "drawing as CSV, with columns for x and y, and a series column for several "
        "curves. An image of several plots, such as the panels of a figure, gives "
        "a CSV for each when its axes are read.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "images",
        nargs="+",
        metavar="image",
        help="one or more plot images or vector drawings (PDF, SVG, EPS, PS or AI). "
        "Drawing coordinates are in points from the bottom-left corner. PDF, EPS, PS "
        "and AI need the pdf extra. PostScript-based files also need Ghostscript.",
    )
    parser.add_argument(
        "--page",
        type=_count,
        metavar="N",
        help="the page of a PDF, EPS, PS or AI drawing to read, from 1 (default: 1)",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--figure",
        metavar="LABEL",
        help="read a figure by its caption label (such as 2 or S1) "
        "on a PDF, EPS, PS or AI page",
    )
    selection.add_argument(
        "--box",
        type=_box,
        metavar="X0,Y0,X1,Y1",
        help="the left, bottom, right and top edges of the part of the drawing "
        "to read, in points (default: the whole page)",
    )
    parser.add_argument(
        "-p",
        "--point",
        dest="points",
        action="append",
        default=[],
        type=_reference,
        metavar="X,Y",
        help="data coordinates of a reference point, such as the origin or a "
        f"labelled tick; repeat for at least {MIN_POINTS} points (default: read "
        "the tick labels, and name the columns after the axis titles; raster inputs "
        "need the ocr extra)",
    )
    parser.add_argument(
        "-l",
        "--location",
        dest="locations",
        action="append",
        default=[],
        type=_point,
        metavar="X,Y",
        help="position of each reference point, in the same order, in pixels or "
        "page points from the bottom-left corner (default: click on them, then "
        "reuse the printed -l options)",
    )
    parser.add_argument(
        "--log",
        choices=["x", "y", "xy"],
        default="",
        help="the axes of the -p reference points that are logarithmic (default: "
        "neither)",
    )
    parser.add_argument(
        "--symlog",
        action="append",
        default=[],
        type=_symlog_option,
        metavar="AXIS=C",
        help="an axis of the -p reference points, x or y, that is symmetric "
        "logarithmic, as matplotlib's symlog scale draws one, linear within C of "
        "0; repeat for both",
    )
    parser.add_argument(
        "-p2",
        "--point2",
        dest="points2",
        action="append",
        default=[],
        type=_reference,
        metavar="X,Y",
        help="data coordinates of a reference point on the scale of a second "
        "y-axis, on the right, such as one of its labelled ticks, with -p for the "
        "left; repeat for at least 2 points",
    )
    parser.add_argument(
        "-l2",
        "--location2",
        dest="locations2",
        action="append",
        default=[],
        type=_point,
        metavar="X,Y",
        help="position of each -p2 reference point, in the same order, as -l "
        "gives those of -p (default: click on them)",
    )
    parser.add_argument(
        "--log-y2",
        action="store_true",
        help="the second y-axis of the -p2 reference points is logarithmic",
    )
    parser.add_argument(
        "--y2",
        dest="y2",
        action="append",
        default=[],
        type=_side,
        metavar="RRGGBB[:STYLE]|X,Y",
        help="a curve plotted against a second y-axis, on the right, picked as -c "
        "picks it, or as -m does by its legend key's position; repeat for each "
        "(default: tell from the colours of the axes and the legend)",
    )
    curves = parser.add_mutually_exclusive_group()
    curves.add_argument(
        "-n",
        "--series",
        type=_count,
        metavar="N",
        help="trace N curves, told apart by colour, then by style: in an image "
        "the most common colours first, in a vector drawing the longest curves first; "
        "then reuse the printed -c options (default: 1)",
    )
    curves.add_argument(
        "-c",
        "--colour",
        dest="colours",
        action="append",
        default=[],
        type=_selector,
        metavar="RRGGBB[:STYLE]",
        help="hexadecimal colour of a curve to trace, such as 1f77b4, taking "
        "every curve of that colour as one; follow it with a style, one of "
        f"{', '.join(STYLES)}, for the first curve of that colour drawn so, such "
        "as 000000:dashed, or with a number too for another, such as "
        "000000:solid2, or with area or bars for the edges of the area that the "
        "colour fills, or its bars; repeat for several curves",
    )
    curves.add_argument(
        "-m",
        "--marker",
        dest="markers",
        action="append",
        default=[],
        type=_point,
        metavar="X,Y",
        help="position of the marker in a series' legend key, in pixels or page "
        "points from the bottom-left corner; repeat for each series to find it by "
        "the shape and colour of its markers",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        metavar="FILE",
        help="CSV file to write (default: standard output); for an image of "
        "several panels, or with insets, one for each, named after the panel, "
        "such as out_a.csv or out_inset.csv for -o out.csv (default: standard "
        "output, with a panel column)",
    )
    parser.add_argument(
        "--classes",
        type=Path,
        metavar="IMAGE",
        help="save the detected object classes and colour key; "
        "with several inputs give a directory",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        metavar="IMAGE",
        help="also save a faded copy of the image with each recovered curve "
        "drawn in its colour; with several inputs give a directory",
    )
    parser.add_argument(
        "--no-annotations",
        action="store_true",
        help="keep plot text, arrows and brackets when tracing",
    )
    parser.add_argument(
        "--mask",
        type=_box,
        action="append",
        default=[],
        metavar="X0,Y0,X1,Y1",
        help="exclude this rectangle, in pixels or page points from the bottom left; "
        "repeat for more regions",
    )
    parser.add_argument(
        "--remove-grid", action="store_true", help="paint over grid lines first"
    )
    levelling = parser.add_mutually_exclusive_group()
    levelling.add_argument(
        "--level",
        type=_angle,
        metavar="DEGREES",
        help="the angle by which the image's axes are turned anticlockwise, or "
        "clockwise if negative, to turn it back by before reading it; -l and -m "
        "positions are in the image as given (default: find the angle from the "
        "image's long straight lines, and turn the image back if it is turned "
        f"{LEVEL_THRESHOLD:g}° or more)",
    )
    levelling.add_argument(
        "--no-level",
        dest="level",
        action="store_const",
        const=0.0,
        help="read the image as it is, for a plot drawn turned on purpose",
    )
    parser.add_argument(
        "--error-bars",
        action="store_true",
        help="also read the error bars of each marker, and add their bounds to "
        "the CSV as y_low and y_high columns, and x_low and x_high if any run "
        "across, in the plot's units",
    )
    filled = parser.add_mutually_exclusive_group()
    filled.add_argument(
        "--bars",
        action="store_true",
        help="with -n, read the colours that fill areas as bar charts, before the "
        "curves: each bar's middle and value, and its edges, as y_low, y_high, x_low "
        "and x_high columns",
    )
    filled.add_argument(
        "--areas",
        action="store_true",
        help="with -n, trace the colours that fill areas along their upper edges, "
        "before the curves, as area charts and bands draw them, with their lower "
        "and upper edges as y_low and y_high columns",
    )
    parser.add_argument(
        "--stacked",
        action="store_true",
        help="give each bar's and area's own height, less the layer below it, "
        "rather than where its top is drawn",
    )
    parser.add_argument(
        "--trace-range",
        action="store_true",
        help="add the measured lower and upper edges of each raster stroke to the CSV",
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        metavar="FILE",
        help="record input hashes, axes, series and a reproduction command as JSON",
    )
    parser.add_argument(
        "--axes-from",
        type=Path,
        metavar="FILE",
        help="reuse the ticks of a matching single-plot input from a metadata file",
    )
    return parser


def _digitize(arguments: argparse.Namespace) -> list[_Table]:
    """Write curves from an image, its panels or a vector drawing as CSV.

    A panel whose curves cannot be traced is left out, with a warning. With
    ``-m``, insets are left out, as the markers are those of one plot.

    An image whose axes are turned is levelled before it is read, as
    ``_level`` levels it, and the -l and -m positions, in the image as
    given, are turned with it. The preview is drawn on the image as given,
    with the curves and rings turned back onto it.
    """
    if arguments.kind != "image":
        return _digitize_drawing(arguments)
    given, levelling, plots = _plots(arguments)
    entries = (
        arguments.saved_legend
        if arguments.saved_legend is not None
        else legends.raster_entries(arguments.figure_image)
    )
    entries = legends.line_patterns(arguments.figure_image, entries)
    if arguments.record:
        arguments.record.region.legend = entries
    tables: list[_Table] = []
    curves: list[npt.NDArray[np.float64]] = []
    colours: list[Colour] = []
    rings: list[Ring] = []
    for index, found in enumerate(plots):
        arguments.legend = _plot_legend(found, entries)
        plot = plots[index] = _untitled(found, arguments.legend, arguments.record)
        if max(given.shape[:2]) <= SMALL_IMAGE:
            _print_resolution(plot)
        try:
            traced, traced_colours, marked, bars, ranges, sides = _trace(
                plot, arguments
            )
        except ValueError as error:
            if len(plots) == 1:
                raise
            called = f"panel {plot.name}" if plot.name else "the plot"
            message = f"left out {called}, as its curves cannot be traced"
            _notice(f"{message}: {error}", arguments.record)
            continue
        # Error bars through the markers traced, or the bounds of bars and areas
        aligned = bool(arguments.markers) or not arguments.error_bars
        calibrations = _calibrations(plot.calibration, plot.right, sides)
        columns, figures = _widened(plot.columns, plot.axes, sides)
        tables.append(
            _Table(
                arguments.source,
                plot.name,
                columns,
                _data(
                    calibrations,
                    traced,
                    bars,
                    aligned=aligned,
                    stacked=arguments.stacked,
                ),
                ranges,
                arguments.legend_names,
                figures,
                sides,
                dates=bool(plot.axes and plot.axes.x_dates),
                categories=plot.axes.x_categories if plot.axes else (),
            )
        )
        if arguments.record:
            _record_plot(
                arguments,
                tables[-1],
                (plot.calibration, plot.pixels, plot.axes, plot.right),
                plot.offset,
            )
        x, y = plot.offset
        curves += [curve + np.array([x, y]) for curve in traced]
        colours += traced_colours
        if bars is not None:  # drawn over the curves, in their colours
            dots = _bar_dots if arguments.error_bars else _shape_dots
            curves += dots(bars, (x, y))
            colours += traced_colours
        rings += [
            ((cx + x, cy + y), radius, colour) for (cx, cy), radius, colour in marked
        ]
    if not tables:
        msg = f"cannot trace the curves of any of the {len(plots)} panels"
        raise ValueError(msg)

    if arguments.classes:
        _raster_classes(arguments, plots, entries)
    if entries:
        _raster_legend_report(entries, plots, arguments)
    if arguments.preview:
        # Drawn on the image as given, so positions are turned back to it.
        curves = [levelling.back(curve) for curve in curves]
        centres = _as_points(levelling.back([centre for centre, _, _ in rings]))
        rings = [
            (centre, radius, colour)
            for centre, (_, radius, colour) in zip(centres, rings, strict=True)
        ]
        _save_preview(arguments.preview, given, curves, colours, rings)
    return tables


def _plot_legend(plot: _Plot, entries: Sequence[legends.Entry]) -> list[legends.Entry]:
    """Select the matching legend rows for one raster panel."""
    left, bottom = plot.offset
    height, width = plot.image.shape[:2]
    return legends.scoped(
        entries,
        (
            left + plot.calibration.origin[0],
            bottom + plot.calibration.origin[1],
            left + width,
            bottom + height,
        ),
    )


def _raster_classes(
    arguments: argparse.Namespace,
    plots: Sequence[_Plot],
    entries: Sequence[legends.Entry],
) -> None:
    """Classify each panel in levelled figure coordinates."""
    image = arguments.figure_image
    objects = []
    for plot in plots:
        x, y = plot.offset
        scoped = _plot_legend(plot, entries)
        local = [
            replace(e, box=box, key=(e.key[0] - x, e.key[1] - y))
            for e, box in zip(
                scoped, legends.excluding(scoped, plot.offset), strict=True
            )
        ]
        items = classify(
            plot.image,
            plot.calibration.origin,
            calibration=plot.calibration,
            entries=local,
            texts=plot.texts,
        )
        top = image.shape[0] - int(y) - plot.image.shape[0]
        objects += [
            replace(o, left=o.left + int(x), top=o.top + top)
            for o in items
            if o.kind != "legend"
        ]
    objects.extend(legend_objects(image, entries))
    _write_classes(arguments, image, objects)


def _write_classes(
    arguments: argparse.Namespace, image: Image, objects: Sequence[PlotObject]
) -> None:
    """Report the counts represented in a saved class view."""
    counts = class_view.save(arguments.classes, image, objects)
    summary = ", ".join(f"{kind} ({count})" for kind, count in sorted(counts.items()))
    _notice(f"classes: {summary}", arguments.record)
    excluded = {
        "axes and ticks",
        "reference line",
        "gridline",
        "legend",
        "error bars",
    }
    if not _filling(arguments):  # otherwise they may be bars or areas
        excluded.update(("shaded band", "background span", "filled area"))
    if not arguments.no_annotations and not arguments.markers:
        excluded.update(("annotation", "arrow or bracket"))
    omitted = ", ".join(
        f"{kind} ({counts[kind]})" for kind in sorted(excluded & counts.keys())
    )
    if omitted:
        _notice(f"excluded from line traces: {omitted}", arguments.record)


def _raster_legend_report(
    entries: Sequence[legends.Entry],
    plots: Sequence[_Plot],
    arguments: argparse.Namespace,
) -> None:
    """Report the physical legend location and which panels may use it."""
    owners = [
        p.name
        for p in plots
        if any(
            p.offset[0] + p.calibration.origin[0]
            <= e.key[0]
            <= p.offset[0] + p.image.shape[1]
            and p.offset[1] + p.calibration.origin[1]
            <= e.key[1]
            <= p.offset[1] + p.image.shape[0]
            for e in entries
        )
    ]
    scope = "in this plot"
    if len(plots) > 1:
        scope = (
            "in panel "
            + ", ".join(str(n) for n in owners)
            + ", shared by matching series"
            if owners
            else "outside the panels, shared across panels"
        )
    _report_legend(entries, scope, arguments)


def _report_legend(
    entries: Sequence[legends.Entry], scope: str, arguments: argparse.Namespace
) -> None:
    """Print reusable colour selectors and their figure scope."""
    labels = []
    for i, entry in enumerate(entries, 1):
        selector = f"-c {bytes(entry.colour).hex()}"
        if arguments.markers and sum(e.colour == entry.colour for e in entries) > 1:
            selector = f"-m {entry.key[0]:g},{entry.key[1]:g}"
        labels.append(f"{entry.name or i} = {selector}")
    _notice(f"legend ({scope}): {', '.join(labels)}", arguments.record)


def _series_names(
    arguments: argparse.Namespace, inks: Sequence[Colour]
) -> tuple[str | None, ...]:
    """Name returned series in selection order, including user-supplied keys."""
    entries = arguments.legend
    if arguments.markers:
        return tuple(
            e.name if (e := legends.marker_entry(key, entries)) else None
            for key in arguments.markers
        )
    return tuple(
        entries[i].name if i < len(entries) else None
        for i in (legends.closest(ink, entries) for ink in inks)
    )


def _print_resolution(plot: _Plot) -> None:
    """Report data units per pixel, or the factor per pixel for a logarithmic axis."""
    fit = plot.calibration
    steps = [
        f"{abs(step):.4g} units of its symlog scale"
        if threshold is not None
        else f"a factor of {10 ** abs(step):.4g}"
        if log
        else f"{abs(step):.4g} data units"
        for step, log, threshold in (
            (fit.x_scale, fit.x_log, fit.symlog[0]),
            (fit.y_scale, fit.y_log, fit.symlog[1]),
        )
    ]
    print(
        f"plottracer: {_prefix(plot.name)}one pixel spans {steps[0]} on x "
        f"and {steps[1]} on y",
        file=sys.stderr,
    )


def _level(image: Image, angle: float | None) -> tuple[Image, Levelling]:
    """Level an image whose axes are turned, and say so, as ``level_image`` does.

    ``angle`` is that given with --level, 0 with --no-level, or None to find
    it.
    """
    levelled, levelling = level_image(image, angle)
    if levelling.angle:
        turn = "clockwise" if levelling.angle > 0 else "anticlockwise"
        message = (
            f"turned the image {abs(levelling.angle):.2f}° {turn} to level its axes"
        )
        print(f"plottracer: {message}", file=sys.stderr)
    return levelled, levelling


def _as_points(positions: npt.NDArray[np.float64]) -> list[Point]:
    """Return an ``(n, 2)`` array of positions as a list of points."""
    return [(float(x), float(y)) for x, y in positions]


def _check_memory(image: Image) -> None:
    """Refuse an image too large to read in the memory available.

    Reading an image takes about ``_BYTES_PER_PIXEL`` bytes of memory per
    pixel at its peak, so a 35-megapixel scan takes 7 GB. An image that
    would take more than the system says is available is refused, rather
    than being killed when memory runs out. Where the system does not say,
    as only Linux does in ``_MEMINFO``, nothing is checked.

    Raises:
        ValueError: Naming the image's size, the memory it would take, and
            what to do.
    """
    try:
        with _MEMINFO.open() as lines:
            available = next(
                int(line.split()[1]) * 1024
                for line in lines
                if line.startswith("MemAvailable:")
            )
    except OSError, StopIteration, ValueError, IndexError:
        return
    height, width = image.shape[:2]
    need = height * width * _BYTES_PER_PIXEL
    if need <= available:
        return
    msg = (
        f"the image is {width} by {height} pixels, which takes about "
        f"{need / 1e9:.1f} GB of memory to read, more than the "
        f"{available / 1e9:.1f} GB available; crop it to the plot, or scale it down"
    )
    raise MemoryError(msg)


def _plots(arguments: argparse.Namespace) -> tuple[Image, Levelling, list[_Plot]]:
    """Load the image, level it, and find its plots, from the -p points or its axes.

    The -l and -m positions are checked against the image as given, and
    turned with it as it is levelled; -m positions are changed to those in
    the levelled image. With several curves asked for, a greyscale image is
    reported, as curves of different colours may share a grey in it.

    Returns:
        The image as given, how it was levelled, and its plots, in the
        levelled image.
    """
    given = load_image(arguments.image)
    _check_memory(given)
    _check_locations(arguments.markers, given, "-m position")
    _check_locations(arguments.locations, given, "-l location")
    _check_locations(arguments.locations2, given, "-l2 location")
    if max(arguments.series or 1, len(arguments.colours)) > 1 and _greyscale(given):
        message = (
            "the image is greyscale, so curves of different colours may share a grey"
        )
        _notice(message, arguments.record)
    locations = arguments.locations
    if arguments.points and not locations:
        locations.extend(_click_locations(given, arguments.points))
    if arguments.points2 and not arguments.locations2:
        arguments.locations2.extend(_click_locations(given, arguments.points2, "-l2"))
    image, levelling = _level(painted(given, arguments.mask), arguments.level)
    if arguments.record:
        arguments.record.level_degrees = levelling.angle
    arguments.figure_image = image
    # From here on, -m positions are those in the levelled image.
    arguments.markers = _as_points(levelling.points(arguments.markers))
    if arguments.axes_from:
        axes, region = metadata.recorded_axes(arguments.axes_from, arguments.image)
        left, _, _, bottom = region.crop or (0, 0, image.shape[1], image.shape[0])
        offset = (left, image.shape[0] - bottom)
        image = region.apply(image)
        arguments.saved_annotations = region.annotations
        arguments.saved_legend = region.legend
        if arguments.record:
            arguments.record.region = region
        calibration, pixels, names = _read_axes(axes, None)
        right = axes.right.calibration if axes.right else None
        plot = _Plot(None, image, offset, calibration, pixels, names, axes, right=right)
        return given, levelling, [plot]
    if not arguments.points:
        plots = _read_panels(image, arguments.record, insets=not arguments.markers)
        if arguments.record and len(plots) == 1:
            only = plots[0]
            arguments.record.region = metadata.Region.from_image(
                image, only.image, only.offset
            )
        return given, levelling, plots
    pixels = _as_points(levelling.points(locations))
    calibration = Calibration.from_points(
        arguments.points,
        pixels,
        x_log="x" in arguments.log,
        y_log="y" in arguments.log,
        symlog=arguments.thresholds,
    )
    calibration = replace(calibration, origin=axes_corner(image, calibration.origin))
    arguments.places2 = _as_points(levelling.points(arguments.locations2))
    right = _right_calibration(calibration, arguments)
    plot = _Plot(
        None,
        image,
        (0, 0),
        calibration,
        pixels + arguments.places2,
        ("x", "y"),
        right=right,
    )
    return given, levelling, [plot]


def _trace(
    plot: _Plot, arguments: argparse.Namespace
) -> tuple[
    list[npt.NDArray[np.float64]],
    list[Colour],
    list[Ring],
    list[ErrorBars] | None,
    TraceRanges | None,
    tuple[bool, ...],
]:
    """Trace the curves of a plot, by colour or by markers.

    Returns:
        The pixel positions of the points of each curve, its colour in the
        preview, and the rings to draw in the preview around the reference
        points or ticks, and the markers and legend keys; with
        --error-bars, the error bars of each curve's markers; with
        --trace-range, the edges of each curve's strokes; and whether each
        curve is plotted against a second y-axis, as ``_sides`` finds.
    """
    origin = plot.calibration.origin
    traced = painted(plot.image, legends.excluding(arguments.legend, plot.offset))
    if not arguments.no_annotations and not arguments.markers:
        traced, boxes, shafts = annotations.excluded(
            traced, origin, plot.texts, arguments.saved_annotations
        )
        if arguments.record:
            arguments.record.region.annotations = boxes
        if boxes or shafts:
            _notice(
                f"{_prefix(plot.name)}left out {len(boxes)} text "
                f"region{'s' if len(boxes) != 1 else ''} and {shafts} "
                f"arrow or bracket object{'s' if shafts != 1 else ''} in the plot area",
                arguments.record,
            )
    objects = reference_objects(traced, origin, plot.calibration)
    referenced = traced  # with its reference lines, if -n needs them as curves
    if objects:
        for obj in objects:
            _notice(
                f"{_prefix(plot.name)}{obj.kind} at {obj.axis} = "
                f"{obj.value:.6g} (-c {bytes(obj.colour).hex()})",
                arguments.record,
            )
        traced = without_objects(traced, objects)
    if arguments.remove_grid:
        traced = remove_grid(traced)
    rings: list[Ring] = [(pixel, 6, (0, 0, 255)) for pixel in plot.pixels]
    inks: list[Colour] = []  # the colour of each curve, as drawn
    styles: list[Style | None] = []  # and its style, if known
    selectors = arguments.colours or arguments.selections.get(plot.name)
    if arguments.markers:
        curves = _found_markers(
            traced,
            arguments.markers,
            plot,
            arguments.record,
            key_image=arguments.figure_image,
        )
        options = arguments.keys
        colours = _series_colours(len(curves))
        rings += _marker_rings(
            [(x - plot.offset[0], y - plot.offset[1]) for x, y in arguments.markers],
            curves,
            colours,
        )
    elif selectors:
        with _warnings_printed(_prefix(plot.name), arguments.record):
            curves = _chosen(
                selectors,
                lambda colours: trace_curves(traced, colours, origin),
                lambda colours: trace_series(traced, colours, origin),
                lambda style, colours: (trace_areas if style == "area" else trace_bars)(
                    traced, colours, origin
                ),
            )
        inks = [selector.colour for selector in selectors]
        styles = [selector.style for selector in selectors]
        options = [_written(selector) for selector in selectors]
        colours = _distinct(inks)
    else:
        kept = referenced if objects else None
        found, options = _found_beside_references(traced, kept, origin, arguments, plot)
        curves = [_rows(series) for series in found]
        inks = [series.colour for series in found]
        styles = [series.style for series in found]
        colours = _distinct(inks)
    bars = _bounds(curves)
    curves = [curve[:, :2] for curve in curves]
    if arguments.error_bars and arguments.markers:
        bars = find_marker_error_bars(
            traced,
            arguments.markers,
            origin,
            key_image=arguments.figure_image,
            offset=plot.offset,
        )
    elif arguments.error_bars:
        bars = _bars_by_colour(traced, inks, origin)
        # A series of markers gives the middles that their bars run from, if
        # its markers are filled, as the bars are found through them.
        curves = [
            series.points if style == "markers" and len(series.points) else curve
            for curve, series, style in zip(curves, bars, styles, strict=True)
        ]
    arguments.legend_names = _series_names(arguments, inks)
    with _warnings_printed(_prefix(plot.name), arguments.record):
        sides = _sides(
            plot.axes,
            plot.right,
            itertools.zip_longest(options, inks, arguments.legend_names),
            arguments.y2,
        )
    ranges = (
        _trace_ranges(
            _calibrations(plot.calibration, plot.right, sides),
            traced,
            curves,
            inks,
            styles,
        )
        if arguments.trace_range
        else None
    )
    return curves, colours, rings, bars, ranges, sides


def _found_beside_references(
    image: Image,
    kept: Image | None,
    origin: Point,
    arguments: argparse.Namespace,
    plot: _Plot,
) -> tuple[list[Series], list[str]]:
    """Return the series that -n finds, taking reference lines for curves if need be.

    A series that runs level across the plot looks like a reference line,
    and is left out of ``image`` as one; ``kept`` is the image with them,
    or None if it had none. If -n asks for more series than ``image``
    holds, they are looked for in ``kept``, with its grid removed if
    --remove-grid asks, and if they are found there, a notice says so; if
    not, the error is that of ``image``.
    """
    try:
        return _found_series(image, origin, arguments, plot.name)
    except ValueError:
        if kept is None or not arguments.series:
            raise
        if arguments.remove_grid:
            kept = remove_grid(kept)
        try:
            found = _found_series(kept, origin, arguments, plot.name)
        except ValueError:
            pass
        else:
            message = (
                f"{_prefix(plot.name)}took reference lines for curves, as "
                f"-n {arguments.series} asks for more curves than are left without them"
            )
            _notice(message, arguments.record)
            return found
        raise


def _found_series(
    image: Image, origin: Point, arguments: argparse.Namespace, panel: str | None
) -> tuple[list[Series], list[str]]:
    """Return the series that -n finds in an image, and the -c option for each.

    With --bars or --areas, the colours that fill areas come first, as
    bars or areas, then the curves. See ``_found`` for which are found.
    """
    filling = _filling(arguments)
    shaped = trace_areas if filling == "area" else trace_bars
    filled = _area_colours(image, origin) if filling else []
    with _warnings_printed(_prefix(panel), arguments.record):
        every, marking = series_and_markers(image, origin)
    every = [*(shaped(image, filled, origin) if filled else []), *every]
    found = _found(
        every,
        arguments,
        panel,
        lambda: _hinted(_left_out(image, origin, filled=bool(filling))),
        marking,
    )
    return found, _options(found, [*every, *marking])


def _trace_ranges(
    calibrations: Sequence[Calibration],
    image: Image,
    curves: Sequence[npt.NDArray[np.float64]],
    inks: Sequence[Colour],
    styles: Sequence[Style | None],
) -> TraceRanges:
    """Index measured pixel edges by point, leaving inserted error-bar rows empty.

    Each curve's edges are in the units of its own y-axis, by its calibration.
    """
    result: TraceRanges = [{} for _ in curves]
    lines = [i for i, style in enumerate(styles) if style not in ("markers", *FILLED)]
    if lines:
        measured = _stroke_ranges(
            image,
            [inks[i] for i in lines],
            [curves[i] for i in lines],
            calibrations[0].origin,
        )
        for i, spans in zip(lines, measured, strict=True):
            calibration = calibrations[i]
            lo = calibration.to_data(np.column_stack((curves[i][:, 0], spans[:, 0])))[
                :, 1
            ]
            hi = calibration.to_data(np.column_stack((curves[i][:, 0], spans[:, 1])))[
                :, 1
            ]
            result[i] = {
                (x, y): (min(a, b), max(a, b))
                for (x, y), a, b in zip(
                    calibration.to_data(curves[i]), lo, hi, strict=True
                )
            }
    return result


def _sides(
    axes: Axes | None,
    right: Calibration | None,
    picks: Iterable[tuple[str, Colour | None, str | None]],
    wanted: Sequence[str],
) -> tuple[bool, ...]:
    """Return whether each curve of a plot is plotted against its second y-axis.

    Each curve is given as the option that picks it, as ``_side`` writes a
    --y2 option: its -c option, or the position of its -m key, as given;
    its colour, if known; and its name in the legend, if any. If a --y2
    option, of ``wanted``, picks a curve of the plot, the curves picked are
    plotted against the second y-axis, on the right, and the others against
    the left. Otherwise each curve is placed by its colour among the colours
    that mark the axes read, as ``_by_colour`` places it, or else by its name
    among the axes' titles, as ``_by_name`` places it. A plot without a
    second y-axis, as ``right`` is None, plots every curve against the left,
    with a warning if a --y2 option picks one, as it may be meant for a curve
    of another panel or input.

    Raises:
        ValueError: If nothing shows which y-axis a curve of a plot with a
            second y-axis is plotted against.
    """
    curves = list(picks)
    picked = tuple(option in wanted for option, _, _ in curves)
    if right is None:
        if any(picked):
            chosen = next(option for option, _, _ in curves if option in wanted)
            msg = (
                f"--y2 {chosen} picks a curve of a plot without a second y-axis, "
                "so it is read against the y-axis it has"
            )
            warnings.warn(msg, stacklevel=2)
        return (False,) * len(curves)
    if any(picked):
        return picked
    marked = axes.right if axes else None
    colours = (axes.y_colour, marked.y_colour) if axes and marked else (None, None)
    titles = (axes.y_title, marked.y_title) if axes and marked else (None, None)
    sides = [
        _by_name(name, titles)
        if ink is None or (side := _by_colour(ink, colours)) is None
        else side
        for _, ink, name in curves
    ]
    unplaced = [
        option
        for (option, _, _), side in zip(curves, sides, strict=True)
        if side is None
    ]
    if unplaced:
        msg = (
            "the plot has a second y-axis, on the right, but nothing shows which "
            "curves are plotted against it; give --y2 for each that is, of "
            + " and ".join(unplaced)
        )
        raise ValueError(msg)
    return tuple(side is True for side in sides)


def _by_colour(
    ink: Colour, colours: tuple[Colour | None, Colour | None]
) -> bool | None:
    """Return whether a curve is plotted against the right y-axis, by its colour.

    ``colours`` are those that mark the left and right y-axes, as
    ``Axes.y_colour`` gives them. A curve is plotted against the y-axis
    whose colour lies within ``_AXIS_INK`` of its own, the nearer if both
    do; or, if one y-axis alone has a colour, against the other if its own
    is not near it, as that colour marks the curves of its own axis. Returns
    None if its colour does not show which, as when neither axis has one.
    """
    left, right = (
        math.inf if colour is None else math.dist(ink, colour) for colour in colours
    )
    if min(left, right) <= _AXIS_INK:
        return None if left == right else right < left
    if (colours[0] is None) != (colours[1] is None):
        return colours[0] is not None
    return None


def _by_name(name: str | None, titles: tuple[str | None, str | None]) -> bool | None:
    """Return whether a curve is plotted against the right y-axis, by its name.

    ``name`` is the curve's name in the legend, and ``titles`` those of the
    left and right y-axes. A name shows the y-axis whose title names its
    quantity: whose words before any bracket or slash, as in Voltage (V) or
    Energy / J, are all words of the name, or which holds all the words of
    the name. Returns None if it shows both or neither, or there is no name.
    """
    if name is None:
        return None
    words = set(_WORD.findall(name.lower()))
    shown = []
    for title in titles:
        quantity = set(_WORD.findall(re.split(r"[(\[/]", title or "")[0].lower()))
        whole = set(_WORD.findall((title or "").lower()))
        shown.append(
            bool((quantity and quantity <= words) or (words and words <= whole))
        )
    return None if shown[0] == shown[1] else shown[1]


def _calibrations(
    left: Calibration, right: Calibration | None, sides: Sequence[bool]
) -> list[Calibration]:
    """Return the calibration of each curve, that of the y-axis it is plotted on."""
    return [right if side and right is not None else left for side in sides]


def _widened(
    columns: tuple[str, str], axes: Axes | None, sides: Sequence[bool]
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Return the names of a table's columns, and the figures to write each with.

    If any curve is plotted against a second y-axis, as ``sides`` says, a
    third column holds those curves' values, named after that axis's title,
    or y2, and ``(right)`` after it if the y column has that name too.
    """
    figures = _figures(axes)
    if not any(sides):
        return columns, figures
    right = axes.right if axes else None
    name = (right.y_title if right else None) or "y2"
    if name == columns[1]:
        name = f"{name} (right)"
    return (*columns, name), (*figures, _figures(right)[1])


def _right_calibration(
    left: Calibration, arguments: argparse.Namespace
) -> Calibration | None:
    """Return the map to data of a second y-axis from its -p2 reference points.

    Its x-axis is that of ``left``, and its y-axis is fitted to the y values
    of the -p2 points at their positions, ``arguments.places2``, and is
    logarithmic with --log-y2. Returns None without -p2 points.

    Raises:
        ValueError: If the -p2 points are not as many as their positions, or
            do not span the axis.
    """
    points, places = arguments.points2, arguments.places2
    if not points:
        return None
    if len(points) != len(places):
        msg = f"got {len(points)} -p2 points but {len(places)} -l2 locations"
        raise ValueError(msg)
    scale, offset = _fit_axis(
        np.array(places)[:, 1],
        np.array(points)[:, 1],
        "right y",
        "-p2 points",
        log=arguments.log_y2,
    )
    return replace(left, y_scale=scale, y_offset=offset, y_log=arguments.log_y2)


def _bars_by_colour(
    image: Image, colours: Sequence[Colour], origin: Point
) -> list[ErrorBars]:
    """Return the error bars of each curve's markers, found by the curve's colour.

    Curves that share a colour, as markers and a line through them do, find
    the same markers, so the first curve of a colour, its markers if it has
    any, takes their error bars, and the others none.
    """
    first = list(dict.fromkeys(colours))
    found = dict(zip(first, find_error_bars(image, first, origin), strict=True))
    none = ErrorBars(np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 2)))
    return [found.pop(colour) if colour in found else none for colour in colours]


def _notice(message: str, record: metadata.InputRecord | None) -> None:
    """Report a diagnostic and retain it when recording the run."""
    print(f"plottracer: {message}", file=sys.stderr)
    if record:
        record.warnings.append(message)


@contextlib.contextmanager
def _warnings_printed(
    prefix: str, record: metadata.InputRecord | None
) -> Iterator[None]:
    """Print the warnings given in the block, as plottracer's messages.

    ``prefix`` starts each message, naming the panel.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        finally:
            for warning in caught:
                _notice(f"{prefix}{warning.message}", record)


def _report_pdf_references(
    drawing: Drawing, calibration: Calibration, record: metadata.InputRecord | None
) -> None:
    """Report clipped vector reference lines in their native units."""
    for axis, value, ink in pdf_references(drawing, calibration):
        _notice(
            f"reference line at {axis} = {value:.6g} (-c {bytes(ink).hex()})",
            record,
        )


def _digitize_drawing(arguments: argparse.Namespace) -> list[_Table]:
    """Write the curves in a plot on a page of a vector drawing as CSV.

    Positions on the page are in points, and the preview shows the part of
    the page read, ``PREVIEW_SCALE`` pixels to the point.
    """
    if arguments.kind == "svg":
        with _warnings_printed("", arguments.record):
            drawing = load_svg(arguments.image, arguments.box)
    else:
        load = load_pdf if arguments.kind == "pdf" else load_postscript
        with _warnings_printed("", arguments.record):
            drawing = load(
                arguments.image,
                arguments.page or 1,
                arguments.box,
                figure=arguments.figure,
            )
    entries = pdf_legend(drawing)
    calibrated = arguments.points or arguments.axes_from
    panels = legend_panels(drawing) if entries and not calibrated else []
    read: dict[str, Axes] = {}
    if not panels and not calibrated:
        found = split_panels(drawing, _render(drawing), PREVIEW_SCALE)
        with _warnings_printed("", arguments.record):
            axes = read_panel_axes(found) if found else {}
        panels = [(found[index][0], found[index][1]) for index in sorted(axes)]
        read = {found[index][0]: axes[index] for index in axes}
    if arguments.record:
        arguments.record.box = drawing.box
        arguments.record.page = None if arguments.kind == "svg" else drawing.page
        arguments.record.plot_count = len(panels) or 1
    drawings: Sequence[tuple[str | None, Drawing]] = panels or [(None, drawing)]
    tables = []
    preview = _PagePreview()
    for name, panel in drawings:
        arguments.legend = legends.scoped(entries, panel.box)
        arguments.panel_axes = read.get(name or "")
        view = replace(
            panel, masks=tuple(arguments.mask) + tuple(e.box for e in entries)
        )
        table = _vector_table(
            view,
            drawing,
            arguments,
            name,
            preview,
        )
        tables.append(table)
    if entries:
        _report_legend(
            entries,
            "shared across matching panels" if panels else "in this plot",
            arguments,
        )
    if arguments.preview:
        _save_preview(
            arguments.preview,
            _render(drawing),
            preview.curves,
            preview.colours,
            preview.rings,
        )
    if arguments.classes:
        image = _render(drawing)
        preview.objects.extend(legend_objects(image, _rendered_keys(drawing, entries)))
        _write_classes(arguments, image, preview.objects)
    return tables


def _rendered_box(drawing: Drawing, bounds: Box) -> Box:
    """Translate page coordinates to bottom-left pixels of a rendered selection."""
    left, bottom, right, top = bounds
    x, y, _, _ = drawing.box
    return (
        (left - x) * PREVIEW_SCALE,
        (bottom - y) * PREVIEW_SCALE,
        (right - x) * PREVIEW_SCALE,
        (top - y) * PREVIEW_SCALE,
    )


def _rendered_keys(
    drawing: Drawing, entries: Sequence[legends.Entry]
) -> list[legends.Entry]:
    """Locate legend samples in the rendered selection."""
    x, y, _, _ = drawing.box
    return [
        replace(
            e,
            box=_rendered_box(drawing, e.box),
            key=((e.key[0] - x) * PREVIEW_SCALE, (e.key[1] - y) * PREVIEW_SCALE),
        )
        for e in entries
    ]


def _vector_classes(
    drawing: Drawing,
    whole: Drawing,
    calibration: Calibration,
    entries: Sequence[legends.Entry],
) -> list[PlotObject]:
    """Map native page text and keys to the rendered panel for the class view."""
    image = _render(drawing)
    x0, y0, _, y1 = drawing.box
    scale = PREVIEW_SCALE

    words = []
    for t in drawing.texts:
        left, bottom, right, top = _rendered_box(
            drawing, (t.left, t.bottom, t.right, t.top)
        )
        words.append(replace(t, left=left, bottom=bottom, right=right, top=top))
    keys = _rendered_keys(drawing, entries)
    origin = (
        (calibration.origin[0] - x0) * scale,
        (calibration.origin[1] - y0) * scale,
    )
    image = painted(
        image,
        [
            _rendered_box(drawing, bounds)
            for bounds in drawing.masks
            if bounds not in {e.box for e in entries}
        ],
    )
    objects = classify(image, origin, entries=keys, texts=words)
    dx, dy = round((x0 - whole.box[0]) * scale), round((whole.box[3] - y1) * scale)
    return [
        replace(o, left=o.left + dx, top=o.top + dy)
        for o in objects
        if o.kind != "legend"
    ]


def _vector_table(
    drawing: Drawing,
    whole: Drawing,
    arguments: argparse.Namespace,
    panel: str | None,
    preview: _PagePreview,
) -> _Table:
    """Trace a vector panel and collect its preview in full-page coordinates.

    The panel's axes are read, unless ``arguments.panel_axes`` holds them,
    as it does those of the panels of a figure, which are read together.
    """
    _check_positions(arguments.markers, whole.box, "-m position")
    if arguments.remove_grid:
        drawing = remove_pdf_grid(drawing)
    axes, calibration, right, positions, columns = _vector_axes(
        drawing, arguments, panel
    )
    if arguments.classes:
        preview.objects.extend(
            _vector_classes(drawing, whole, calibration, arguments.legend)
        )
    _report_pdf_references(drawing, calibration, arguments.record)
    curves, colours, inks, options = _vector_curves(
        drawing, whole, arguments, panel, calibration.origin
    )
    names = _series_names(arguments, inks)
    picks = itertools.zip_longest(options, inks, names)
    with _warnings_printed(_prefix(panel), arguments.record):
        sides = _sides(axes, right, picks, arguments.y2)
    bars = _bounds(curves)
    curves = [curve[:, :2] for curve in curves]
    if arguments.error_bars:
        bars = find_pdf_error_bars(drawing, curves)

    if arguments.preview:
        corner = np.array(whole.box[:2])
        pixels = [(curve - corner) * PREVIEW_SCALE for curve in curves]
        rings: list[Ring] = [
            ((x, y), 6, (0, 0, 255))
            for x, y in (np.array(positions) - corner) * PREVIEW_SCALE
        ]
        if arguments.markers:
            keys = (np.array(arguments.markers) - corner) * PREVIEW_SCALE
            rings += _marker_rings([(x, y) for x, y in keys], pixels, colours)
        if bars is not None:  # drawn over the curves, in their colours
            dots = _bar_dots if arguments.error_bars else _shape_dots
            pixels += dots(bars, -corner * PREVIEW_SCALE, PREVIEW_SCALE)
            colours = [*colours, *colours]
        preview.curves.extend(pixels)
        preview.colours.extend(colours)
        preview.rings.extend(rings)
    header, figures = _widened(columns, axes, sides)
    table = _Table(
        arguments.source,
        panel,
        header,
        _data(
            _calibrations(calibration, right, sides),
            curves,
            bars,
            aligned=True,
            stacked=arguments.stacked,
        ),
        [{} for _ in curves] if arguments.trace_range else None,
        names,
        figures,
        sides,
        dates=bool(axes and axes.x_dates),
        categories=axes.x_categories if axes else (),
    )
    if arguments.record:
        _record_plot(arguments, table, (calibration, positions, axes, right))
    return table


def _vector_axes(
    drawing: Drawing, arguments: argparse.Namespace, panel: str | None
) -> tuple[Axes | None, Calibration, Calibration | None, list[Point], tuple[str, str]]:
    """Return the axes of a vector panel, from the -p points or as read.

    The -l and -l2 positions are clicked on if not given. The axes are read
    unless ``arguments.panel_axes`` holds them, as it does those of the
    panels of a figure, which are read together.

    Returns:
        The axes read, or None if calibrated by reference points; the
        calibration of the y-axis on the left, and of a second y-axis on the
        right, or None if there is none; the positions of the reference
        points or ticks, to ring in the preview; and the names of the x and
        y columns.
    """
    if arguments.points:
        _check_positions(arguments.locations, drawing.box, "-l location")
        _check_positions(arguments.locations2, drawing.box, "-l2 location")
        positions = arguments.locations
        if not positions:
            positions.extend(_click_positions(drawing, arguments.points))
        if arguments.points2 and not arguments.locations2:
            clicked = _click_positions(drawing, arguments.points2, "-l2")
            arguments.locations2.extend(clicked)
        calibration = Calibration.from_points(
            arguments.points,
            positions,
            x_log="x" in arguments.log,
            y_log="y" in arguments.log,
            symlog=arguments.thresholds,
        )
        arguments.places2 = arguments.locations2
        right = _right_calibration(calibration, arguments)
        return None, calibration, right, [*positions, *arguments.places2], ("x", "y")
    axes = (
        metadata.recorded_axes(
            arguments.axes_from,
            arguments.image,
            None if arguments.kind == "svg" else drawing.page,
            drawing.box,
        )[0]
        if arguments.axes_from
        else arguments.panel_axes or read_pdf_axes(drawing)
    )
    if axes.x_title in _labels(arguments.legend):  # a legend below the plot
        axes = replace(axes, x_title=None)
    calibration, positions, columns = _read_axes(axes, panel)
    right = axes.right.calibration if axes.right else None
    return axes, calibration, right, positions, columns


def _vector_curves(
    drawing: Drawing,
    whole: Drawing,
    arguments: argparse.Namespace,
    panel: str | None,
    origin: Point,
) -> tuple[list[npt.NDArray[np.float64]], list[Colour], list[Colour], list[str]]:
    """Find the curves of a vector panel, by markers, by -c options or with -n.

    Returns:
        The points of each curve, with the bounds of bars and areas after
        them, as ``_rows`` gives them; its colour in the preview; the colour
        it is drawn in, if it is found by colour; and the -m or -c option
        that picks it.
    """
    selectors = arguments.colours or arguments.selections.get(panel)
    if arguments.markers:
        curves = _counted(
            find_pdf_markers(drawing, arguments.markers, origin, key_drawing=whole),
            arguments.markers,
            arguments.record,
        )
        return curves, _series_colours(len(curves)), [], arguments.keys
    if selectors:
        curves = _chosen(
            selectors,
            lambda colours: trace_pdf_curves(drawing, colours, origin),
            lambda colours: trace_pdf_series(drawing, colours, origin),
            lambda style, colours: (
                trace_pdf_areas if style == "area" else trace_pdf_bars
            )(drawing, colours, origin),
        )
        inks = [selector.colour for selector in selectors]
        options = [_written(selector) for selector in selectors]
        return curves, _distinct(inks), inks, options
    filling = _filling(arguments)
    shaped = trace_pdf_areas if filling == "area" else trace_pdf_bars
    filled = _fill_colours(_fills(drawing, origin))
    every = [
        *(shaped(drawing, filled, origin) if filling and filled else []),
        *find_pdf_series(drawing, origin),
    ]
    found = _found(
        every,
        arguments,
        panel,
        lambda: "" if filling else _hinted(_filled_left_out(filled)),
    )
    inks = [series.colour for series in found]
    curves = [_rows(series) for series in found]
    return curves, _distinct(inks), inks, _options(found, every)


def _record_plot(
    arguments: argparse.Namespace,
    table: _Table,
    measurements: tuple[Calibration, Sequence[Point], Axes | None, Calibration | None],
    offset: Point = (0, 0),
) -> None:
    """Record the measurements and CSV row counts for a successful plot.

    The measurements are the calibration, the positions of the reference
    points or ticks, the axes read, if any, and the calibration of a second
    y-axis, if any, whose -p2 points are recorded with it.
    """
    calibration, pixels, axes, right = measurements
    measured: Sequence[Series]
    selectors: Sequence[_Selector]
    measured, selectors = arguments.measured.get(
        table.panel,
        ([], arguments.colours or arguments.selections.get(table.panel, [])),
    )
    series = []
    for i, curve in enumerate(table.curves):
        selected = selectors[i] if selectors else None
        found = measured[i] if measured else None
        colour = found.colour if found else selected.colour if selected else None
        style = found.style if found else selected.style if selected else "markers"
        series.append(
            metadata.SeriesRecord(
                i + 1,
                bytes(colour).hex() if colour else None,
                style,
                found.width if found else None,
                _written(selected) if selected else None,
                len(curve),
                bool(table.sides) and table.sides[i],
            )
        )
    source = "ticks" if axes else arguments.calibration_source
    points = arguments.points
    fit = metadata.calibration_record(
        calibration, axes, pixels[: len(points)], points, source
    )
    if axes is None and right is not None:
        ticks = [
            (place[1], point[1])
            for place, point in zip(arguments.places2, arguments.points2, strict=True)
        ]
        fit["y2"] = metadata.y2_record(Axes(right, (), tuple(ticks), None, None))
    arguments.record.plots.append(
        metadata.PlotRecord(table.panel, calibration.origin, fit, series, offset)
    )


def _input_kind(path: Path) -> str:
    """Identify a vector format by filename, also recognising SVG from its XML."""
    suffix = path.suffix.lower()
    if suffix in {".pdf", ".ps", ".eps", ".ai"}:
        return suffix[1:]
    if path.name.lower().endswith((".svg", ".svgz", ".svg.gz")):
        return "svg"
    try:
        with path.open("rb") as file:
            start = file.read(_SNIFF)
    except OSError:
        return "image"
    return "svg" if start.lstrip().startswith(b"<") and b"<svg" in start else "image"


def _render(drawing: Drawing) -> Image:
    """Draw the selected part of a vector page, as for a preview.

    It is drawn ``PREVIEW_SCALE`` pixels to the point.
    """
    if _input_kind(Path(drawing.path)) == "svg":
        return render_svg(drawing, PREVIEW_SCALE)
    return render_pdf(drawing, PREVIEW_SCALE)


def _check_positions(positions: Sequence[Point], box: Box, name: str) -> None:
    """Check that each position, such as an -l location, lies on the page read."""
    left, bottom, right, top = box
    for x, y in positions:
        if not (left <= x <= right and bottom <= y <= top):
            edges = ",".join(f"{edge:g}" for edge in box)
            msg = f"the {name} {x:g},{y:g} lies outside the page read, {edges}"
            raise ValueError(msg)


def _click_positions(
    drawing: Drawing, points: Sequence[Point], option: str = "-l"
) -> list[Point]:
    """Ask the user to click on each point on a PDF's page, and print the -l options.

    The page is shown ``PREVIEW_SCALE`` pixels to the point. The options are
    -l2 options instead, as ``option`` says, for the -p2 points.
    """
    pixels = _pick_points(_render(drawing), points, option)
    left, bottom = drawing.box[:2]
    positions = [
        (left + x / PREVIEW_SCALE, bottom + y / PREVIEW_SCALE) for x, y in pixels
    ]
    options = " ".join(f"{option} {x:g},{y:g}" for x, y in positions)
    print(f"plottracer: locations: {options}", file=sys.stderr)
    return positions


def _check_locations(locations: Sequence[Point], image: Image, name: str) -> None:
    """Check that each pixel position, such as an -l location, lies on the image."""
    height, width = image.shape[:2]
    for x, y in locations:
        if not (0 <= x <= width and 0 <= y <= height):
            msg = f"the {name} {x:g},{y:g} lies outside the {width}x{height} image"
            raise ValueError(msg)


def _pick_points(image: Image, points: Sequence[Point], option: str) -> list[Point]:
    """Ask the user to click on each point, naming ``option`` if there is no display."""
    try:
        return interactive.pick_points(image, [f"{x:g},{y:g}" for x, y in points])
    except interactive.NoDisplayError as error:
        msg = f"{error}; give their positions with {option}"
        raise ValueError(msg) from error


def _click_locations(
    image: Image, points: Sequence[Point], option: str = "-l"
) -> list[Point]:
    """Ask the user to click on each point, and print the -l options to reuse.

    The options are -l2 options instead, as ``option`` says, for the -p2
    points.
    """
    pixels = _pick_points(image, points, option)
    options = " ".join(f"{option} {x:g},{y:g}" for x, y in pixels)
    print(f"plottracer: locations: {options}", file=sys.stderr)
    return pixels


def _read_panels(
    image: Image, record: metadata.InputRecord | None, *, insets: bool
) -> list[_Plot]:
    """Read the axes of the image's panels, and print them so they can be checked.

    Panels left out, as their axes cannot be read, are reported too. An
    image of one plot is one panel, without a name, as ``_names`` names
    them. Insets are left out unless ``insets`` is true. Each panel's pixel
    positions to ring in the preview are those of its ticks, on their axis
    lines, and its columns are named after its axis titles.
    """
    with _warnings_printed("", record):
        panels = read_panels(image)
    if record:
        record.plot_count = len(panels)
    if not insets:
        panels = [panel for panel in panels if panel.inset_of is None]
    plots = []
    for panel, name in zip(panels, _names(panels), strict=True):
        calibration, pixels, columns = _read_axes(panel.axes, name)
        right = panel.axes.right
        plots.append(
            _Plot(
                name,
                panel.image,
                panel.offset,
                calibration,
                pixels,
                columns,
                panel.axes,
                panel.texts,
                None if right is None else right.calibration,
            )
        )
    return plots


def _names(panels: Sequence[Panel]) -> list[str | None]:
    """Return the name of each panel: the letter of its label or its number.

    Panels are numbered in reading order, and the only one has no name. An
    inset is named after its panel, such as a_inset, or inset for the only
    panel's, and its number, such as a_inset2, if the panel has several.
    """
    plots = [panel for panel in panels if panel.inset_of is None]
    names: dict[Panel, str | None] = {
        panel: (panel.label or str(number)) if len(plots) > 1 else None
        for number, panel in enumerate(plots, start=1)
    }
    for panel in panels:
        if panel.inset_of is not None:
            insets = [other for other in panels if other.inset_of is panel.inset_of]
            number = str(insets.index(panel) + 1) if len(insets) > 1 else ""
            plot = names[panel.inset_of]
            names[panel] = f"{plot}_inset{number}" if plot else f"inset{number}"
    return [names[panel] for panel in panels]


def _untitled(
    plot: _Plot,
    entries: Sequence[legends.Entry],
    record: metadata.InputRecord | None,
) -> _Plot:
    """Return a plot whose x-axis title is a legend's label with its x column named x.

    A legend below the plot, under an x-axis without a title, is read as
    the title, as the legend of an image is read only after its axes.
    """
    if plot.columns[0] not in _labels(entries):
        return plot
    message = (
        f"the x-axis title {plot.columns[0]!r} is a legend's label, so the x "
        "column is named x"
    )
    _notice(f"{_prefix(plot.name)}{message}", record)
    return replace(plot, columns=("x", *plot.columns[1:]))


def _labels(entries: Sequence[legends.Entry] | None) -> set[str]:
    """Return the labels of a legend's entries, which an axis title is not."""
    return {entry.name for entry in entries or () if entry.name}


def _read_axes(
    axes: Axes, name: str | None
) -> tuple[Calibration, list[Point], tuple[str, str]]:
    """Print the axes that were read, of the panel so named, so they can be checked.

    A second y-axis, on the right, is printed too, as the right y-axis.

    Returns:
        The calibration, the position of each tick on its axis line, and the
        names of the x and y columns: the axis titles, or x and y.
    """
    x_symlog, y_symlog = axes.calibration.symlog
    sides = [
        (
            "x",
            axes.x_title,
            axes.x_ticks,
            axes.calibration.x_log,
            axes.x_offset,
            x_symlog,
        ),
        (
            "y",
            axes.y_title,
            axes.y_ticks,
            axes.calibration.y_log,
            axes.y_offset,
            y_symlog,
        ),
    ]
    if right := axes.right:
        log = right.calibration.y_log
        sides.append(
            ("right y", right.y_title, right.y_ticks, log, right.y_offset, None)
        )
    for axis, title, ticks, log, offset, threshold in sides:
        values = ", ".join(
            dates.Day(value).iso()
            if axis == "x" and axes.x_dates
            else f"{_less(value, offset):g}"
            for _, value in ticks
        )
        marks = "ticks at"
        if axis == "x" and axes.x_categories:
            values, marks = ", ".join(axes.x_categories), "categories"
        scale = "logarithmic " if log else "symlog " if threshold else ""
        titled = f' "{title}"' if title else ""
        if threshold:
            titled += f", linear within {threshold:g} of 0,"
        shifted = f", offset {offset:+g}" if offset else ""
        message = (
            f"{_prefix(name)}{scale}{axis}-axis{titled} with {marks} {values}{shifted}"
        )
        print(f"plottracer: {message}", file=sys.stderr)
    x_origin, y_origin = axes.calibration.origin
    positions = [(x, y_origin) for x, _ in axes.x_ticks]
    positions += [(x_origin, y) for y, _ in axes.y_ticks]
    if right:
        positions += [(right.calibration.origin[0], y) for y, _ in right.y_ticks]
    return axes.calibration, positions, (axes.x_title or "x", axes.y_title or "y")


def _less(value: float, offset: float) -> float:
    """Return a tick value less its axis's offset, as printed beside the axis.

    It is rounded to ``_MOST_FIGURES`` of the offset, so that the error of
    subtracting it, in the last figures of a double, is not printed.
    """
    if not offset:
        return value
    figures = _MOST_FIGURES - 1 - math.floor(math.log10(abs(offset)))
    return round(value - offset, figures)


def _figures(axes: Axes | None) -> tuple[int, int]:
    """Return how many significant figures to write the x and y values with.

    They are ``_FIGURES``, but more for an axis with an offset, whose values
    are large beside their span, such as 1000.0001 to 1000.0003 for an offset
    of +1e3: as many more as the largest tick value has figures before its
    span's first, up to ``_MOST_FIGURES``.
    """
    if axes is None:
        return _FIGURES, _FIGURES
    figures = []
    for ticks, offset in ((axes.x_ticks, axes.x_offset), (axes.y_ticks, axes.y_offset)):
        values = np.array([value for _, value in ticks])
        if not offset:
            figures.append(_FIGURES)
            continue
        ratio = np.max(np.abs(values)) / np.ptp(values)
        figures.append(min(_MOST_FIGURES, _FIGURES + math.ceil(math.log10(ratio))))
    return figures[0], figures[1]


def _prefix(name: str | None) -> str:
    """Return the start of a message about a panel, naming it if it has a name."""
    return f"panel {name}: " if name else ""


def _found(
    every: Sequence[Series],
    arguments: argparse.Namespace,
    panel: str | None,
    left_out: Callable[[], str] = str,
    marking: Sequence[Series] = (),
) -> list[Series]:
    """Return the first series found, and print the -c options to reuse if -n was given.

    The -n options are kept per panel for subsequent inputs in a batch.
    ``left_out`` says what was left out and why, if anything, as
    ``_left_out`` does, to explain finding too few. ``marking`` holds the
    markers of lines, which are no series of their own, but which the
    options name their lines' styles apart from.

    Raises:
        ValueError: If fewer series were found than were asked for.
    """
    count = arguments.series
    wanted = count or 1
    if len(every) < wanted:
        options = " ".join(f"-c {option}" for option in _options(every, every))
        msg = (
            f"found only {len(every)} of {wanted} curves, {options}"
            if every
            else "no curve found"
        )
        raise ValueError(msg + left_out())
    found = list(every[:wanted])
    found.sort(key=lambda s: legends.closest(s.colour, arguments.legend))
    if count is not None or arguments.record:
        written = _options(found, [*every, *marking])
        selectors = [_selector(option) for option in written]
        if arguments.record:
            arguments.measured[panel] = found, selectors
        if count is not None:
            arguments.selections[panel] = selectors
            options = " ".join(f"-c {option}" for option in written)
            print(f"plottracer: {_prefix(panel)}colours: {options}", file=sys.stderr)
    return found


def _options(found: Sequence[Series], every: Sequence[Series]) -> list[str]:
    """Return the -c option that picks each series found, among every series.

    That is its colour, if no other series has it and it does not fill
    areas, or else its colour and style, and its number among those of that
    colour and style if it is not the first, such as 000000:solid2 or
    1f77b4:bars.
    """
    options = []
    for series in found:
        colour = bytes(series.colour).hex()
        alike = [other for other in every if other.colour == series.colour]
        same = [other for other in alike if other.style == series.style]
        number = next(n for n, other in enumerate(same, start=1) if other is series)
        options.append(
            colour
            if len(alike) == 1 and series.style not in FILLED
            else f"{colour}:{series.style}{number if number > 1 else ''}"
        )
    return options


def _chosen(
    selectors: Sequence[_Selector],
    whole: Callable[[list[Colour]], list[npt.NDArray[np.float64]]],
    styled: Callable[[list[Colour]], list[list[Series]]],
    filled: Callable[[Style, list[Colour]], list[Series]],
) -> list[npt.NDArray[np.float64]]:
    """Return the points of the curve that each -c option picks.

    ``whole`` traces every curve of each of the colours given as one,
    ``styled`` finds the curves of each, told apart by style, longest
    first, and ``filled`` the area or the bars of each, by a style of
    ``FILLED``, whose points have their bounds after them, as ``_rows``
    gives them.

    Raises:
        ValueError: If an option is given twice, or picks no curve.
    """
    for first, second in itertools.combinations(selectors, 2):
        if first == second:
            msg = f"-c {_written(first)} is given twice"
            raise ValueError(msg)
    plain = [selector.colour for selector in selectors if selector.style is None]
    traced = iter(whole(plain) if plain else [])
    series: dict[tuple[Colour, Style | None], list[Series]] = {}
    for kind in (None, *FILLED):
        colours = list(
            dict.fromkeys(
                selector.colour
                for selector in selectors
                if selector.style and _kind(selector.style) == kind
            )
        )
        found = (
            ([[one] for one in filled(kind, colours)] if kind else styled(colours))
            if colours
            else []
        )
        series.update(
            ((colour, kind), one) for colour, one in zip(colours, found, strict=True)
        )
    return [
        next(traced)
        if selector.style is None
        else _rows(_pick(series[selector.colour, _kind(selector.style)], selector))
        for selector in selectors
    ]


def _kind(style: Style) -> Style | None:
    """Return a style if it fills areas, or None for a line or markers."""
    return style if style in FILLED else None


def _pick(series: Sequence[Series], selector: _Selector) -> Series:
    """Return the series of a colour that a -c option picks by style.

    Raises:
        ValueError: If there are too few series of that style.
    """
    alike = [one for one in series if one.style == selector.style]
    if len(alike) < selector.number:
        colour = bytes(selector.colour).hex()
        msg = (
            f"found only {len(alike)} {selector.style} series of colour #{colour}"
            if alike
            else f"no {selector.style} series of colour #{colour} found"
        )
        raise ValueError(msg)
    return alike[selector.number - 1]


def _rows(series: Series) -> npt.NDArray[np.float64]:
    """Return the points of a series, with the bounds of each after it, if it has any.

    The bounds of bars and areas come in the order of ``BOUNDS``.
    """
    if series.bounds is None:
        return series.points
    return np.column_stack([series.points, series.bounds])


def _bounds(curves: Sequence[npt.NDArray[np.float64]]) -> list[ErrorBars] | None:
    """Return the bounds of the bars and areas among curves, or None if there are none.

    Each curve's are as error bars through its points: the lower and left
    bounds that ``_rows`` gives after them as their low ends, and the upper
    and right as their high, NaN for a curve without them.
    """
    width = 2 + len(BOUNDS)  # x, y and the bounds
    rows = [
        np.pad(curve, ((0, 0), (0, width - curve.shape[1])), constant_values=np.nan)
        for curve in curves
    ]
    if all(np.isnan(own[:, 2:]).all() for own in rows):
        return None
    return [ErrorBars(own[:, :2], own[:, [4, 2]], own[:, [5, 3]]) for own in rows]


def _filling(arguments: argparse.Namespace) -> Style | None:
    """Return the style in which -n finds colours that fill areas, if any is traced.

    That is ``"area"`` with --areas, ``"bars"`` with --bars, or else the
    style of a -c option that picks an area or bars, if there is one.
    """
    if arguments.areas or arguments.bars:
        return "area" if arguments.areas else "bars"
    return next(
        (s.style for s in arguments.colours if s.style and s.style in FILLED), None
    )


def _hinted(left_out: str) -> str:
    """Name the options that read colours that fill areas, if one was left out."""
    if "as it fills areas" not in left_out:
        return left_out
    return f"{left_out}; give --bars to read bars, or --areas to trace areas"


def _filled_left_out(colours: Sequence[Colour]) -> str:
    """Say that colours were left out of a drawing as they fill areas, if any."""
    left_out = "; ".join(f"#{bytes(c).hex()}, as it fills areas" for c in colours)
    return f"; left out {left_out}" if left_out else ""


def _written(selector: _Selector) -> str:
    """Return a -c option as it is written, such as 000000:solid2."""
    colour = bytes(selector.colour).hex()
    if selector.style is None:
        return colour
    number = selector.number if selector.number > 1 else ""
    return f"{colour}:{selector.style}{number}"


def _found_markers(
    image: Image,
    keys: Sequence[Point],
    plot: _Plot,
    record: metadata.InputRecord | None,
    *,
    key_image: Image | None = None,
) -> list[npt.NDArray[np.float64]]:
    """Find the series of markers in a plot, and print what was found.

    Warnings, such as of keys whose markers look alike, are printed, and how
    many markers each series has, as ``_counted`` prints them; and for each
    series, how many of its markers are ambiguous and how many are probably
    hidden, and where, in the plot's x units.

    Returns:
        The pixel positions of each series' markers.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        found = find_marker_series(
            image,
            keys,
            plot.calibration.origin,
            key_image=key_image,
            offset=plot.offset,
        )
    calibration = plot.calibration
    for warning in caught:
        _notice(str(warning.message), record)
    markers = _counted([series.points for series in found], keys, record)
    for number, series in enumerate(found, start=1):
        notes = []
        if np.any(series.ambiguous):
            places = _places(calibration, series.points[series.ambiguous])
            notes.append(
                f"{np.count_nonzero(series.ambiguous)} of them ambiguous near x = "
                f"{places}"
            )
        if len(series.hidden):
            places = _places(calibration, series.hidden)
            notes.append(f"{len(series.hidden)} probably hidden near x = {places}")
        if notes:
            message = f"series {number}: {len(series.points)} found, "
            _notice(message + ", and ".join(notes), record)
    return markers


def _places(calibration: Calibration, pixels: npt.NDArray[np.float64]) -> str:
    """Return the x data coordinates of pixel positions, written out.

    Each is rounded to the power of ten no larger than ``PLACE_PIXELS``
    pixels span there, as markers are several pixels across.
    """
    data = calibration.to_data(pixels)[:, 0]
    beside = calibration.to_data(pixels + np.array([PLACE_PIXELS, 0]))[:, 0]
    digits = -np.floor(np.log10(np.abs(beside - data)))
    return ", ".join(f"{round(x, int(n)):g}" for x, n in zip(data, digits, strict=True))


def _counted(
    markers: list[npt.NDArray[np.float64]],
    keys: Sequence[Point],
    record: metadata.InputRecord | None,
) -> list[npt.NDArray[np.float64]]:
    """Print how many markers were found in each series, and return them.

    A series without markers, whose key is given in ``keys``, gets a warning,
    as its key or the axes may be wrong.
    """
    counts = ", ".join(str(len(series)) for series in markers)
    print(f"plottracer: markers found in each series: {counts}", file=sys.stderr)
    for number, (series, (x, y)) in enumerate(zip(markers, keys, strict=True), 1):
        if not len(series):
            message = f"found no markers like the key at {x:g},{y:g}"
            _notice(f"series {number}: {message}", record)
    return markers


def _distinct(colours: list[Colour]) -> list[Colour]:
    """Return the colours to draw curves in, in the preview: their own, if distinct.

    Curves that share a colour, told apart by style, are each drawn in a
    colour of its own instead, as series of markers are.
    """
    if len(set(colours)) == len(colours):
        return colours
    return _series_colours(len(colours))


def _series_colours(count: int) -> list[Colour]:
    """Return a colour of its own for each of a number of series of markers."""
    return [SERIES_COLOURS[series % len(SERIES_COLOURS)] for series in range(count)]


def _marker_rings(
    keys: Sequence[Point],
    markers: Sequence[npt.NDArray[np.float64]],
    colours: Sequence[Colour],
) -> list[Ring]:
    """Return rings around each series' key and markers, in its colour, to preview."""
    rings: list[Ring] = []
    for key, series, colour in zip(keys, markers, colours, strict=True):
        rings += [(key, 6, colour), *((marker, 4, colour) for marker in series)]
    return rings


def _data(
    calibrations: Sequence[Calibration],
    curves: Sequence[npt.NDArray[np.float64]],
    bars: Sequence[ErrorBars] | None,
    *,
    aligned: bool,
    stacked: bool = False,
) -> list[npt.NDArray[np.float64]]:
    """Return the data of each curve, with the bounds of its error bars, if read.

    Each curve's points and bounds are mapped to data by its own calibration,
    that of the y-axis it is plotted against.

    Without error bars, a row of a curve's data holds a point's x and y.
    With them, it also holds the bounds that ``BOUNDS`` names, lower first
    even on a reversed axis, NaN where the point has none. If ``aligned``,
    the error bars' points are the curves' own, as markers and the points in
    a PDF are, and so are the bounds of bars and areas; otherwise each
    marker adds a row among those of its curve, sorted by x, in place of a
    row of the curve at its point, and the curve's other rows have no
    bounds. If ``stacked``, each bar and area has its own height, as
    ``_stacked`` gives it.
    """
    data = [
        calibration.to_data(curve)
        for calibration, curve in zip(calibrations, curves, strict=True)
    ]
    if bars is None:
        return data
    bounded = []
    for calibration, series in zip(calibrations, bars, strict=True):
        flipped = np.array([calibration.x_scale < 0, calibration.y_scale < 0])
        low, high = calibration.to_data(series.low), calibration.to_data(series.high)
        low, high = np.where(flipped, high, low), np.where(flipped, low, high)
        points = calibration.to_data(series.points)
        rows = np.column_stack([points, low[:, 1], high[:, 1], low[:, 0], high[:, 0]])
        bounded.append(_stacked(rows) if stacked else rows)
    if aligned:
        return bounded
    merged = []
    for traced, marked in zip(data, bounded, strict=True):
        middles = {(x, y) for x, y in marked[:, :2]}
        rows = traced[[(x, y) not in middles for x, y in traced]].reshape(-1, 2)
        unbounded = np.column_stack([rows, np.full((len(rows), len(BOUNDS)), np.nan)])
        both = np.vstack([unbounded, marked])
        merged.append(both[np.argsort(both[:, 0], kind="stable")])
    return merged


def _stacked(rows: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return a series' rows with each bar's or area's value less what it stands on.

    A bar's or area's value is the coordinate of its point that lies at one
    of its bounds, y, or x for bars that run across, and it stands on the
    other, the axis or the layer below, so the value becomes its own height,
    negative for a bar that hangs below its baseline. Rows without bounds,
    such as a curve's, stay as they are.
    """
    rows = rows.copy()
    for value, low, high in ((1, 2, 3), (0, 4, 5)):
        up = rows[:, value] == rows[:, high]
        down = ~up & (rows[:, value] == rows[:, low])
        rows[up, value] = rows[up, high] - rows[up, low]
        rows[down, value] = rows[down, low] - rows[down, high]
    return rows


def _bar_dots(
    bars: Sequence[ErrorBars],
    shift: tuple[float, float] | npt.NDArray[np.float64],
    scale: float = 1,
) -> list[npt.NDArray[np.float64]]:
    """Return each series' error bars as dots a pixel apart, to draw in the preview.

    Each bar runs from its point to one of its ends, with a cap across the
    end, ``_CAP`` pixels each side, and positions are scaled, then shifted,
    into the preview's pixels.
    """
    drawn = []
    for series in bars:
        points = series.points * scale + shift
        dots = [np.empty((0, 2))]
        for ends in (series.low * scale + shift, series.high * scale + shift):
            for axis in (0, 1):
                across = np.zeros(2)
                across[1 - axis] = _CAP
                for point, end in zip(points, ends[:, axis], strict=True):
                    if not math.isnan(end):
                        tip = point.copy()
                        tip[axis] = end
                        dots += [
                            _dotted(point, tip),
                            _dotted(tip - across, tip + across),
                        ]
        drawn.append(np.vstack(dots))
    return drawn


def _shape_dots(
    bounds: Sequence[ErrorBars],
    shift: tuple[float, float] | npt.NDArray[np.float64],
    scale: float = 1,
) -> list[npt.NDArray[np.float64]]:
    """Return each bar's box, or an area's edges, as dots, to draw in the preview.

    ``bounds`` holds those of each series, as ``_bounds`` gives them, and
    positions are scaled, then shifted, into the preview's pixels. A bar's
    box is drawn with dots a pixel apart, and an area's edges with a dot at
    each point's lower and upper bounds.
    """
    drawn = []
    for series in bounds:
        points = series.points * scale + shift
        low, high = series.low * scale + shift, series.high * scale + shift
        dots = [np.empty((0, 2))]
        for (x, _), (left, bottom), (right, top) in zip(points, low, high, strict=True):
            if math.isnan(left):  # an area, or a curve, with no bounds
                dots.append(np.array([[x, bottom], [x, top]]).reshape(-1, 2))
            else:
                corners = np.array(
                    [[left, bottom], [right, bottom], [right, top], [left, top]]
                )
                dots += [
                    _dotted(start, end)
                    for start, end in zip(
                        corners, np.roll(corners, 1, axis=0), strict=True
                    )
                ]
        drawn.append(np.vstack(dots))
    return [dots[~np.isnan(dots).any(axis=1)] for dots in drawn]


def _dotted(
    start: npt.NDArray[np.float64], end: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return points a pixel apart, or less, along a line from start to end."""
    count = math.ceil(math.dist(start, end)) + 1
    return np.linspace(start, end, count)


def _write(output: Path | None, tables: Sequence[_Table], protected: set[Path]) -> None:
    """Write one combined table to stdout, or one file per named panel."""
    panels = any(table.panel is not None for table in tables)
    if output is None or not panels:
        _write_csv(output or sys.stdout, tables, panels=panels)
        return
    groups: dict[Path, list[_Table]] = {}
    for table in tables:
        path = (
            output.with_stem(f"{output.stem}_{table.panel}") if table.panel else output
        )
        if path.resolve() in protected:
            msg = f"panel output would overwrite an input or preview: {path}"
            raise ValueError(msg)
        groups.setdefault(path, []).append(table)
    for path, group in groups.items():
        _write_csv(path, group, panels=False)
    print(f"plottracer: wrote {', '.join(map(str, groups))}", file=sys.stderr)


_CATEGORY_REACH = 0.05  # a curve this share of a step short of a category reaches it


def _at_categories(
    curve: npt.NDArray[np.float64], count: int
) -> npt.NDArray[np.float64]:
    """Return a curve at each of ``count`` categories along x, if there are any.

    A category's x is its number, from 0, and its y the curve's there,
    between its points, at each category that the curve spans, or falls
    short of by ``_CATEGORY_REACH`` of a step or less, as a trace may stop a
    pixel or two short of its last point; any other columns are empty. A
    curve of at most a point for each category, as bars and markers give,
    each nearest its own, gives each point at its category instead, as
    grouped bars lie beside theirs, with the bounds of its y; bounds of x
    between categories mean nothing. Without categories, the curve is
    returned as it is.
    """
    if not count or not len(curve):
        return curve
    nearest = np.round(curve[:, 0])
    if len(np.unique(nearest)) == len(curve):  # a point for each category
        inside = (nearest >= 0) & (nearest < count)
        rows = np.array(curve[inside], dtype=np.float64)
        rows[:, 0] = nearest[inside]
        rows[:, len(_XY) + BOUNDS.index("x_low") :] = np.nan
        return rows[np.argsort(rows[:, 0])]
    order = np.argsort(curve[:, 0], kind="stable")
    xs, ys = curve[order, 0], curve[order, 1]
    numbers = np.arange(count, dtype=np.float64)
    reach = (numbers >= xs[0] - _CATEGORY_REACH) & (numbers <= xs[-1] + _CATEGORY_REACH)
    rows = np.full((count, curve.shape[1]), np.nan)
    rows[:, 0], rows[:, 1] = numbers, np.interp(numbers, xs, ys)
    return np.asarray(rows[reach], dtype=np.float64)


def _named(categories: Sequence[str]) -> Callable[[float, int], str]:
    """Return a writer of a category's name, given its number."""

    def write(value: float, _: int) -> str:
        return categories[round(value)]

    return write


def _write_csv(file: Path | TextIO, tables: Sequence[_Table], *, panels: bool) -> None:
    """Write a common header and the rows of each source, panel and series.

    If any curve is plotted against a second y-axis, a column after the y
    column holds the values of such curves, and each row leaves empty the
    one of the two that its curve is not plotted against.
    """
    columns = {table.columns for table in tables}
    wide = any(len(table.columns) > len(_XY) for table in tables)
    names = columns.pop() if len(columns) == 1 else (*_XY, "y2")[: len(_XY) + wide]
    sources = tables[0].source is not None
    series = any(len(table.curves) > 1 or any(table.names) for table in tables)
    every = [curve for table in tables for curve in table.curves]
    # A curve's rows hold x and y, then the bounds of its error bars, if any.
    width = max((curve.shape[1] for curve in every), default=len(_XY))
    across = len(_XY) + BOUNDS.index("x_low")  # where bounds across start
    if all(np.isnan(curve[:, across:]).all() for curve in every):
        width = min(width, across)
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    fixed = [
        *(["source"] * sources),
        *(["panel"] * panels),
        *(["series"] * series),
    ]
    after = [
        *BOUNDS[: width - len(_XY)],
        *(("trace_low", "trace_high") if tables[0].ranges is not None else ()),
    ]
    writer.writerow([*fixed, *_distinct_columns(names, {*fixed, *after}), *after])
    for table in tables:
        across, *alongs = table.figures
        if table.dates:
            across = _date_figures(table.curves)
        labels = _distinct_series(table)
        for number, traced in enumerate(table.curves, start=1):
            curve = _at_categories(traced, len(table.categories))
            right = bool(table.sides) and table.sides[number - 1]
            along = alongs[right]
            figures = (across, along, along, along, across, across)  # as in BOUNDS
            cell: tuple[Callable[[float, int], str], ...] = (
                dates.cell,
                _cell,
                _cell,
                _cell,
                dates.cell,
                dates.cell,
            )
            cells_of = cell if table.dates else (_cell,) * len(cell)
            if table.categories:
                cells_of = (_named(table.categories), *cells_of[1:])
            start = [
                *[table.source] * sources,
                *[table.panel or ""] * panels,
                *[labels[number - 1]] * series,
            ]
            padding = [""] * max(0, width - curve.shape[1])
            shown = figures[: min(width, curve.shape[1])]
            for row in curve[:, :width]:
                written = zip(cells_of[: len(shown)], row, shown, strict=True)
                cells = [*(write(v, n) for write, v, n in written), *padding]
                if wide:  # the other y column is empty
                    cells.insert(len(_XY) - right, "")
                if table.ranges is not None:
                    extents = table.ranges[number - 1]
                    span = extents.get((row[0], row[1]), (math.nan, math.nan))
                    cells += map(_cell, span, (along, along), strict=True)
                writer.writerow([*start, *cells])
    if isinstance(file, Path):
        file.write_text(text.getvalue(), encoding="utf-8")
    else:
        file.write(text.getvalue())


def _distinct_columns(names: Sequence[str], taken: set[str]) -> list[str]:
    """Return the x, y and y2 columns' names, made distinct from all others.

    A name that another of them has too, or that a fixed column has, such as
    ``series`` or ``y_low``, gets its axis after it, as ``Value (x)``.
    """
    axes = ("x", "y", "right")
    distinct = [
        f"{name} ({axis})" if name in taken or names.count(name) > 1 else name
        for name, axis in zip(names, axes, strict=False)
    ]
    return [
        f"{name} {number}" if distinct.count(name) > 1 else name
        for number, name in enumerate(distinct, start=1)
    ]


def _distinct_series(table: _Table) -> list[str]:
    """Return the name of each of a table's series, numbering any that repeat.

    A series without a name is named by its number. Two series with the same
    legend label, ``data``, are written as ``data 1`` and ``data 2``, and
    said to be.
    """
    labels = [
        (table.names[index] if table.names else None) or str(index + 1)
        for index in range(len(table.curves))
    ]
    repeated = {label for label in labels if labels.count(label) > 1}
    for label in sorted(repeated):
        count = itertools.count(1)
        renamed = [
            f"{label} {next(count)}" if name == label else name for name in labels
        ]
        shown = ", ".join(name for name in renamed if name not in labels)
        print(
            f"plottracer: {_prefix(table.panel)}{labels.count(label)} series are "
            f"named {label}, so they are written as {shown}",
            file=sys.stderr,
        )
        labels = renamed
    return labels


def _cell(value: float, figures: int = _FIGURES) -> str:
    """Return a value as written in the CSV, or nothing if it is NaN."""
    return "" if math.isnan(value) else f"{value:.{figures}g}"


def _dated_tables(arguments: argparse.Namespace, *, dated: bool) -> list[_Table]:
    """Digitize an input, its x dates if ``dated`` by -p or if read from its x-axis.

    Dates read from an axis are recorded in the metadata, so that a replay
    writes them too.
    """
    tables = [replace(t, dates=dated or t.dates) for t in _digitize(arguments)]
    if arguments.record and any(table.dates for table in tables):
        arguments.record.dates = True
    return tables


def _symlog_option(text: str) -> tuple[str, float]:
    """Parse ``AXIS=C``: x or y, and the linear threshold of its symlog scale."""
    axis, equals, threshold = text.partition("=")
    try:
        value = float(threshold)
    except ValueError:
        value = math.nan
    if axis not in {"x", "y"} or not equals or not 0 < value < math.inf:
        msg = f"expected x=C or y=C, C a positive number, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return axis, value


def _date_figures(curves: Sequence[npt.NDArray[np.float64]]) -> int:
    """Return how many significant figures to write dates in days from 1970 with.

    They are ``_FIGURES``, and as many more as the largest date has figures
    before the span of the dates' first, up to ``_MOST_FIGURES``, as
    ``_figures`` gives an axis with an offset, so that dates a few days
    apart keep their hours.
    """
    days = np.concatenate([curve[:, 0] for curve in curves])
    days = days[np.isfinite(days)]
    if days.size == 0 or np.ptp(days) == 0:
        return _FIGURES
    ratio = np.max(np.abs(days)) / np.ptp(days)
    return min(_MOST_FIGURES, _FIGURES + max(0, math.ceil(math.log10(ratio))))


def _reference(text: str) -> Point:
    """Parse a reference point written as ``x,y``, x a number or an ISO date.

    A date, such as 2020-01-31 or 2020-01-31T12:00, is taken in days from
    1970, as ``dates.parse`` takes it.
    """
    x, comma, y = text.rpartition(",")
    try:
        float(x)
    except ValueError:
        if not comma:
            return _point(text)
        try:
            day = dates.parse(x)
        except ValueError:
            msg = (
                "expected a point written as x,y, x a number or an ISO date such as "
                f"2020-01-31, got {text!r}"
            )
            raise argparse.ArgumentTypeError(msg) from None
        return day, _point(f"0,{y}")[1]
    return _point(text)


def _save_preview(
    path: Path,
    image: Image,
    curves: Sequence[npt.NDArray[np.float64]],
    colours: Sequence[Colour],
    rings: Sequence[tuple[Point, int, Colour]],
) -> None:
    """Save a faded copy of the image with the curves and reference points on it.

    Each curve is drawn in its own colour, and rings of the given radii
    around points, such as the reference points, in theirs.
    """
    height = image.shape[0]
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    preview = cv2.cvtColor(255 - (255 - grey) // 3, cv2.COLOR_GRAY2BGR)
    for curve, (red, green, blue) in zip(curves, colours, strict=True):
        for x, y in curve:
            centre = (round(x), round(height - y))
            cv2.circle(preview, centre, 1, (blue, green, red), -1)
    for (x, y), radius, (red, green, blue) in rings:
        centre = (round(x), round(height - y))
        cv2.circle(preview, centre, radius, (blue, green, red), radius // 3)
    if not cv2.imwrite(os.fspath(path), preview, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
        msg = f"cannot write image {os.fspath(path)!r}"
        raise OSError(msg)


def _point(text: str) -> Point:
    """Parse a point written as ``x,y``."""
    try:
        x, y = (float(value) for value in text.split(","))
    except ValueError:
        msg = f"expected a point written as x,y, got {text!r}"
        raise argparse.ArgumentTypeError(msg) from None
    if not (math.isfinite(x) and math.isfinite(y)):
        msg = f"expected finite numbers in the point {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return x, y


def _box(text: str) -> Box:
    """Parse a box written as ``x0,y0,x1,y1``, its left, bottom, right and top."""
    try:
        left, bottom, right, top = (float(value) for value in text.split(","))
    except ValueError:
        msg = f"expected a box written as x0,y0,x1,y1, got {text!r}"
        raise argparse.ArgumentTypeError(msg) from None
    if not all(map(math.isfinite, (left, bottom, right, top))):
        msg = f"expected finite numbers in the box {text!r}"
        raise argparse.ArgumentTypeError(msg)
    if left >= right or bottom >= top:
        msg = f"expected a box whose x1 and y1 exceed its x0 and y0, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return left, bottom, right, top


def _angle(text: str) -> float:
    """Parse an angle in degrees."""
    try:
        angle = float(text)
    except ValueError:
        angle = math.nan
    if not math.isfinite(angle):
        msg = f"expected an angle in degrees, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return angle


def _count(text: str) -> int:
    """Parse a positive whole number."""
    try:
        count = int(text)
    except ValueError:
        count = 0
    if count < 1:
        msg = f"expected a positive whole number, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return count


def _side(text: str) -> str:
    """Parse a --y2 option: a -c option, or the position of a -m key.

    It is written as ``_written`` writes a -c option, or as ``x,y`` with
    each number written shortest, so that it matches the option that picks
    a curve, however it is typed.
    """
    if "," in text:
        x, y = _point(text)
        return f"{x:g},{y:g}"
    return _written(_selector(text))


def _selector(text: str) -> _Selector:
    """Parse a -c option: a colour, and perhaps a style and number.

    The colour is written in hexadecimal as ``RRGGBB``, with or without a
    ``#``, and may be followed by a colon, a style and a number from 1, such
    as ``000000:dashed``, ``000000:solid2`` or ``1f77b4:bars``.
    """
    match = re.fullmatch(
        r"#?([0-9a-f]{6})(?::([a-z]+)([1-9][0-9]*)?)?", text.strip(), re.IGNORECASE
    )
    if match is None:
        msg = f"expected a colour written as RRGGBB, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    red, green, blue = bytes.fromhex(match[1])
    if match[2] is None:
        return _Selector((red, green, blue))
    styles = [style for style in STYLES if style == match[2].lower()]
    if not styles:
        msg = f"expected a style of {', '.join(STYLES)}, got {text!r}"
        raise argparse.ArgumentTypeError(msg)
    return _Selector((red, green, blue), styles[0], int(match[3] or 1))
