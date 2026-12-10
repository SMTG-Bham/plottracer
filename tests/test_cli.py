"""Tests for the command-line interface, using the example plots."""

import argparse
import csv
import ctypes
import dataclasses
import datetime as dt
import gzip
import hashlib
import io
import json
import re
import runpy
import shlex
import sys
import warnings
from collections.abc import Callable, Sequence
from importlib import metadata as packages
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt
import pytest
from matplotlib import ticker
from matplotlib.axes import Axes as PlotAxes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.ticker import FixedLocator, FuncFormatter

from plottracer import (
    Axes,
    Calibration,
    Image,
    MarkerSeries,
    Panel,
    Point,
    Series,
    __version__,
    cli,
    dates,
    interactive,
    load_image,
    metadata,
)
from plottracer.calibration import to_symlog
from plottracer.cli import (
    _FIGURES,
    _by_colour,
    _by_name,
    _date_figures,
    _digitize,
    _distinct_columns,
    _names,
    _options,
    main,
)

type Curve = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]

EXAMPLES = Path(__file__).parents[1] / "examples"
POINTS = ["-p", "0,0", "-p", "10,0", "-p", "0,1"]
# The pixel positions of POINTS that examples/make_examples.py prints.
LOCATIONS = ["-l", "80,44", "-l", "576,44", "-l", "80,147"]
GRID_LOCATIONS = ["-l", "80,44", "-l", "576,44", "-l", "80,167"]
SPECTRUM = [str(EXAMPLES / "spectrum.png"), *POINTS]
GRID = [str(EXAMPLES / "grid.png"), *POINTS]
SERIES = [str(EXAMPLES / "series.png"), *POINTS, *LOCATIONS]
STYLES = [str(EXAMPLES / "styles.png"), *POINTS, *LOCATIONS]
LABELLED = str(EXAMPLES / "labelled.png")
# The pixel positions of POINTS, and of the legend's markers, that
# examples/make_examples.py prints.
MARKER_LOCATIONS = ["-l", "55,83", "-l", "627,83", "-l", "55,185"]
MARKER_KEYS = ["-m", "148,18", "-m", "260,18", "-m", "377,18", "-m", "483,18"]
MARKERS = [str(EXAMPLES / "markers.png"), *POINTS, *MARKER_LOCATIONS]
# The positions of the legend's markers in similar.png, overlapping.png and
# coloured.png, which examples/make_examples.py prints with LOCATIONS.
KEYED = ["-m", "98,339", "-m", "184,339", "-m", "270,339", "-m", "355,339"]
LOGARITHMIC = str(EXAMPLES / "logarithmic.png")
BINARY = str(EXAMPLES / "binary.png")
PANELS = str(EXAMPLES / "panels.png")
INSET = str(EXAMPLES / "inset.png")
LABELLED_PDF = str(EXAMPLES / "labelled.pdf")
# The positions of POINTS in series.pdf, in points, that
# examples/make_examples.py prints.
PDF_LOCATIONS = ["-l", "57.6,31.68", "-l", "414.72,31.68", "-l", "57.6,105.6"]
SERIES_PDF = [str(EXAMPLES / "series.pdf"), *POINTS, *PDF_LOCATIONS]
MARKERS_PDF = str(EXAMPLES / "markers.pdf")
STYLES_PDF = str(EXAMPLES / "styles.pdf")
# styles.pdf has the axes of series.pdf.
STYLES_AT_POINTS = [STYLES_PDF, *POINTS, *PDF_LOCATIONS]
# The positions of POINTS, and of the legend's markers, in markers.pdf, in
# points, that examples/make_examples.py prints.
MARKER_PDF_LOCATIONS = ["-l", "39.89,59.29", "-l", "451.44,59.29", "-l", "39.89,133.26"]
LABELLED_SVG = str(EXAMPLES / "labelled.svg")
MARKER_PDF_KEYS = [
    *("-m", "108.45,12.91", "-m", "187.85,12.91"),
    *("-m", "272.06,12.91", "-m", "347.51,12.91"),
]
# The colours of the series with error bars in errorbars.png and .pdf, from
# the top, and the pixel positions of POINTS in the image, and their
# positions in the PDF, in points, that examples/make_examples.py prints.
ERROR_COLOURS = ["-c", "1f77b4", "-c", "ff7f0e", "-c", "2ca02c", "-c", "d62728"]
ERROR_LOCATIONS = ["-l", "80,44", "-l", "576,44", "-l", "80,121"]
ERRORS = [str(EXAMPLES / "errorbars.png"), *ERROR_COLOURS, "--error-bars"]
ERRORS_PDF = [str(EXAMPLES / "errorbars.pdf"), *ERROR_COLOURS, "--error-bars"]
BOUNDED = "series,x,y,y_low,y_high,x_low,x_high"


def spectrum(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the curve that examples/make_examples.py draws in spectrum.png."""
    return 0.5 + 2 * np.exp(-2 * (x - 3) ** 2) + np.exp(-((x - 7) ** 2) / 2)


def damped(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the curve that examples/make_examples.py draws in grid.png."""
    return 1.2 + np.exp(-x / 4) * np.cos(2 * x)


def decay(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the blue curve that examples/make_examples.py draws in series.png."""
    return 2.5 * np.exp(-x / 3)


def growth(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the orange curve that examples/make_examples.py draws in series.png."""
    return 2.5 * (1 - np.exp(-x / 3))


def wave(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the green curve that examples/make_examples.py draws in series.png."""
    return 1.25 + np.sin(x) / 2


def ringing(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the curve that examples/make_examples.py draws in labelled.png."""
    return np.exp(-x / 4) * np.cos(2 * x)


def lowpass(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the curve that examples/make_examples.py draws in logarithmic.png."""
    return 1e3 / (1 + (x / 100) ** 2)


def quadratic(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the curve that examples/make_examples.py draws in binary.png."""
    return x**2 / 4


def trend(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the black line that examples/make_examples.py draws in series.png."""
    return 0.4 + 0.2 * x


def ripple(level: int) -> Curve:
    """Return a curve that examples/make_examples.py draws in similar.png."""
    return lambda x: 0.3 + 0.66 * level + 0.1 * np.sin(x + level)


def rising(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return a line that examples/make_examples.py draws in overlapping.png."""
    return 1.5 + 0.15 * (x - 5)


def falling(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return a line that examples/make_examples.py draws in overlapping.png."""
    return 1.5 - 0.15 * (x - 5)


def shallow(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return a line that examples/make_examples.py draws in overlapping.png."""
    return 1.5 + 0.05 * (x - 5)


def above(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return a line that examples/make_examples.py draws in overlapping.png."""
    return rising(x) + 0.05


def read_csv(text: str, header: str = "x,y") -> npt.NDArray[np.float64]:
    """Parse CSV output, checking its header."""
    first, _, body = text.partition("\n")
    assert first == header
    return np.loadtxt(body.splitlines(), delimiter=",", ndmin=2)


def read_bounds(text: str, header: str = BOUNDED) -> npt.NDArray[np.float64]:
    """Parse CSV output with the bounds of error bars, empty as NaN, and its header."""
    first, _, body = text.partition("\n")
    assert first == header
    return np.genfromtxt(body.splitlines(), delimiter=",", ndmin=2)


def error_bounds(series: int) -> tuple[npt.NDArray[np.float64], ...]:
    """Return the points and bounds of a series that make_examples.py draws.

    The series are those of errorbars.png, numbered from 1, from the top:
    each marker's x and y, and its ``y_low``, ``y_high``, ``x_low`` and
    ``x_high``, NaN where it has none.
    """
    curves: list[tuple[Curve, float, float, float]] = [
        (lambda x: 3.4 + np.sin(x) / 4, 0.2, 0.2, np.nan),
        (lambda x: 2.4 + np.cos(x) / 4, 0.1, 0.3, np.nan),
        (lambda x: 1.5 + np.sin(x / 2) / 5, 0.15, 0.15, 0.3),
        (lambda x: 0.6 + 0.15 * np.cos(x / 2), 0.2, 0.2, np.nan),
    ]
    curve, below, above, across = curves[series - 1]
    x = np.arange(0.5, 10, 1.0)
    y = curve(x)
    return x, y, y - below, y + above, x - across, x + across


def assert_follows(data: npt.NDArray[np.float64], curve: Curve) -> None:
    """Check that x and y columns follow the true curve across the whole x-axis."""
    assert data[:, 0].min() < 0.1
    assert data[:, 0].max() > 9.9
    np.testing.assert_allclose(data[:, 1], curve(data[:, 0]), atol=0.04)


def assert_recovers(text: str, curve: Curve, header: str = "x,y") -> None:
    """Check that CSV output follows the true curve."""
    assert_follows(read_csv(text, header), curve)


def assert_follows_lowpass(data: npt.NDArray[np.float64]) -> None:
    """Check that x and y columns follow lowpass on logarithmic axes, x from 1 to 10^4.

    The y values must be within 0.03 decades, or 7 percent, of the true ones.
    """
    assert data[:, 0].min() < 1.1
    assert data[:, 0].max() > 9000
    np.testing.assert_allclose(
        np.log10(data[:, 1]), np.log10(lowpass(data[:, 0])), atol=0.03
    )


def assert_recovers_series(text: str, curves: Sequence[Curve]) -> None:
    """Check that each series in CSV output follows its true curve, in order."""
    data = read_csv(text, header="series,x,y")
    assert set(data[:, 0]) == set(range(1, len(curves) + 1))
    for series, curve in enumerate(curves, start=1):
        assert_follows(data[data[:, 0] == series, 1:], curve)


def test_writes_csv_to_standard_output(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*SPECTRUM, *LOCATIONS]) == 0
    assert_recovers(capsys.readouterr().out, spectrum)


def test_reads_reference_points_taken_a_little_below_the_axis(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 5 pixels below the x-axis line, where tracing once crashed (#32).
    assert main([*SPECTRUM, "-l", "80,39", "-l", "576,39", "-l", "80,147"]) == 0
    data = read_csv(capsys.readouterr().out)
    # The points are those traced from the axis line, though the reference
    # points calibrate them as given, 5 pixels low.
    np.testing.assert_allclose(data[:, 1], spectrum(data[:, 0]), atol=0.1)


def test_writes_csv_and_preview_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output, preview = tmp_path / "data.csv", tmp_path / "preview.png"

    arguments = [*SPECTRUM, *LOCATIONS, "-o", str(output), "--preview", str(preview)]
    assert main(arguments) == 0

    assert capsys.readouterr().out == ""
    assert_recovers(output.read_text(), spectrum)
    image = cv2.imread(str(preview))
    assert image is not None
    assert image.shape == (400, 640, 3)


def test_removes_grids(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*GRID, *GRID_LOCATIONS, "--remove-grid"]) == 0
    assert_recovers(capsys.readouterr().out, damped)


def test_traces_several_series_and_prints_their_colours(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([*SERIES, "-n", "4"]) == 0

    captured = capsys.readouterr()
    colours = "-c 2ca02c -c 1f77b4 -c ff7f0e -c 000000"  # the most pixels first
    assert captured.err == f"plottracer: colours: {colours}\n"
    assert_recovers_series(captured.out, [wave, decay, growth, trend])


def test_says_when_the_image_is_greyscale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The blue and green curves of series.png become the same grey.
    image = tmp_path / "grey.png"
    grey = cv2.imread(str(EXAMPLES / "series.png"), cv2.IMREAD_GRAYSCALE)
    assert grey is not None
    cv2.imwrite(str(image), grey)

    assert main([str(image), *POINTS, *LOCATIONS, "-n", "4"]) == 0

    # The two curves of one grey are told apart by where they run.
    captured = capsys.readouterr()
    assert captured.err == (
        "plottracer: the image is greyscale, so curves of different colours may "
        "share a grey\n"
        "plottracer: colours: -c 919191 -c 000000 -c 5c5c5c:solid -c 5c5c5c:solid2\n"
    )
    assert_recovers_series(captured.out, [growth, trend, decay, wave])

    assert main([str(image), *POINTS, *LOCATIONS, "-c", "5c5c5c"]) == 0
    warning = capsys.readouterr().err
    assert "2 curves" in warning
    assert "5c5c5c" in warning


def test_traces_the_given_colours(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preview = tmp_path / "preview.png"

    arguments = [*SERIES, "-c", "1f77b4", "-c", "#FF7F0E", "--preview", str(preview)]
    assert main(arguments) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    assert_recovers_series(captured.out, [decay, growth])
    image = cv2.imread(str(preview))
    assert image is not None
    for blue, green, red in [(180, 119, 31), (14, 127, 255)]:  # each curve's colour
        assert np.any(np.all(image == (blue, green, red), axis=-1))


def test_finds_series_by_their_markers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preview = tmp_path / "preview.png"

    assert main([*MARKERS, *MARKER_KEYS, "--preview", str(preview)]) == 0

    captured = capsys.readouterr()
    data = marker_csv(captured.out, ["Decay", "Growth", "Wave", "Trend"])
    counts = [np.count_nonzero(data[:, 0] == series) for series in range(1, 5)]
    found = ", ".join(map(str, counts))
    assert captured.err.startswith(
        f"plottracer: markers found in each series: {found}\n"
    )
    # The markers lie every half unit from 0.5 to 9.5, even where the series
    # cross.
    assert_marks(data, [decay, growth, wave, trend], [19, 19, 19, 19])
    image = cv2.imread(str(preview))
    assert image is not None
    for red, green, blue in cli.SERIES_COLOURS[:4]:  # each series' colour
        assert np.any(np.all(image == (blue, green, red), axis=-1))


def marker_csv(
    text: str, names: Sequence[str], header: str = "series,x,y"
) -> npt.NDArray[np.float64]:
    """Map the printed names to their requested positions for numeric checks."""
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == header.split(",")
    return np.asarray(
        [
            [
                int(row[0]) if row[0].isdigit() else names.index(row[0]) + 1,
                *map(float, row[1:]),
            ]
            for row in rows[1:]
        ]
    )


def assert_marks(
    data: npt.NDArray[np.float64], curves: Sequence[Curve], counts: Sequence[int]
) -> None:
    """Check how many of each series' markers lie on its true curve.

    The markers lie every half unit from 0.5 to 9.5, and each series gives
    ``counts`` of them, within 0.03 of its curve, and no others.
    """
    for series, (curve, count) in enumerate(zip(curves, counts, strict=True), 1):
        points = data[data[:, 0] == series, 1:]
        on_curve = (np.abs(points[:, 0] - np.round(2 * points[:, 0]) / 2) < 0.03) & (
            np.abs(points[:, 1] - curve(points[:, 0])) < 0.03
        )
        assert np.count_nonzero(on_curve) == count
        assert len(points) == count


def test_tells_apart_markers_alike_in_shape(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([str(EXAMPLES / "similar.png"), *POINTS, *LOCATIONS, *KEYED]) == 0

    captured = capsys.readouterr()
    # Circles look like hexagons and octagons at 6 points, but are told apart.
    assert captured.err == (
        "plottracer: the markers of the keys at 98,339 and 270,339 look alike at "
        "this size, so some may be taken for each other\n"
        "plottracer: the markers of the keys at 98,339 and 355,339 look alike at "
        "this size, so some may be taken for each other\n"
        "plottracer: markers found in each series: 19, 19, 19, 19\n"
        "plottracer: legend (in this plot): Series 1 = -m 99,338.5, "
        "Series 2 = -m 184.5,339, Series 3 = -m 270.5,338.5, Series 4 = -m 356,338.5\n"
    )
    data = marker_csv(captured.out, [f"Series {i}" for i in range(1, 5)])
    assert_marks(data, [ripple(level) for level in range(4)], [19] * 4)


def test_tells_apart_markers_of_one_shape_by_colour(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([str(EXAMPLES / "coloured.png"), *POINTS, *LOCATIONS, *KEYED]) == 0

    captured = capsys.readouterr()
    assert captured.err == (
        "plottracer: markers found in each series: 19, 19, 19, 19\n"
        "plottracer: legend (in this plot): Series 1 = -c 1f77b4, "
        "Series 2 = -c ff7f0e, Series 3 = -c 2ca02c, Series 4 = -c d62728\n"
    )
    data = marker_csv(captured.out, [f"Series {i}" for i in range(1, 5)])
    assert_marks(data, [ripple(level) for level in range(4)], [19] * 4)


def test_finds_markers_partly_hidden_and_reports_those_hidden(
    capsys: pytest.CaptureFixture[str],
) -> None:
    image = str(EXAMPLES / "overlapping.png")

    assert main([image, *POINTS, *LOCATIONS, *KEYED]) == 0

    # Diamonds cover the tops of the circles; the series cross at x = 5, where
    # a square hides a circle altogether, and two markers hide the circle at
    # 5.5 and at 4, but for the lower edge.
    captured = capsys.readouterr()
    assert captured.err.startswith(
        "plottracer: markers found in each series: 17, 20, 19, 18\n"
        "plottracer: series 1: 17 found, 2 probably hidden near x = 4, 5\n"
        "plottracer: series 4: 18 found, 1 probably hidden near x = 5\n"
    )
    data = marker_csv(captured.out, ["Series 1", "Series 2", "Series 3", "Series 4"])
    on_curves = [17, 19, 18, 17]
    for series, (curve, count) in enumerate(
        zip([rising, falling, shallow, above], on_curves, strict=True), start=1
    ):
        points = data[data[:, 0] == series, 1:]
        assert (
            np.count_nonzero(np.abs(points[:, 1] - curve(points[:, 0])) < 0.03) == count
        )


@pytest.mark.parametrize("quality", [60, 25])
def test_finds_markers_in_compressed_images(
    quality: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    compressed = tmp_path / "markers.jpg"
    image = cv2.imread(MARKERS[0])
    assert image is not None
    cv2.imwrite(str(compressed), image, [cv2.IMWRITE_JPEG_QUALITY, quality])

    assert main([str(compressed), *MARKERS[1:], *MARKER_KEYS]) == 0

    data = marker_csv(capsys.readouterr().out, ["Decay", "Growth", "Wave", "Trend"])
    assert_marks(data, [decay, growth, wave, trend], [19, 19, 19, 19])


def test_reports_markers_ambiguous_hidden_or_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # On markers.png, x runs from 0 at pixel 55 to 10 at 627.
    found = [
        MarkerSeries(
            np.array([[112.2, 100], [140.8, 100]]),
            np.array([True, False]),
            np.empty((0, 2)),
        ),
        MarkerSeries(
            np.array([[112.2, 120], [198, 120]]),
            np.array([False, True]),
            np.array([[140.8, 120], [169.6, 120]]),
        ),
        MarkerSeries(np.empty((0, 2)), np.empty(0, dtype=np.bool_), np.empty((0, 2))),
    ]

    def find(
        _image: Image, _keys: Sequence[Point], _origin: Point, **_kwargs: object
    ) -> list[MarkerSeries]:
        warnings.warn("two keys look alike", stacklevel=2)
        return found

    monkeypatch.setattr(cli, "find_marker_series", find)
    assert main([*MARKERS, *MARKER_KEYS[:6]]) == 0

    assert capsys.readouterr().err.startswith(
        "plottracer: two keys look alike\n"
        "plottracer: markers found in each series: 2, 2, 0\n"
        "plottracer: series 3: found no markers like the key at 377,18\n"
        "plottracer: series 1: 2 found, 1 of them ambiguous near x = 1\n"
        "plottracer: series 2: 2 found, 1 of them ambiguous near x = 2.5, and 2 "
        "probably hidden near x = 1.5, 2\n"
    )


def draw_scatter(
    path: Path, *, errors: bool = False
) -> tuple[npt.NDArray[np.float64], list[str], npt.NDArray[np.float64]]:
    """Draw 40 markers scattered about a plot, as in #63, with error bars or not.

    Returns:
        The markers' points; the -p and -l options that place the corners of
        the axes, so that the plot area is the axes'; and how many pixels a
        unit spans, along x and y.
    """
    random = np.random.default_rng(1)
    x, y = random.uniform(0, 10, 40), random.uniform(0, 5, 40)
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    if errors:
        axes.errorbar(x, y, yerr=0.3, fmt="o")
    else:
        axes.scatter(x, y)
    figure.savefig(path, dpi=100)
    (left, right), (bottom, top) = axes.get_xlim(), axes.get_ylim()
    corners = [(left, bottom), (right, bottom), (left, top)]
    options = []
    for (across, up), (column, row) in zip(
        corners, axes.transData.transform(corners), strict=True
    ):
        options += ["-p", f"{across:.9g},{up:.9g}", "-l", f"{column},{row}"]
    scale = axes.transData.transform((1, 1)) - axes.transData.transform((0, 0))
    return np.column_stack([x, y]), options, scale


def scatter_errors(
    text: str,
    truth: npt.NDArray[np.float64],
    scale: npt.NDArray[np.float64],
    header: str = "x,y",
) -> npt.NDArray[np.float64]:
    """Return how far each marker lies from the nearest row of the output, in pixels.

    The output's first two columns are x and y, and a unit spans ``scale``
    pixels along each.
    """
    first, _, body = text.partition("\n")
    assert first == header
    data = np.genfromtxt(body.splitlines(), delimiter=",", ndmin=2)[:, :2]
    assert len(data) == len(truth)
    apart = np.linalg.norm((truth[:, None] - data[None]) * scale, axis=2)
    return np.asarray(apart.min(axis=1))


def test_reads_a_scatter_plot_a_row_per_marker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Without options, as the markers alone are blobs of one size, scattered,
    # not a curve through some of them (#63).
    path = tmp_path / "scatter.png"
    truth, _, scale = draw_scatter(path)

    assert main([str(path)]) == 0

    captured = capsys.readouterr()
    assert "looks like markers" not in captured.err
    # Within the pixel or so by which matplotlib moves markers onto whole
    # pixels, and the tick labels read.
    assert np.all(scatter_errors(captured.out, truth, scale) < 2)


def test_reads_a_scatter_plot_with_error_bars_asked_for(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "scatter.png"
    truth, corners, scale = draw_scatter(path)

    assert main([str(path), *corners, "--error-bars"]) == 0

    # The markers have no error bars, but are found all the same, each
    # within the pixel each way by which matplotlib moves it onto whole pixels.
    text = capsys.readouterr().out
    assert np.all(scatter_errors(text, truth, scale, "x,y,y_low,y_high") < 1.5)


def test_says_when_markers_alone_cannot_be_read_without_m(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Error bars on every marker leave none clear of them to take.
    path = tmp_path / "errors.png"
    _, corners, _ = draw_scatter(path, errors=True)

    assert main([str(path), *corners]) == 0

    assert capsys.readouterr().err == (
        "plottracer: #1f77b4 looks like markers; give -m X,Y at one of them\n"
    )


def test_tells_curves_of_one_colour_apart_by_style(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([*STYLES, "-n", "3"]) == 0

    captured = capsys.readouterr()
    options = "-c 000000:solid -c 000000:dashed -c 000000:dotted"  # most pixels first
    assert captured.err == (
        "plottracer: the image is greyscale, so curves of different colours may "
        f"share a grey\nplottracer: colours: {options}\n"
    )
    assert_recovers_styles(captured.out, [decay, growth, wave])


def test_traces_the_given_styles(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*STYLES, "-c", "000000:dotted", "-c", "000000:solid"]) == 0

    assert_recovers_styles(capsys.readouterr().out, [wave, decay])


def assert_recovers_styles(text: str, curves: Sequence[Curve]) -> None:
    """Check that each series in CSV output follows its true curve, in order.

    A dashed or dotted curve may start and end a gap in from the axes.
    """
    data = read_csv(text, header="series,x,y")
    assert set(data[:, 0]) == set(range(1, len(curves) + 1))
    for series, curve in enumerate(curves, start=1):
        x, y = data[data[:, 0] == series, 1:].T
        assert x.min() < 0.15
        assert x.max() > 9.85
        np.testing.assert_allclose(y, curve(x), atol=0.04)


def test_writes_one_series_without_a_series_column(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([*SERIES, "-c", "2ca02c"]) == 0
    assert_recovers(capsys.readouterr().out, wave)


def test_handles_dark_images(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dark = tmp_path / "dark.png"
    image = cv2.imread(str(EXAMPLES / "spectrum.png"))
    assert image is not None
    cv2.imwrite(str(dark), cv2.bitwise_not(image))

    assert main([str(dark), *POINTS, *LOCATIONS]) == 0
    assert_recovers(capsys.readouterr().out, spectrum)


def test_asks_for_missing_locations_and_prints_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[Sequence[str]] = []

    def pick_points(_image: Image, labels: Sequence[str]) -> list[Point]:
        asked.append(labels)
        return [(80, 44), (576, 44), (80, 147)]

    monkeypatch.setattr(interactive, "pick_points", pick_points)

    assert main(SPECTRUM) == 0
    assert asked == [["0,0", "10,0", "0,1"]]
    captured = capsys.readouterr()
    assert captured.err == f"plottracer: locations: {' '.join(LOCATIONS)}\n"
    assert_recovers(captured.out, spectrum)


@pytest.mark.parametrize(
    ("arguments", "option"),
    [
        (SPECTRUM, "-l"),
        ([*SERIES, "-p2", "0,0", "-p2", "10,0", "-p2", "0,1"], "-l2"),
        ([LABELLED_PDF, *POINTS], "-l"),
    ],
)
def test_missing_locations_without_a_display_name_the_option(
    arguments: list[str],
    option: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Qt would abort the process, so plottracer refuses first (#93)."""
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")

    assert main(arguments) == 1
    assert capsys.readouterr().err.endswith(
        "error: no display to click reference points on; "
        f"give their positions with {option}\n"
    )


def test_reads_the_axes_without_reference_points(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preview = tmp_path / "preview.png"

    assert main([LABELLED, "--preview", str(preview)]) == 0

    captured = capsys.readouterr()
    assert captured.err == (
        'plottracer: x-axis "Time (s)" with ticks at 0, 2, 4, 6, 8, 10\n'
        'plottracer: y-axis "Voltage (mV)" with ticks at '
        "-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1\n"
    )
    assert_recovers(captured.out, ringing, header="Time (s),Voltage (mV)")
    image = cv2.imread(str(preview))
    assert image is not None
    assert np.any(np.all(image == (255, 0, 0), axis=-1))  # the ticks, in blue


def test_reads_logarithmic_axes(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([LOGARITHMIC]) == 0

    captured = capsys.readouterr()
    assert captured.err == (
        'plottracer: logarithmic x-axis "Frequency (Hz)" with ticks at '
        "1, 10, 100, 1000, 10000\n"
        'plottracer: logarithmic y-axis "Power (mW)" with ticks at '
        "0.1, 1, 10, 100, 1000\n"
    )
    assert_follows_lowpass(read_csv(captured.out, "Frequency (Hz),Power (mW)"))


def test_reads_powers_of_two(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([BINARY]) == 0

    captured = capsys.readouterr()
    assert captured.err == (
        'plottracer: logarithmic x-axis "Size (KiB)" with ticks at 1, 2, 4, 8, 16\n'
        'plottracer: logarithmic y-axis "Time (ms)" with ticks at '
        "0.25, 0.5, 1, 2, 4, 8, 16, 32, 64\n"
    )
    data = read_csv(captured.out, "Size (KiB),Time (ms)")
    assert data[:, 0].min() < 1.1
    assert data[:, 0].max() > 15
    # Within 0.03 doublings, or 2 percent, of the true values.
    np.testing.assert_allclose(
        np.log2(data[:, 1]), np.log2(quadratic(data[:, 0])), atol=0.03
    )


def test_calibrates_logarithmic_axes_from_reference_points(
    capsys: pytest.CaptureFixture[str],
) -> None:
    points = ["-p", "1,0.1", "-p", "1e4,0.1", "-p", "1,1e3"]
    # The pixel positions of the points that examples/make_examples.py prints.
    locations = ["-l", "93,66", "-l", "610,66", "-l", "93,380"]

    assert main([LOGARITHMIC, *points, *locations, "--log", "xy"]) == 0
    assert_follows_lowpass(read_csv(capsys.readouterr().out))


def spectrum_panel(
    label: str | None, titles: tuple[str | None, str | None] = ("E", "I")
) -> Panel:
    """Return the spectrum example as a panel, with its axes as though read."""
    calibration = Calibration.from_points(
        [(0, 0), (10, 0), (0, 1)], [(80, 44), (576, 44), (80, 147)]
    )
    axes = Axes(calibration, ((80, 0), (576, 10)), ((44, 0), (147, 1)), *titles)
    return Panel(label, load_image(EXAMPLES / "spectrum.png"), (0, 0), axes)


def test_quotes_titles_in_the_csv_header(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    panel = spectrum_panel(None, ("E, eV", None))
    monkeypatch.setattr(cli, "read_panels", lambda _image: [panel])

    assert main([str(EXAMPLES / "spectrum.png")]) == 0

    captured = capsys.readouterr()
    assert captured.err == (
        'plottracer: x-axis "E, eV" with ticks at 0, 10\n'
        "plottracer: y-axis with ticks at 0, 1\n"
    )
    assert_recovers(captured.out, spectrum, header='"E, eV",y')


def test_reads_each_panel_of_a_figure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output, preview = tmp_path / "panels.csv", tmp_path / "preview.png"

    assert main([PANELS, "-o", str(output), "--preview", str(preview)]) == 0

    paths = [tmp_path / f"panels_{letter}.csv" for letter in "abcd"]
    assert capsys.readouterr().err == (
        'plottracer: panel a: x-axis "Energy (eV)" with ticks at 0, 2, 4, 6, 8, 10\n'
        'plottracer: panel a: y-axis "Intensity" with ticks at '
        "0, 0.5, 1, 1.5, 2, 2.5, 3\n"
        'plottracer: panel b: x-axis "Time (s)" with ticks at 0, 2, 4, 6, 8, 10\n'
        'plottracer: panel b: y-axis "Voltage (mV)" with ticks at '
        "-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1\n"
        'plottracer: panel c: x-axis "Depth (m)" with ticks at 0, 2, 4, 6, 8, 10\n'
        'plottracer: panel c: y-axis "Temperature (K)" with ticks at '
        "0, 0.5, 1, 1.5, 2, 2.5, 3\n"
        'plottracer: panel d: logarithmic x-axis "Frequency (Hz)" with ticks at '
        "1, 10, 100, 1000, 10000\n"
        'plottracer: panel d: logarithmic y-axis "Power (mW)" with ticks at '
        "0.1, 1, 10, 100, 1000\n"
        f"plottracer: wrote {', '.join(map(str, paths))}\n"
    )
    assert not output.exists()
    for path, curve, header in zip(
        paths[:3],
        [spectrum, ringing, growth],
        ["Energy (eV),Intensity", "Time (s),Voltage (mV)", "Depth (m),Temperature (K)"],
        strict=True,
    ):
        data = read_csv(path.read_text(), header)
        # The panels are narrower than the other examples, so the curves
        # start and end further from the axes, three pixels in.
        assert data[:, 0].min() < 0.15
        assert data[:, 0].max() > 9.85
        np.testing.assert_allclose(data[:, 1], curve(data[:, 0]), atol=0.04)
    assert_follows_lowpass(read_csv(paths[3].read_text(), "Frequency (Hz),Power (mW)"))
    image = cv2.imread(str(preview))
    assert image is not None
    assert image.shape == (600, 800, 3)


def read_panel_csv(text: str, header: str) -> dict[str, npt.NDArray[np.float64]]:
    """Parse CSV output with a panel column, checking its header."""
    first, *rows = text.splitlines()
    assert first == header
    panels = dict.fromkeys(row.partition(",")[0] for row in rows)
    return {
        panel: np.loadtxt(
            [row.partition(",")[2] for row in rows if row.startswith(f"{panel},")],
            delimiter=",",
            ndmin=2,
        )
        for panel in panels
    }


@pytest.mark.parametrize(
    ("titles", "header"), [(("E", "I"), "panel,E,I"), (("t", None), "panel,x,y")]
)
def test_writes_panels_to_standard_output_with_a_panel_column(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    titles: tuple[str | None, str | None],
    header: str,
) -> None:
    # The second panel has no label, so takes its number.
    found = [spectrum_panel("a"), spectrum_panel(None, titles)]
    monkeypatch.setattr(cli, "read_panels", lambda _image: found)

    assert main([str(EXAMPLES / "spectrum.png"), "-n", "1"]) == 0

    captured = capsys.readouterr()
    y_title = f' "{titles[1]}"' if titles[1] else ""
    assert captured.err.splitlines() == [
        'plottracer: panel a: x-axis "E" with ticks at 0, 10',
        'plottracer: panel a: y-axis "I" with ticks at 0, 1',
        f'plottracer: panel 2: x-axis "{titles[0]}" with ticks at 0, 10',
        f"plottracer: panel 2: y-axis{y_title} with ticks at 0, 1",
        "plottracer: panel a: colours: -c 000000",
        "plottracer: panel 2: colours: -c 000000",
    ]
    data = read_panel_csv(captured.out, header)
    assert list(data) == ["a", "2"]
    for panel in data.values():
        assert_follows(panel, spectrum)


def blank(panel: Panel) -> Panel:
    """Return a panel whose image is blank, so it has no curve to trace."""
    return dataclasses.replace(panel, image=np.full_like(panel.image, 255))


def test_reports_panels_left_out(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def read_panels(_image: Image) -> list[Panel]:
        warnings.warn("left out the panel at 1,2, as ...", stacklevel=1)
        return [spectrum_panel("a"), blank(spectrum_panel("b"))]

    monkeypatch.setattr(cli, "read_panels", read_panels)

    assert main([str(EXAMPLES / "spectrum.png")]) == 0

    captured = capsys.readouterr()
    lines = captured.err.splitlines()
    assert lines[0] == "plottracer: left out the panel at 1,2, as ..."
    assert lines[-1].startswith(
        "plottracer: left out panel b, as its curves cannot be traced: "
    )
    data = read_panel_csv(captured.out, "panel,E,I")
    assert list(data) == ["a"]


def test_needs_a_panel_whose_curves_can_be_traced(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    found = [blank(spectrum_panel("a")), blank(spectrum_panel("b"))]
    monkeypatch.setattr(cli, "read_panels", lambda _image: found)

    assert main([str(EXAMPLES / "spectrum.png")]) == 1
    assert capsys.readouterr().err.endswith(
        "plottracer: error: cannot trace the curves of any of the 2 panels\n"
    )


def test_reports_an_invalid_marker_key_across_panels(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    found = [spectrum_panel("a"), spectrum_panel("b")]
    monkeypatch.setattr(cli, "read_panels", lambda _image: found)

    assert main([str(EXAMPLES / "spectrum.png"), "-m", "148,18"]) == 1
    assert capsys.readouterr().err.endswith(
        "plottracer: error: cannot trace the curves of any of the 2 panels\n"
    )


def test_reads_an_inset_as_a_plot_of_its_own(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "decay.csv"

    assert main([INSET, "-o", str(output)]) == 0

    paths = [output, tmp_path / "decay_inset.csv"]
    assert capsys.readouterr().err == (
        'plottracer: x-axis "Time (s)" with ticks at 0, 2, 4, 6, 8, 10\n'
        'plottracer: y-axis "Voltage (mV)" with ticks at 0, 0.5, 1, 1.5, 2, 2.5, 3\n'
        "plottracer: panel inset: x-axis with ticks at 6, 7, 8, 9, 10\n"
        "plottracer: panel inset: y-axis with ticks at 0.1, 0.2, 0.3\n"
        f"plottracer: wrote {', '.join(map(str, paths))}\n"
    )
    # The plot's curve is traced without the inset's, and the inset's in
    # its own units, over x from 6 to 10.
    assert_recovers(output.read_text(), decay, header="Time (s),Voltage (mV)")
    data = read_csv(paths[1].read_text())
    assert data[:, 0].min() < 6.1
    assert data[:, 0].max() > 9.9
    np.testing.assert_allclose(data[:, 1], decay(data[:, 0]), atol=0.005)


def inset_of(panel: Panel) -> Panel:
    """Return the spectrum example as an inset of a panel."""
    return dataclasses.replace(spectrum_panel(None), inset_of=panel)


def test_writes_insets_to_files_of_their_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plot = spectrum_panel(None)
    monkeypatch.setattr(cli, "read_panels", lambda _image: [plot, inset_of(plot)])
    output = tmp_path / "out.csv"

    assert main([str(EXAMPLES / "spectrum.png"), "-o", str(output)]) == 0

    # The plot holding the inset has no name, so is written to out.csv.
    paths = [output, tmp_path / "out_inset.csv"]
    assert capsys.readouterr().err.splitlines() == [
        'plottracer: x-axis "E" with ticks at 0, 10',
        'plottracer: y-axis "I" with ticks at 0, 1',
        'plottracer: panel inset: x-axis "E" with ticks at 0, 10',
        'plottracer: panel inset: y-axis "I" with ticks at 0, 1',
        f"plottracer: wrote {', '.join(map(str, paths))}",
    ]
    for path in paths:
        assert_recovers(path.read_text(), spectrum, header="E,I")


def test_writes_insets_to_standard_output_with_a_panel_column(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plot = spectrum_panel(None)
    monkeypatch.setattr(cli, "read_panels", lambda _image: [plot, inset_of(plot)])

    assert main([str(EXAMPLES / "spectrum.png")]) == 0

    # The plot holding the inset has no name, so its panel is empty.
    data = read_panel_csv(capsys.readouterr().out, "panel,E,I")
    assert list(data) == ["", "inset"]
    for panel in data.values():
        assert_follows(panel, spectrum)


def test_reports_a_plot_with_insets_left_out(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plot = blank(spectrum_panel(None))
    monkeypatch.setattr(cli, "read_panels", lambda _image: [plot, inset_of(plot)])

    assert main([str(EXAMPLES / "spectrum.png")]) == 0

    captured = capsys.readouterr()
    assert captured.err.splitlines()[-1].startswith(
        "plottracer: left out the plot, as its curves cannot be traced: "
    )
    assert list(read_panel_csv(captured.out, "panel,E,I")) == ["inset"]


def test_names_insets_after_their_panels() -> None:
    a, b = spectrum_panel("a"), spectrum_panel(None)
    plot = spectrum_panel(None)

    assert _names([a, inset_of(a), b, inset_of(b), inset_of(b)]) == [
        "a",
        "a_inset",
        "2",
        "2_inset1",
        "2_inset2",
    ]
    assert _names([plot, inset_of(plot), inset_of(plot)]) == [None, "inset1", "inset2"]


def test_finds_markers_in_a_plot_with_insets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calibration = Calibration.from_points(
        [(0, 0), (10, 0), (0, 1)], [(55, 83), (627, 83), (55, 185)]
    )
    axes = Axes(calibration, ((55, 0), (627, 10)), ((83, 0), (185, 1)), None, None)
    plot = Panel(None, load_image(EXAMPLES / "markers.png"), (0, 0), axes)
    inset = dataclasses.replace(plot, inset_of=plot)
    monkeypatch.setattr(cli, "read_panels", lambda _image: [plot, inset])

    assert main([str(EXAMPLES / "markers.png"), *MARKER_KEYS]) == 0

    # The inset is left out, as the markers are those of one plot.
    captured = capsys.readouterr()
    assert "inset" not in captured.err
    data = marker_csv(captured.out, ["Decay", "Growth", "Wave", "Trend"])
    assert set(data[:, 0]) == {1, 2, 3, 4}


@pytest.mark.usefixtures("without_ocr")
def test_reports_a_missing_ocr_extra(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([LABELLED]) == 1
    assert "needs the ocr extra" in capsys.readouterr().err


def test_reads_pdf_files_exactly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preview = tmp_path / "preview.png"

    assert main([LABELLED_PDF, "--preview", str(preview)]) == 0

    captured = capsys.readouterr()
    assert captured.err == (
        'plottracer: x-axis "Time (s)" with ticks at 0, 2, 4, 6, 8, 10\n'
        'plottracer: y-axis "Voltage (mV)" with ticks at '
        "-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1\n"
    )
    data = read_csv(captured.out, header="Time (s),Voltage (mV)")
    # As exact as the 6 significant figures of the CSV file.
    np.testing.assert_allclose(data[:, 1], ringing(data[:, 0]), atol=1e-5)
    image = cv2.imread(str(preview))
    assert image is not None
    assert image.shape[0] == 2 * 288  # the page, 2 pixels to the point
    assert np.any(np.all(image == (255, 0, 0), axis=-1))  # the ticks, in blue


def test_traces_the_curves_of_pdf_files_by_colour(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([*SERIES_PDF, "-n", "4"]) == 0

    captured = capsys.readouterr()
    assert (
        captured.err == "plottracer: colours: -c 2ca02c -c ff7f0e -c 1f77b4 -c 000000\n"
    )
    data = read_csv(captured.out, header="series,x,y")
    for series, curve in enumerate([wave, growth, decay, trend], start=1):
        x, y = data[data[:, 0] == series, 1:].T
        np.testing.assert_allclose(y, curve(x), atol=1e-5)


def test_traces_the_given_colours_in_a_box_of_a_page_of_a_pdf_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    box = ["--page", "1", "--box", "0,0,460.8,288"]

    assert main([*SERIES_PDF, *box, "-c", "1f77b4"]) == 0

    data = read_csv(capsys.readouterr().out)
    np.testing.assert_allclose(data[:, 1], decay(data[:, 0]), atol=1e-5)


def test_asks_for_missing_locations_in_pdf_files_and_prints_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shown: list[Image] = []

    def pick_points(image: Image, _labels: Sequence[str]) -> list[Point]:
        shown.append(image)
        # The page is shown 2 pixels to the point.
        return [(115.2, 63.36), (829.44, 63.36), (115.2, 211.2)]

    monkeypatch.setattr(interactive, "pick_points", pick_points)

    assert main([str(EXAMPLES / "series.pdf"), *POINTS, "-c", "1f77b4"]) == 0
    assert shown[0].shape == (576, 922, 3)
    captured = capsys.readouterr()
    assert captured.err == f"plottracer: locations: {' '.join(PDF_LOCATIONS)}\n"
    data = read_csv(captured.out)
    np.testing.assert_allclose(data[:, 1], decay(data[:, 0]), atol=1e-5)


def test_traces_curves_drawn_as_images_in_pdf_files(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rasterised = str(EXAMPLES / "rasterised.pdf")

    assert main([rasterised, "-n", "2", "--remove-grid"]) == 0

    captured = capsys.readouterr()
    assert captured.err.endswith("plottracer: colours: -c ff7f0e -c 1f77b4\n")
    data = read_csv(captured.out, header="series,Time (s),Voltage (mV)")
    for series, curve in enumerate([growth, decay], start=1):
        assert_follows(data[data[:, 0] == series, 1:], curve)


def test_finds_series_by_their_markers_in_pdf_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preview = tmp_path / "preview.png"

    assert main([MARKERS_PDF, *MARKER_PDF_KEYS, "--preview", str(preview)]) == 0

    captured = capsys.readouterr()
    assert "plottracer: markers found in each series: 19, 19, 19, 19\n" in captured.err
    data = marker_csv(captured.out, ["Decay", "Growth", "Wave", "Trend"])
    for series, curve in enumerate([decay, growth, wave, trend], start=1):
        x, y = data[data[:, 0] == series, 1:].T
        # Every marker, every half unit from 0.5 to 9.5, even where the
        # series cross.
        np.testing.assert_allclose(x, np.arange(0.5, 10, 0.5), atol=1e-5)
        np.testing.assert_allclose(y, curve(x), atol=1e-5)
    image = cv2.imread(str(preview))
    assert image is not None
    for red, green, blue in cli.SERIES_COLOURS[:4]:  # each series' colour
        assert np.any(np.all(image == (blue, green, red), axis=-1))


def test_traces_series_of_markers_in_pdf_files_by_colour(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([str(EXAMPLES / "scatter.pdf"), "-n", "2"]) == 0

    captured = capsys.readouterr()
    assert "plottracer: colours: -c " in captured.err
    data = marker_csv(
        captured.out, ["Growth", "Decay"], header="series,Time (s),Voltage (mV)"
    )
    for series, curve in enumerate([growth, decay], start=1):
        x, y = data[data[:, 0] == series, 1:].T
        np.testing.assert_allclose(x, np.arange(0.5, 10, 0.5), atol=1e-5)
        np.testing.assert_allclose(y, curve(x), atol=1e-5)


def test_tells_curves_of_pdf_files_apart_by_style(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([STYLES_PDF, "-n", "3"]) == 0

    captured = capsys.readouterr()
    options = "-c 000000:dotted -c 000000:dashed -c 000000:solid"  # longest first
    assert captured.err.endswith(f"plottracer: colours: {options}\n")
    data = read_csv(captured.out, header="series,x,y")
    for series, curve in enumerate([wave, growth, decay], start=1):
        x, y = data[data[:, 0] == series, 1:].T
        np.testing.assert_allclose(y, curve(x), atol=1e-5)


def test_picks_curves_of_pdf_files_by_style(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([STYLES_PDF, "-c", "000000:Solid", "-c", "#000000"]) == 0

    data = read_csv(capsys.readouterr().out, header="series,x,y")
    x, y = data[data[:, 0] == 1, 1:].T
    np.testing.assert_allclose(y, decay(x), atol=1e-5)
    # Without a style, every curve of the colour, as one.
    x, y = data[data[:, 0] == 2, 1:].T
    near = [np.isclose(y, curve(x), atol=1e-5) for curve in (decay, growth, wave)]
    assert np.all(np.any(near, axis=0))
    assert np.all(np.any(near, axis=1))


def test_writes_the_options_that_pick_each_series() -> None:
    def series(colour: tuple[int, int, int], style: str) -> Series:
        return Series(colour, style, 1, np.zeros((1, 2)))  # type: ignore[arg-type]

    every = [
        series((0, 0, 0), "solid"),
        series((255, 0, 0), "solid"),
        series((0, 0, 0), "dashed"),
        series((0, 0, 0), "solid"),
    ]

    assert _options(every, every) == [
        "000000:solid",
        "ff0000",
        "000000:dashed",
        "000000:solid2",
    ]


def test_reads_error_bars_with_their_markers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preview = tmp_path / "preview.png"

    arguments = [*ERRORS, *POINTS, *ERROR_LOCATIONS, "--preview", str(preview)]
    assert main(arguments) == 0

    data = read_bounds(capsys.readouterr().out)
    # A unit of x is 49.6 pixels, and of y 77, so 2 pixels are 0.04 and 0.026.
    for series in range(1, 5):
        rows = data[data[:, 0] == series, 1:]
        marked = rows[~np.isnan(rows[:, 2])]
        assert len(marked) == 10  # a row for each marker, with its bounds
        assert len(np.unique(rows[:, 0])) == len(rows)  # and no other there
        x, *bounds = error_bounds(series)
        np.testing.assert_allclose(marked[:, 0], x, atol=0.04)
        # The triangles' middles lie up to 2.4 pixels below their points.
        steps = [0.033, 0.026, 0.026, 0.04, 0.04]
        for column, (truth, step) in enumerate(zip(bounds, steps, strict=True)):
            np.testing.assert_allclose(marked[:, column + 1], truth, atol=step)
        assert np.isnan(rows[np.isnan(rows[:, 2]), 2:]).all()  # the line's own
    image = cv2.imread(str(preview))
    assert image is not None
    # The cap of the first blue marker's bar, 330.5 pixels up, 104.8 across.
    assert np.any(np.all(image[68:72, 101:109] == (180, 119, 31), axis=-1))


def test_reads_error_bars_in_pdf_files_exactly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preview = tmp_path / "preview.png"

    assert main([*ERRORS_PDF, "--preview", str(preview)]) == 0

    captured = capsys.readouterr()
    header = "series,Time (s),Voltage (mV),y_low,y_high,x_low,x_high"
    data = read_bounds(captured.out, header)
    for series in range(1, 5):
        rows = data[data[:, 0] == series, 1:]
        np.testing.assert_allclose(
            rows, np.column_stack(error_bounds(series)), atol=1e-5
        )
    image = cv2.imread(str(preview))
    assert image is not None
    assert np.any(np.all(image == (40, 39, 214), axis=-1))  # the red bars


def test_reads_error_bars_in_order_on_reversed_axes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Both axes reversed: x from 10 to 0, and y from 4 down to 3 a unit up.
    points = ["-p", "10,4", "-p", "0,4", "-p", "10,3"]
    image = str(EXAMPLES / "errorbars.png")
    assert main([image, "-c", "2ca02c", *points, *ERROR_LOCATIONS, "--error-bars"]) == 0

    # The green markers, with bars across and up and down, from the right.
    data = read_bounds(capsys.readouterr().out, "x,y,y_low,y_high,x_low,x_high")
    marked = data[~np.isnan(data[:, 2])][::-1]
    x, _, below, above, left, right = error_bounds(3)
    np.testing.assert_allclose(marked[:, 0], 10 - x, atol=0.04)
    for column, truth in enumerate([4 - above, 4 - below, 10 - right, 10 - left]):
        np.testing.assert_allclose(marked[:, column + 2], truth, atol=0.04)


def test_reads_no_error_bars_where_there_are_none(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main([*MARKERS, *MARKER_KEYS, "--error-bars"]) == 0

    # The lines through the markers are not bars, and none run across.
    data = read_bounds(capsys.readouterr().out, header="series,x,y,y_low,y_high")
    assert len(data) >= 4 * 18
    assert np.isnan(data[:, 3:]).all()


@pytest.mark.usefixtures("without_pdf")
def test_reports_a_missing_pdf_extra(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([LABELLED_PDF]) == 1
    assert "needs the pdf extra" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["labelled.svg", "labelled-text.svg"])
def test_reads_svg_files_exactly(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    preview = tmp_path / "preview.png"

    assert main([str(EXAMPLES / name), "--preview", str(preview)]) == 0

    captured = capsys.readouterr()
    assert captured.err == (
        'plottracer: x-axis "Time (s)" with ticks at 0, 2, 4, 6, 8, 10\n'
        'plottracer: y-axis "Voltage (mV)" with ticks at '
        "-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1\n"
    )
    data = read_csv(captured.out, header="Time (s),Voltage (mV)")
    # As exact as the 6 significant figures of the CSV file.
    np.testing.assert_allclose(data[:, 1], ringing(data[:, 0]), atol=1e-5)
    image = cv2.imread(str(preview))
    assert image is not None
    assert image.shape[0] == 2 * 288  # the drawing, 2 pixels to the point
    assert np.any(np.all(image == (255, 0, 0), axis=-1))  # the ticks, in blue


def test_reads_svg_files_by_their_start_and_in_a_box(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    figure = tmp_path / "figure"
    figure.write_bytes((EXAMPLES / "series-text.svg").read_bytes())
    compressed = tmp_path / "figure.svg.gz"
    compressed.write_bytes(gzip.compress(figure.read_bytes()))
    box = ["--box", "0,0,460.8,288"]

    assert main([str(figure), *POINTS, *PDF_LOCATIONS, *box, "-c", "1f77b4"]) == 0
    data = read_csv(capsys.readouterr().out)
    np.testing.assert_allclose(data[:, 1], decay(data[:, 0]), atol=1e-5)
    assert main([str(compressed), "-n", "4"]) == 0
    assert capsys.readouterr().err.endswith(
        "plottracer: colours: -c 2ca02c -c 1f77b4 -c ff7f0e -c 000000\n"
    )


@pytest.mark.usefixtures("without_pdf")
def test_reads_svg_files_without_the_pdf_extra(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([LABELLED_SVG, "--preview", str(tmp_path / "preview.png")]) == 0

    data = read_csv(capsys.readouterr().out, header="Time (s),Voltage (mV)")
    np.testing.assert_allclose(data[:, 1], ringing(data[:, 0]), atol=1e-5)


def test_asks_for_missing_locations_in_svg_files_and_prints_them(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    shown: list[Image] = []

    def pick_points(image: Image, _labels: Sequence[str]) -> list[Point]:
        shown.append(image)
        # The drawing is shown 2 pixels to the point.
        return [(115.2, 63.36), (829.44, 63.36), (115.2, 211.2)]

    monkeypatch.setattr(interactive, "pick_points", pick_points)

    assert main([str(EXAMPLES / "series.svg"), *POINTS, "-c", "1f77b4"]) == 0
    assert shown[0].shape == (576, 922, 3)
    captured = capsys.readouterr()
    assert captured.err == f"plottracer: locations: {' '.join(PDF_LOCATIONS)}\n"
    data = read_csv(captured.out)
    np.testing.assert_allclose(data[:, 1], decay(data[:, 0]), atol=1e-5)


def test_can_be_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    def pick_points(_image: Image, _labels: Sequence[str]) -> list[Point]:
        raise KeyboardInterrupt

    monkeypatch.setattr(interactive, "pick_points", pick_points)

    assert main(SPECTRUM) == 130


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["missing.png", *POINTS, *LOCATIONS], "no such file: 'missing.png'"),
        ([*SPECTRUM, "-l", "80,44"], "got 3 data points but 1 pixel locations"),
        ([*SPECTRUM, *LOCATIONS, "--preview", "no/such/dir.png"], "cannot write"),
        (
            [*SERIES, "-n", "5"],
            "found only 4 of 5 curves, -c 2ca02c -c 1f77b4 -c ff7f0e -c 000000",
        ),
        ([*SERIES, "-c", "00ffff"], "no curve of colour #00ffff found"),
        (
            [*STYLES_AT_POINTS, "-c", "000000", "-c", "0" * 6],
            "-c 000000 is given twice",
        ),
        ([*SERIES, "-c", "000000:dashed"], "no dashed series of colour #000000"),
        (
            [*STYLES_AT_POINTS, "-c", "000000:solid2", "-c", "000000:solid2"],
            "-c 000000:solid2 is given twice",
        ),
        (
            [*STYLES_AT_POINTS, "-n", "4"],
            (
                "found only 3 of 4 curves, -c 000000:dotted -c 000000:dashed "
                "-c 000000:solid"
            ),
        ),
        (
            [*STYLES_AT_POINTS, "-c", "000000:dashed2"],
            "found only 1 dashed series of colour #000000",
        ),
        (
            [*STYLES_AT_POINTS, "-c", "000000:markers"],
            "no markers series of colour #000000 found",
        ),
        (
            [*STYLES_AT_POINTS, "-c", "ff0000:solid"],
            "no curve of colour #ff0000 found",
        ),
        (
            [*SPECTRUM, "-l", "80,44", "-l", "5760,44", "-l", "80,147"],
            "the -l location 5760,44 lies outside the 640x400 image",
        ),
        (
            [*MARKERS, "-m", "148,18", "-m", "148,-1"],
            "the -m position 148,-1 lies outside the 640x400 image",
        ),
        ([*MARKERS, "-m", "148,18", "-m", "600,18"], "found no marker near 600,18"),
        ([LABELLED_PDF, "--page", "2"], "'" + LABELLED_PDF + "' has no page 2"),
        (
            [str(EXAMPLES / "series.pdf"), *POINTS, "-l", "0,0", "-l", "999,0"],
            "the -l location 999,0 lies outside the page read, 0,0,460.8,288",
        ),
        (
            [MARKERS_PDF, "-m", "999,0"],
            "the -m position 999,0 lies outside the page read, 0,0,460.8,288",
        ),
        (
            [MARKERS_PDF, *POINTS, *MARKER_PDF_LOCATIONS, "-m", "5,280"],
            "found no marker near 5,280",
        ),
        (
            [
                *(MARKERS_PDF, *POINTS, *MARKER_PDF_LOCATIONS),
                *("-m", "108.45,12.91", "-m", "110,13"),
            ],
            "the markers near 108.45,12.91 and 110,13 belong to the same series",
        ),
    ],
)
def test_reports_errors(
    arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(arguments) == 1
    assert capsys.readouterr().err.startswith(f"plottracer: error: {message}")


def test_accepts_points_with_spaces_and_exponents(
    capsys: pytest.CaptureFixture[str],
) -> None:
    points = ["-p", " 0 , 0 ", "-p", "1e1,0", "-p", "0,1.0"]

    assert main([str(EXAMPLES / "spectrum.png"), *points, *LOCATIONS]) == 0
    assert_recovers(capsys.readouterr().out, spectrum)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["plot.png", "-p", "0,0", "-p", "1,0"], "at least 3 reference points"),
        (["plot.png", "-p", "0"], "expected a point written as x,y, got '0'"),
        (["plot.png", "-p", "1,2,3"], "expected a point written as x,y"),
        (["plot.png", "-p", "a,b"], "expected a point written as x,y"),
        (["plot.png", "-p", "nan,0"], "expected finite numbers in the point 'nan,0'"),
        (["plot.png", "-p", "0,-inf"], "expected finite numbers in the point"),
        (["plot.png", "-o", "plot.png"], "-o would overwrite the image"),
        (["plot.png", "--preview", "./plot.png"], "--preview would overwrite the"),
        (["plot.png", "-o", "a.png", "--preview", "./a.png"], "name the same file"),
        ([*SERIES, "-n", "0"], "expected a positive whole number, got '0'"),
        ([*SERIES, "-n", "two"], "expected a positive whole number"),
        ([*SERIES, "-c", "red"], "expected a colour written as RRGGBB, got 'red'"),
        ([*SERIES, "-c", "#12345"], "expected a colour written as RRGGBB"),
        ([*SERIES, "-c", "000000:solid0"], "expected a colour written as RRGGBB"),
        (
            [*SERIES, "-c", "000000:wavy"],
            "expected a style of solid, dashed, dotted, dashdot, markers, area, bars,",
        ),
        ([*SERIES, "-n", "2", "-c", "000000"], "not allowed with argument"),
        ([*SERIES, "-c", "000000", "-m", "1,1"], "not allowed with argument"),
        (["plot.png", "-l", "80,44"], "give the reference points of the -l"),
        (["plot.png", "--log", "x"], "--log needs -p"),
        (["plot.png", "-p2", "0,0", "-p2", "1,1"], "the left y-axis with -p, too"),
        ([*SPECTRUM, "-l2", "80,44"], "give the reference points of the -l2"),
        ([*SPECTRUM, "-p2", "0,0"], "give at least 2 reference points with -p2"),
        ([*SPECTRUM, "--log-y2"], "--log-y2 needs -p2"),
        (["plot.png", "--y2", "blue"], "expected a colour written as RRGGBB"),
        (["plot.png", "--y2", "1,b"], "expected a point written as x,y"),
        ([*SPECTRUM, "--log", "z"], "invalid choice: 'z'"),
        (["plot.png", "--page", "2"], "--page and --box choose what to read in a PDF"),
        (["plot.png", "--box", "0,0,1,1"], "--page and --box choose what to read"),
        ([LABELLED_PDF, "--page", "0"], "expected a positive whole number, got '0'"),
        ([LABELLED_SVG, "--page", "1"], "--page chooses a page of a PDF file; an SVG"),
        ([LABELLED_PDF, "--box", "0,0,1"], "expected a box written as x0,y0,x1,y1"),
        ([LABELLED_PDF, "--box", "0,0,inf,1"], "expected finite numbers in the box"),
        ([LABELLED_PDF, "--box", "1,0,0,1"], "whose x1 and y1 exceed its x0 and y0"),
        (["plot.png", "--axes-from", "a.json", *POINTS], "choose --axes-from or -p"),
        (
            ["plot.png", "--axes-from", "a.json", "-o", "a.json"],
            "overwrite the calibration",
        ),
        (["plot.png", "-o", "a.json", "--metadata", "a.json"], "name the same file"),
        ([], "required: image"),
    ],
)
def test_usage_errors_exit_with_status_2(
    arguments: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(arguments)

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"{__version__}\n"


def test_module_runs_the_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["plottracer", "--version"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("plottracer", run_name="__main__")

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"{__version__}\n"


def test_batch_reuses_clicked_points_and_first_colour_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Thicken the orange stroke to make the second image rank orange first.
    second = tmp_path / "series.png"
    bgr = cv2.imread(SERIES[0])
    assert bgr is not None
    orange = (14, 127, 255)
    stroke = np.all(bgr == orange, axis=2).astype(np.uint8)
    bgr[cv2.dilate(stroke, np.ones((3, 3))) > 0] = orange
    cv2.imwrite(str(second), bgr)
    assert main([str(second), *POINTS, *LOCATIONS, "-n", "4"]) == 0
    assert "colours: -c ff7f0e" in capsys.readouterr().err

    clicks = []

    def pick(_image: Image, labels: Sequence[str]) -> list[Point]:
        clicks.append(labels)
        return [(80, 44), (576, 44), (80, 147)]

    monkeypatch.setattr(interactive, "pick_points", pick)
    preview = tmp_path / "previews"
    assert (
        main([SERIES[0], *POINTS, str(second), "-n", "4", "--preview", str(preview)])
        == 0
    )
    captured = capsys.readouterr()
    assert (
        len(clicks)
        == captured.err.count("locations:")
        == captured.err.count("colours:")
        == 1
    )
    rows = list(csv.DictReader(captured.out.splitlines()))
    assert list(rows[0]) == ["source", "series", "x", "y"]
    assert list(dict.fromkeys(row["source"] for row in rows)) == [
        SERIES[0],
        str(second),
    ]
    for source in [SERIES[0], str(second)]:
        for number, function in enumerate([wave, decay, growth, trend], 1):
            values = np.array(
                [
                    (float(row["x"]), float(row["y"]))
                    for row in rows
                    if row["source"] == source and int(row["series"]) == number
                ]
            )
            assert_follows(values, function)
    assert {path.name for path in preview.iterdir()} == {
        "series.preview.png",
        "series.2.preview.png",
    }


def sideways(path: Path, rotate: int) -> Path:
    """Write examples/labelled.pdf drawn turned on its page, as /Rotate shows it.

    Its content is turned back from how viewers turn it, rotate degrees
    clockwise, as a landscape figure on portrait paper is drawn sideways.
    """
    pdfium = pytest.importorskip("pypdfium2")
    raw = pytest.importorskip("pypdfium2.raw")
    document = pdfium.PdfDocument(LABELLED_PDF)
    page = document[0]
    left, bottom, right, top = page.get_bbox()
    width, height = right - left, top - bottom
    a, b, c, d, e, f, size = {
        90: (0, 1, -1, 0, bottom + height, -left, (height, width)),
        180: (-1, 0, 0, -1, left + width, bottom + height, (width, height)),
        270: (0, -1, 1, 0, -bottom, left + width, (height, width)),
    }[rotate]
    turn = raw.FS_MATRIX(a, b, c, d, e, f)
    raw.FPDFPage_TransFormWithClip(page.raw, ctypes.byref(turn), None)
    page.set_mediabox(0, 0, *size)
    page.set_cropbox(0, 0, *size)
    page.set_rotation(rotate)
    document.save(path)
    return path


@pytest.mark.parametrize("rotate", [90, 180, 270])
def test_reads_turned_pages_as_shown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rotate: int
) -> None:
    assert main([LABELLED_PDF]) == 0
    expected = capsys.readouterr()
    path = sideways(tmp_path / "landscape.pdf", rotate)
    preview = tmp_path / "preview.png"

    assert main([str(path), "--preview", str(preview)]) == 0
    assert capsys.readouterr() == expected
    assert main([LABELLED_PDF, "--preview", str(tmp_path / "upright.png")]) == 0
    capsys.readouterr()
    assert preview.read_bytes() == (tmp_path / "upright.png").read_bytes()


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
@pytest.mark.parametrize("layout", ["stacked", "side"])
def test_reads_each_panel_of_a_drawing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str, layout: str
) -> None:
    # Negative tick labels, whose minus signs matplotlib 3.10 draws as shapes
    # in a PDF, not as text (#103).
    x = np.linspace(0, 10, 100)
    first: Curve = np.sin
    second: Curve = (lambda x: 50 * np.cos(x)) if layout == "stacked" else np.square
    if layout == "stacked":
        figure = Figure(figsize=(5, 6))
        upper, lower = figure.subplots(2, 1, sharex=True)
        lower.set_xlabel("Time (s)")
    else:
        figure = Figure(figsize=(8, 3.5), layout="tight")
        upper, lower = figure.subplots(1, 2)
        upper.set_xlabel("Time (s)")
        lower.set_xlabel("Energy (eV)")
    upper.plot(x, first(x))
    lower.plot(x, second(x))
    path = tmp_path / f"{layout}.{suffix}"
    figure.savefig(path)
    output = tmp_path / "out.csv"

    assert main([str(path), "-o", str(output)]) == 0
    assert "wrote" in capsys.readouterr().err
    for name, truth in (("1", first), ("2", second)):
        data = np.loadtxt(tmp_path / f"out_{name}.csv", delimiter=",", skiprows=1)
        span = np.ptp(truth(x))
        np.testing.assert_allclose(data[:, 1], truth(data[:, 0]), atol=1e-5 * span)
        assert np.ptp(data[:, 0]) > 9.9


def test_reads_panels_of_a_drawing_that_share_axes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # As examples/shared.png: the inner plots have no tick labels of their
    # own, and (b) takes its x-axis from (d) and its y-axis from (a).
    x = np.linspace(0, 10, 2000)
    curves: list[Curve] = [
        lambda x: np.sin(x) + 1.5,
        lambda x: np.cos(x) + 1.5,
        lambda x: x / 5,
        lambda x: 3 - x / 5,
    ]
    figure = Figure(figsize=(8, 6), layout="constrained")
    grid = figure.subplots(2, 2, sharex=True, sharey=True)
    for axes, curve, label in zip(grid.flat, curves, "abcd", strict=True):
        axes.plot(x, curve(x), color="black")
        axes.set_title(f"({label})", loc="left")
    grid[0, 0].set(xlim=(0, 10), ylim=(0, 3))
    for axes in grid[1]:
        axes.set(xlabel="Time (s)")
    for axes in grid[:, 0]:
        axes.set(ylabel="Voltage (mV)")
    path = tmp_path / "shared.pdf"
    figure.savefig(path)
    output = tmp_path / "out.csv"

    assert main([str(path), "-o", str(output)]) == 0
    capsys.readouterr()
    for name, truth in zip("abcd", curves, strict=True):
        with (tmp_path / f"out_{name}.csv").open() as file:
            rows = list(csv.reader(file))
        assert rows[0] == ["Time (s)", "Voltage (mV)"]
        data = np.array(rows[1:], dtype=float)
        np.testing.assert_allclose(data[:, 1], truth(data[:, 0]), atol=2e-5)


def left_curve(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the curve that ``twin_plot`` plots against the left y-axis."""
    return np.sin(x) + 1.5


def right_curve(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the curve that ``twin_plot`` plots against the right y-axis."""
    return 100 * np.cos(x) + 200


def twin_plot(
    path: Path,
    *,
    marks: str = "",
    titles: tuple[str, str] | None = None,
    legend: bool = False,
) -> tuple[PlotAxes, PlotAxes]:
    """Save a plot with a second y-axis, on the right, as matplotlib's twinx draws it.

    The blue curve, of ``left_curve``, is plotted against the left y-axis,
    and the orange one, of ``right_curve``, against the right. ``marks``
    names the parts of the right y-axis drawn orange, of its labels, title
    and line, or ``left`` for the left y-axis's labels drawn blue. The tick
    labels stay positive, as matplotlib 3.10 writes minus signs into PDF
    files that PDFium extracts no text for.

    Returns:
        The axes of the left and right y-axes.
    """
    x = np.linspace(0, 10, 200)
    figure = Figure(figsize=(6.4, 4))
    figure.subplots_adjust(right=0.8)
    axes = figure.subplots()
    twin = axes.twinx()
    lines = [
        *axes.plot(x, left_curve(x), "C0", label="Voltage"),
        *twin.plot(x, right_curve(x), "C1", label="Current"),
    ]
    if titles:
        axes.set_ylabel(titles[0])
        twin.set_ylabel(titles[1])
    if "labels" in marks:
        twin.tick_params(axis="y", labelcolor="C1")
    if "title" in marks:
        twin.yaxis.label.set_color("C1")
    if "line" in marks:
        twin.spines["right"].set_color("C1")
    if "left" in marks:
        axes.tick_params(axis="y", labelcolor="C0")
    if legend:
        axes.legend(handles=lines, loc="upper center")
    figure.savefig(path)
    return axes, twin


def sides(output: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Return the header of a CSV of two curves, one per y-axis, and their rows.

    Each curve's rows hold x and its value, from the column of its y-axis,
    and the other column is checked to be empty.
    """
    header, *rows = csv.reader(output.splitlines())
    first = [row for row in rows if row[0] == rows[0][0]]
    second = [row for row in rows if row[0] != rows[0][0]]
    assert all(row[3] == "" for row in first)
    assert all(row[2] == "" for row in second)
    left = np.array([row[1:3] for row in first], dtype=float)
    right = np.array([[row[1], row[3]] for row in second], dtype=float)
    return header, left, right


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_reads_a_second_y_axis_of_a_drawing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    path = tmp_path / f"twinx.{suffix}"
    twin_plot(path)

    assert main([str(path), "-n", "2"]) == 1
    assert (
        "the plot has a second y-axis, on the right, but nothing shows which "
        "curves are plotted against it; give --y2 for each that is, of 1f77b4 "
        "and ff7f0e\n"
    ) in capsys.readouterr().err
    assert main([str(path), "-n", "2", "--y2", "FF7F0E"]) == 0

    output = capsys.readouterr()
    assert "right y-axis with ticks at 100, 125, 150, " in output.err
    header, left, right = sides(output.out)
    assert header == ["series", "x", "y", "y2"]
    np.testing.assert_allclose(left[:, 1], left_curve(left[:, 0]), atol=2e-5)
    # Written to 6 significant figures, x to within 5e-6, which the slope of
    # up to 100 makes 5e-4.
    np.testing.assert_allclose(right[:, 1], right_curve(right[:, 0]), atol=1e-3)
    assert left[:, 0].min() == right[:, 0].min() == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
@pytest.mark.parametrize("marks", ["labels", "title", "line", "left"])
def test_places_curves_by_the_colours_of_the_axes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str, marks: str
) -> None:
    path = tmp_path / f"twinx.{suffix}"
    twin_plot(path, marks=marks, titles=("Voltage (V)", "Current (mA)"))

    assert main([str(path), "-n", "2"]) == 0

    header, _, right = sides(capsys.readouterr().out)
    assert header == ["series", "x", "Voltage (V)", "Current (mA)"]
    np.testing.assert_allclose(right[:, 1], right_curve(right[:, 0]), atol=1e-3)


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_places_curves_by_their_names_in_the_legend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    path = tmp_path / f"twinx.{suffix}"
    twin_plot(path, titles=("Voltage (V)", "Current (mA)"), legend=True)

    assert main([str(path), "-n", "2"]) == 0

    output = capsys.readouterr().out
    header, _, right = sides(output)
    assert header == ["series", "x", "Voltage (V)", "Current (mA)"]
    assert {row.split(",")[0] for row in output.splitlines()[1:]} == {
        "Voltage",
        "Current",
    }
    np.testing.assert_allclose(right[:, 1], right_curve(right[:, 0]), atol=1e-3)


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_reads_the_title_and_scale_of_a_second_y_axis(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    x = np.linspace(0, 10, 200)
    figure = Figure(figsize=(6.4, 4))
    figure.subplots_adjust(right=0.8)
    axes = figure.subplots()
    axes.plot(x, left_curve(x), "C0")
    twin = axes.twinx()
    twin.plot(x, 1e5 * right_curve(x), "C1")
    # A positive exponent, as matplotlib 3.10 writes minus signs into PDF
    # files that PDFium extracts no text for.
    twin.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    # Written downwards, as spreadsheets write the title of a second y-axis.
    twin.set_ylabel("Current (A)", rotation=270, labelpad=12)
    for drawn in (axes, twin):  # no right-hand axis line, but tick marks
        drawn.spines["right"].set_visible(False)
    path = tmp_path / f"scaled.{suffix}"
    figure.savefig(path)

    assert main([str(path), "-n", "2", "--y2", "ff7f0e"]) == 0

    output = capsys.readouterr()
    assert 'right y-axis "Current (A)" with ticks at 1e+07, 1.25e+07, ' in output.err
    header, _, right = sides(output.out)
    assert header == ["series", "x", "y", "Current (A)"]
    np.testing.assert_allclose(right[:, 1], 1e5 * right_curve(right[:, 0]), rtol=1e-5)


def test_names_a_second_y_axis_with_the_title_of_the_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "twinx.svg"
    twin_plot(path, titles=("Signal", "Signal"))

    assert main([str(path), "-n", "2", "--y2", "ff7f0e"]) == 0

    header, _, _ = sides(capsys.readouterr().out)
    assert header == ["series", "x", "Signal", "Signal (right)"]


def test_writes_curves_of_plots_without_a_second_y_axis_against_the_left(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    twin = tmp_path / "twinx.svg"
    twin_plot(twin)
    x = np.linspace(0, 10, 100)
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    axes.plot(x, left_curve(x), "C0")
    axes.plot(x, left_curve(x) / 2, "C1")
    plain = tmp_path / "plain.svg"
    figure.savefig(plain)

    assert main([str(twin), str(plain), "-n", "2", "--y2", "ff7f0e"]) == 0

    output = capsys.readouterr()
    assert (
        "plottracer: --y2 ff7f0e picks a curve of a plot without a second y-axis, "
        "so it is read against the y-axis it has\n"
    ) in output.err
    header, *rows = csv.reader(output.out.splitlines())
    assert header == ["source", "series", "x", "y", "y2"]
    plotted = [row for row in rows if row[0] == str(plain)]
    assert plotted
    assert {row[4] for row in plotted} == {""}


def test_reads_a_second_y_axis_of_an_image(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def cosine(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return 100 * np.cos(x)

    # The plot of the issue that asked for second y-axes, with minus signs.
    x = np.linspace(0, 10, 200)
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    axes.plot(x, left_curve(x), "C0")
    axes.twinx().plot(x, cosine(x), "C1")
    path = tmp_path / "twinx.png"
    figure.savefig(path, dpi=100)

    assert main([str(path), "-n", "2", "--y2", "ff7f0e", "--trace-range"]) == 0

    output = capsys.readouterr()
    assert "right y-axis with ticks at -100, -75, -50, -25, 0, 25, 50, 75, 100\n" in (
        output.err
    )
    header, *rows = csv.reader(output.out.splitlines())
    assert header == ["series", "x", "y", "y2", "trace_low", "trace_high"]
    for column, curve, span in ((2, left_curve, 2), (3, cosine, 200)):
        data = np.array(
            [(row[1], row[column], row[4]) for row in rows if row[column]], dtype=float
        )
        # Within the curve's x range, as the line's round ends reach beyond.
        inside = data[(data[:, 0] >= 0) & (data[:, 0] <= 10)]
        assert np.abs(inside[:, 1] - curve(inside[:, 0])).max() < 0.01 * span
        # The stroke's edges lie in the units of the curve's own axis.
        assert np.abs(inside[:, 2] - inside[:, 1]).max() < 0.02 * span


def twin_points(axes: PlotAxes, twin: PlotAxes, points: Sequence[Point]) -> list[str]:
    """Return -p, -l, -p2 and -l2 options for points on each y-axis of a drawing.

    The first three points are on the left y-axis's scale, the rest on the
    right's, and their positions are in points on the page.
    """
    options = []
    for number, (x, y) in enumerate(points):
        drawn, suffix = (axes, "") if number < 3 else (twin, "2")
        place = drawn.transData.transform((x, y)) * 72 / 100  # 100 dots per inch
        options += [f"-p{suffix}", f"{x:g},{y:g}", f"-l{suffix}"]
        options.append("{:.6f},{:.6f}".format(*place))
    return options


def test_calibrates_a_second_y_axis_from_reference_points(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "twinx.pdf"
    axes, twin = twin_plot(path)
    points = [(0, 1), (10, 1), (0, 2), (10, 150), (10, 250)]
    options = [*twin_points(axes, twin, points), "-n", "2", "--y2", "ff7f0e"]
    sidecar = tmp_path / "twinx.json"

    assert main([str(path), *options, "--metadata", str(sidecar)]) == 0

    first = capsys.readouterr().out
    _, left, right = sides(first)
    np.testing.assert_allclose(left[:, 1], left_curve(left[:, 0]), atol=1e-4)
    np.testing.assert_allclose(right[:, 1], right_curve(right[:, 0]), atol=1e-2)
    record = json.loads(sidecar.read_text())
    plot = record["inputs"][0]["plots"][0]
    assert [value for value, _ in plot["calibration"]["y2"]["ticks"]] == [150, 250]
    assert [series["right"] for series in plot["series"]] == [False, True]
    command = shlex.split(record["reproduce"])
    assert command.count("-p2") == command.count("-l2") == 2
    # Each curve of a drawing is picked by its style too.
    assert command[-2:] == ["--y2", "ff7f0e:solid"]

    # Clicked on, in the page drawn 2 pixels to the point, the -l2 positions
    # are printed to reuse.
    clicks = [
        (float(x) * 2, float(y) * 2)
        for x, y in (options[index].split(",") for index in (15, 19))
    ]
    monkeypatch.setattr(interactive, "pick_points", lambda _image, _labels: clicks)
    unclicked = [*options[:14], *options[16:18], *options[20:]]
    assert main([str(path), *unclicked]) == 0
    output = capsys.readouterr()
    assert "plottracer: locations: -l2 " in output.err
    assert output.out == first


@pytest.mark.parametrize(
    ("points", "extra", "message"),
    [
        ([(10, 150)], ["-p2", "10,250"], "got 2 -p2 points but 1 -l2 locations"),
        ([(10, 150), (0, 150)], [], "the -p2 points must span the right y-axis"),
    ],
)
def test_refuses_reference_points_that_do_not_fit_a_second_y_axis(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    points: list[Point],
    extra: list[str],
    message: str,
) -> None:
    path = tmp_path / "twinx.pdf"
    axes, twin = twin_plot(path)
    options = twin_points(axes, twin, [(0, 1), (10, 1), (0, 2), *points])

    assert main([str(path), *options, *extra, "-n", "2"]) == 1
    assert message in capsys.readouterr().err


def test_calibrates_a_logarithmic_second_y_axis_of_an_image(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = np.linspace(1, 10, 100)
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    axes.plot(x, left_curve(x), "C0")
    twin = axes.twinx()
    twin.semilogy(x, 10 ** (x / 2) * (2 + np.sin(x)), "C1")
    path = tmp_path / "twinx.png"
    figure.savefig(path, dpi=100)
    options = []
    for drawn, (px, py), suffix in (
        (axes, (2, 1), ""),
        (axes, (8, 1), ""),
        (axes, (2, 2), ""),
        (twin, (5, 10), "2"),
        (twin, (5, 1e4), "2"),
    ):
        place = drawn.transData.transform((px, py))  # in pixels from the bottom left
        options += [f"-p{suffix}", f"{px:g},{py:g}", f"-l{suffix}"]
        options.append("{:.3f},{:.3f}".format(*place))
    options += ["--log-y2", "-n", "2", "--y2", "ff7f0e"]
    sidecar = tmp_path / "twinx.json"

    assert main([str(path), *options, "--metadata", str(sidecar)]) == 0

    first = capsys.readouterr().out
    _, _, right = sides(first)
    inside = right[(right[:, 0] >= 1) & (right[:, 0] <= 10)]
    expected = inside[:, 0] / 2 + np.log10(2 + np.sin(inside[:, 0]))
    np.testing.assert_allclose(np.log10(inside[:, 1]), expected, atol=0.02)
    assert "--log-y2" in shlex.split(json.loads(sidecar.read_text())["reproduce"])

    # Clicked on, the -l2 positions are printed to reuse.
    clicks = [
        (float(x), float(y))
        for x, y in (options[index].split(",") for index in (15, 19))
    ]
    monkeypatch.setattr(interactive, "pick_points", lambda _image, _labels: clicks)
    assert main([str(path), *options[:14], *options[16:18], *options[20:]]) == 0
    output = capsys.readouterr()
    printed = " ".join(f"-l2 {x:g},{y:g}" for x, y in clicks)
    assert f"plottracer: locations: {printed}\n" in output.err
    assert output.out == first


@pytest.mark.parametrize(
    ("ink", "colours", "right"),
    [
        ((255, 127, 14), ((31, 119, 180), (255, 127, 14)), True),
        ((31, 119, 180), ((31, 119, 180), (255, 127, 14)), False),
        ((31, 119, 180), ((31, 119, 180), (31, 119, 180)), None),  # alike
        ((44, 160, 44), ((31, 119, 180), (255, 127, 14)), None),  # near neither
        ((44, 160, 44), (None, (255, 127, 14)), False),  # not the right's
        ((44, 160, 44), (None, None), None),
    ],
)
def test_places_a_curve_by_the_colours_of_the_axes(
    ink: tuple[int, int, int],
    colours: tuple[tuple[int, int, int] | None, tuple[int, int, int] | None],
    right: bool | None,
) -> None:
    assert _by_colour(ink, colours) is right


@pytest.mark.parametrize(
    ("name", "titles", "right"),
    [
        ("Current", ("Voltage (V)", "Current (mA)"), True),
        ("Voltage of cell A", ("Voltage / V", "Current (mA)"), False),
        ("T", ("Temperature (K)", "T (K)"), True),
        ("Signal", ("Signal", "Signal"), None),  # both
        ("Fit", ("Voltage (V)", None), None),  # neither
        (None, ("Voltage (V)", "Current (mA)"), None),
    ],
)
def test_places_a_curve_by_its_name_in_the_legend(
    name: str | None, titles: tuple[str | None, str | None], right: bool | None
) -> None:
    assert _by_name(name, titles) is right


def test_places_series_of_markers_by_their_keys(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    x = np.arange(1.0, 10.0)
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    axes.plot(x, x / 4 + 1, "o", color="C0")
    twin = axes.twinx()
    twin.plot(x, x**2 + 100, "s", color="C1")
    path = tmp_path / "markers.pdf"
    figure.savefig(path)
    keys = [
        "{:g},{:g}".format(*np.round(drawn.transData.transform(point) * 0.72, 2))
        for drawn, point in ((axes, (1, 1.25)), (twin, (5, 125)))
    ]
    options = [str(path), "-m", keys[0], "-m", keys[1]]

    assert main(options) == 1
    assert f"of {keys[0]} and {keys[1]}\n" in capsys.readouterr().err
    assert main([*options, "--y2", keys[1]]) == 0

    _, left, right = sides(capsys.readouterr().out)
    np.testing.assert_allclose(left[:, 1], left[:, 0] / 4 + 1, atol=1e-4)
    np.testing.assert_allclose(right[:, 1], right[:, 0] ** 2 + 100, atol=1e-3)


def test_metadata_reapplies_the_second_y_axis_and_its_colour(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "twinx.svg"
    twin_plot(path, marks="labels")
    sidecar = tmp_path / "twinx.json"

    assert main([str(path), "-n", "2", "--metadata", str(sidecar)]) == 0

    first = capsys.readouterr().out
    plot = json.loads(sidecar.read_text())["inputs"][0]["plots"][0]
    y2 = plot["calibration"]["y2"]
    assert y2["colour"] == [255, 127, 14]
    assert y2["line"] == pytest.approx(0.8 * 460.8)
    assert "colour" not in plot["calibration"]["y"]
    assert main([str(path), "--axes-from", str(sidecar), "-n", "2"]) == 0
    assert capsys.readouterr().out == first


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_reads_axis_offsets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    def offset(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return 1000 + 1e-3 * (np.sin(x) + 1.5)

    x = np.linspace(0, 10, 200)
    figure = Figure(figsize=(6.4, 4))
    figure.subplots().plot(x, offset(x))
    path = tmp_path / f"offset.{suffix}"
    figure.savefig(path)
    sidecar = tmp_path / "offset.json"

    assert main([str(path), "--metadata", str(sidecar)]) == 0
    first = capsys.readouterr()
    assert "y-axis with ticks at 0.0005, 0.00075, " in first.err
    assert "0.0025, offset +1000\n" in first.err
    rows = list(csv.reader(first.out.splitlines()))[1:]
    data = np.array(rows, dtype=float)
    np.testing.assert_allclose(data[:, 1], offset(data[:, 0]), rtol=0, atol=1e-7)
    assert len({y for _, y in rows}) > 100  # six figures would give 1000 for all
    assert all(len(x) <= 12 for x, _ in rows)  # x has no offset, so no more
    (entry,) = json.loads(sidecar.read_text())["inputs"]
    fit = entry["plots"][0]["calibration"]
    assert (fit["x"]["offset"], fit["y"]["offset"]) == (0, 1000)

    monkeypatch.setattr(cli, "read_pdf_axes", lambda *_args: pytest.fail("read"))
    assert main([str(path), "--axes-from", str(sidecar)]) == 0
    assert capsys.readouterr().out == first.out


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_refuses_tick_labels_on_top(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    x = np.linspace(0, 10, 200)
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    axes.plot(x, np.sin(x) + 1.5)
    axes.xaxis.tick_top()
    path = tmp_path / f"top.{suffix}"
    figure.savefig(path)

    assert main([str(path)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "the x-axis tick labels lie above the plot" in captured.err


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
@pytest.mark.parametrize("framed", [True, False])
def test_reads_tick_labels_only_on_the_right_of_a_drawing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str, framed: bool
) -> None:
    x = np.linspace(0, 10, 200)
    figure = Figure(figsize=(6.4, 4))
    figure.subplots_adjust(right=0.85)
    axes = figure.subplots()
    axes.plot(x, 1e5 * left_curve(x))
    axes.yaxis.tick_right()
    axes.yaxis.set_label_position("right")
    axes.set_ylabel("Signal (V)")
    # A positive exponent, as matplotlib 3.10 writes minus signs into PDF
    # files that PDFium extracts no text for.
    axes.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    if not framed:  # no axis lines, but tick marks
        for spine in axes.spines.values():
            spine.set_visible(False)
    path = tmp_path / f"yright.{suffix}"
    figure.savefig(path)

    assert main([str(path)]) == 0

    output = capsys.readouterr()
    assert 'y-axis "Signal (V)" with ticks at 50000, 75000, ' in output.err
    header, *rows = csv.reader(output.out.splitlines())
    assert header == ["x", "Signal (V)"]
    data = np.array(rows, dtype=float)
    # All of the curve, not just the part right of the labels' column.
    assert data[:, 0].min() == pytest.approx(0, abs=1e-6)
    assert data[:, 0].max() == pytest.approx(10)
    np.testing.assert_allclose(data[:, 1], 1e5 * left_curve(data[:, 0]), rtol=2e-5)


def test_reads_tick_labels_only_on_the_right_of_an_image(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    x = np.linspace(0, 10, 200)
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    axes.plot(x, left_curve(x))
    axes.yaxis.tick_right()
    path = tmp_path / "yright.png"
    figure.savefig(path, dpi=100)

    assert main([str(path)]) == 0

    output = capsys.readouterr()
    assert "y-axis with ticks at 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5" in (
        output.err
    )
    data = np.array(list(csv.reader(output.out.splitlines()))[1:], dtype=float)
    assert data[:, 0].min() < 0.05
    assert data[:, 0].max() > 9.95
    # Within the curve's x range, as the line's round ends reach beyond.
    inside = data[(data[:, 0] >= 0) & (data[:, 0] <= 10)]
    assert np.abs(inside[:, 1] - left_curve(inside[:, 0])).max() < 0.01 * 2


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_does_not_read_a_colour_bar_as_a_y_axis(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    shown = axes.imshow(np.arange(25.0).reshape(5, 5), extent=(0, 10, 0, 10))
    figure.colorbar(shown)
    axes.tick_params(axis="y", labelleft=False)
    path = tmp_path / f"bar.{suffix}"
    figure.savefig(path)

    assert main([str(path)]) == 1
    assert "found no column of 3 or more numbers to read as y-axis ticks" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    "name", ["missing.png", "missing.svg", "missing.pdf", "missing.eps"]
)
def test_reports_missing_inputs_alike(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    path = str(tmp_path / name)
    assert main([path, "--metadata", str(tmp_path / "run.json")]) == 1
    assert capsys.readouterr().err == f"plottracer: error: no such file: {path!r}\n"
    (record,) = json.loads((tmp_path / "run.json").read_text())["inputs"]
    assert record["error"] == f"no such file: {path!r}"


def test_batch_continues_after_failed_inputs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["missing.png", *SERIES, LABELLED_PDF, "--no-level", "-n", "1"]) == 1
    captured = capsys.readouterr()
    assert "missing.png: error: no such file: 'missing.png'" in captured.err
    assert f"{LABELLED_PDF}: error: --level" in captured.err
    rows = list(csv.DictReader(captured.out.splitlines()))
    assert {row["source"] for row in rows} == {SERIES[0]}
    assert_follows(np.array([(float(row["x"]), float(row["y"])) for row in rows]), wave)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (OverflowError("math range error"), "cannot compute: math range error"),
        (ZeroDivisionError("division by zero"), "cannot compute: division by zero"),
        (MemoryError(), "out of memory"),
        (MemoryError("Unable to allocate 453. TiB"), "out of memory: Unable to"),
    ],
)
def test_batch_continues_after_arithmetic_and_memory_errors(
    error: Exception,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One such input lost the CSV of every other in a batch (#90)."""

    def failing(arguments: argparse.Namespace) -> Sequence[object]:
        if arguments.image.name == "labelled.png":
            raise error
        return _digitize(arguments)

    monkeypatch.setattr(cli, "_digitize", failing)
    assert main([LABELLED, *SERIES, "-n", "1"]) == 1
    captured = capsys.readouterr()
    assert f"{LABELLED}: error: {message}" in captured.err
    rows = list(csv.DictReader(captured.out.splitlines()))
    assert {row["source"] for row in rows} == {SERIES[0]}
    monkeypatch.setattr(
        cli, "_digitize", lambda _arguments: (_ for _ in ()).throw(error)
    )
    assert main(SERIES) == 1
    assert f"plottracer: error: {message}" in capsys.readouterr().err


def test_batch_keeps_sources_in_panel_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    panels = [spectrum_panel("a"), spectrum_panel("b")]
    monkeypatch.setattr(cli, "read_panels", lambda _image: panels)
    inputs = [SPECTRUM[0], LABELLED]
    output = tmp_path / "out.csv"
    assert main([*inputs, "-n", "1", "-o", str(output)]) == 0
    assert capsys.readouterr().err.count("colours:") == 2
    for name in "ab":
        rows = list(
            csv.DictReader(output.with_stem(f"out_{name}").read_text().splitlines())
        )
        assert list(dict.fromkeys(row["source"] for row in rows)) == inputs


def test_batch_protects_inputs_from_generated_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    protected = tmp_path / "spectrum.preview.png"
    protected.write_bytes(Path(SPECTRUM[0]).read_bytes())
    before = protected.read_bytes()
    assert (
        main([*SPECTRUM, str(protected), *LOCATIONS, "--preview", str(tmp_path)]) == 1
    )
    assert "conflicting preview path" in capsys.readouterr().err
    assert protected.read_bytes() == before

    monkeypatch.setattr(
        cli, "read_panels", lambda _image: [spectrum_panel("a"), spectrum_panel("b")]
    )
    protected = tmp_path / "out_a.png"
    protected.write_bytes(before)
    assert main([SPECTRUM[0], str(protected), "-o", str(tmp_path / "out.png")]) == 1
    assert "panel output would overwrite" in capsys.readouterr().err
    assert protected.read_bytes() == before


def test_batch_with_no_readable_inputs_leaves_output_alone(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    output = tmp_path / "existing.csv"
    output.write_text("previous result\n")
    assert main(["missing1.png", "missing2.png", "-o", str(output)]) == 1
    captured = capsys.readouterr()
    assert "missing1.png: error:" in captured.err
    assert "missing2.png: error:" in captured.err
    assert output.read_text() == "previous result\n"


@pytest.mark.parametrize(
    ("arguments", "kind"),
    [
        ([LABELLED, "-n", "1"], "image"),
        ([LABELLED_PDF], "pdf"),
        ([str(EXAMPLES / "labelled-text.svg")], "svg"),
        ([str(EXAMPLES / "skewed.png")], "image"),
        ([*MARKERS, *MARKER_KEYS], "image"),
        ([*ERRORS, *POINTS, *ERROR_LOCATIONS], "image"),
        ([*GRID, *GRID_LOCATIONS, "--remove-grid"], "image"),
        (
            [
                LOGARITHMIC,
                "-p",
                "1,1",
                "-p",
                "10,1",
                "-p",
                "1,10",
                *LOCATIONS,
                "--log",
                "xy",
            ],
            "image",
        ),
    ],
)
def test_metadata_reproduces_single_plot(
    arguments: list[str],
    kind: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "points" if "-p" in arguments else "ticks"
    sidecar = tmp_path / "run with spaces.json"
    argv = [*arguments, "--metadata", str(sidecar)]
    assert main(argv) == 0
    first = capsys.readouterr()
    document = json.loads(sidecar.read_text())
    (entry,) = document["inputs"]
    assert document["plottracer"] == __version__
    assert document["argv"] == argv
    assert "+00:00" in document["created_utc"]
    assert all(document["versions"].values())
    assert entry["kind"] == kind
    assert (
        entry["sha256"] == hashlib.sha256(Path(arguments[0]).read_bytes()).hexdigest()
    )
    assert entry["error"] is None
    assert entry["page"] == (1 if kind == "pdf" else None)
    assert (entry["box"] is None) == (kind == "image")
    (plot,) = entry["plots"]
    fit = plot["calibration"]
    assert fit["source"] == source
    for axis in ("x", "y"):
        assert len(fit[axis]["ticks"]) >= 2
        assert fit[axis]["residual_px"] >= 0
    assert sum(s["points"] for s in plot["series"]) == len(first.out.splitlines()) - 1
    if arguments[0] == LABELLED:
        (series,) = plot["series"]
        assert fit["x"]["title"] == "Time (s)"
        assert series["style"] == "solid"
        assert series["width"] > 0
        assert f"colours: -c {series['selector']}" in first.err
    if source == "points":
        assert entry["points"]
        assert entry["locations"]
    if "-m" in arguments:
        assert len(entry["markers"]) == len(plot["series"]) == 4
    if arguments[0].endswith("skewed.png"):
        assert abs(entry["level_degrees"]) > 0.1

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("replay attempted to discover axes, click points or rank colours")

    for name in (
        "read_panels",
        "read_pdf_axes",
        "series_and_markers",
        "find_pdf_series",
    ):
        monkeypatch.setattr(cli, name, unexpected)
    monkeypatch.setattr(interactive, "pick_points", unexpected)
    # Recording a replay must also retain the calibration for a later replay.
    command = shlex.split(document["reproduce"])
    assert command[0] == "plottracer"
    assert main(command[1:]) == 0
    assert capsys.readouterr().out == first.out
    assert main([*command[1:], "--metadata", str(tmp_path / "replayed.json")]) == 0
    assert capsys.readouterr().out == first.out


def test_metadata_replays_logarithmic_points_with_legend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A legend makes the command use --axes-from, which records the scale (#92)."""
    figure = Figure(figsize=(6.4, 4.8), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    axes.semilogy(x, 10 ** (x / 3), label="growth")
    axes.semilogy(x, 10 ** (3 - x / 4), label="decay")
    axes.legend()
    image = tmp_path / "logy.png"
    figure.savefig(image)
    options = []
    for point in ((0, 1), (10, 1), (0, 1000)):
        x_pixel, y_pixel = axes.transData.transform(point)
        options += ["-p", "{:g},{:g}".format(*point), "-l"]
        options.append(f"{x_pixel:.2f},{480 - y_pixel:.2f}")
    sidecar = tmp_path / "logy.json"
    argv = [str(image), *options, "--log", "y", "-n", "2", "--metadata", str(sidecar)]
    assert main(argv) == 0
    first = capsys.readouterr()
    assert "legend (in this plot): growth" in first.err
    command = shlex.split(json.loads(sidecar.read_text())["reproduce"])
    assert "--axes-from" in command
    assert "--log" not in command
    assert main(command[1:]) == 0
    assert capsys.readouterr().out == first.out


@pytest.mark.parametrize("image", [PANELS, INSET])
def test_metadata_records_each_panel(image: str, tmp_path: Path) -> None:
    sidecar = tmp_path / "panels.json"
    assert main([image, "--metadata", str(sidecar)]) == 0
    document = json.loads(sidecar.read_text())
    (entry,) = document["inputs"]
    assert len(entry["plots"]) >= 2
    assert len({p["panel"] for p in entry["plots"]}) == len(entry["plots"])
    assert "reproduce" not in entry
    assert "reproduce" not in document


def test_metadata_records_clicks_warnings_and_failed_inputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sidecar = tmp_path / "batch.json"
    picks = [(80, 44), (576, 44), (80, 147)]
    monkeypatch.setattr(interactive, "pick_points", lambda *_args: picks)
    argv = [SERIES[0], str(tmp_path / "missing.png"), LABELLED, *POINTS, "-n", "2"]
    assert main([*argv, "--metadata", str(sidecar)]) == 1
    captured = capsys.readouterr()
    good, missing, grey = json.loads(sidecar.read_text())["inputs"]
    assert good["plots"][0]["calibration"]["source"] == "clicked"
    assert good["locations"] == list(map(list, picks))
    assert f"locations: {' '.join(LOCATIONS)}" in captured.err
    assert missing["sha256"] is None
    assert missing["error"]
    assert grey["sha256"]
    assert grey["error"]
    assert grey["warnings"]
    assert grey["warnings"][0] in captured.err
    assert main(argv) == 1
    assert capsys.readouterr().out == captured.out


def test_metadata_rejects_missing_calibration_and_records_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sidecar = tmp_path / "record.json"
    assert main([LABELLED, "-n", "9", "--metadata", str(sidecar)]) == 1
    document = json.loads(sidecar.read_text())
    assert "found only" in document["inputs"][0]["error"]
    assert main([SERIES[0], "--axes-from", str(sidecar)]) == 1
    assert "no valid single-plot calibration" in capsys.readouterr().err


def test_axes_from_refuses_another_page_or_box(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Recorded axes are reused only for the page and box they came from (#85)."""
    x = np.linspace(0, 10, 200)
    document = tmp_path / "twopage.pdf"
    with PdfPages(document) as pages:
        for scale, title in ((1, "Signal (V)"), (10, "Current (A)")):
            figure = Figure(figsize=(6.4, 4.8))
            axes = figure.subplots()
            axes.plot(x, scale * np.sin(x) + 2 * scale)
            axes.set_xlabel("Time (s)")
            axes.set_ylabel(title)
            pages.savefig(figure)
    sidecar = tmp_path / "page2.json"
    page2 = [str(document), "--page", "2"]
    assert main([*page2, "--metadata", str(sidecar)]) == 0
    first = capsys.readouterr().out
    assert first.startswith("Time (s),Current (A)")

    assert main([str(document), "--axes-from", str(sidecar)]) == 1
    assert f"{sidecar} records page 2, not page 1" in capsys.readouterr().err
    assert main([*page2, "--box", "0,0,230,345", "--axes-from", str(sidecar)]) == 1
    assert "records the box 0,0,460.8,345.6, not 0,0,230,345" in (
        capsys.readouterr().err
    )
    assert main([*page2, "--axes-from", str(sidecar)]) == 0
    assert capsys.readouterr().out == first


def test_metadata_reapplies_crop_and_painted_label() -> None:
    image = np.ones((12, 10, 3), dtype=np.uint8)
    part = image[3:10, 1:8].copy()
    part[1:3, 2:6] = [254, 255, 253]
    region = metadata.Region.from_image(image, part, (1, 2))
    assert region.crop == (1, 3, 8, 10)
    assert region.label == (2, 1, 6, 3)
    np.testing.assert_array_equal(region.apply(image), part)
    assert np.all(image == 1)


def test_metadata_records_missing_optional_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def version(name: str) -> str:
        if name == "rapidocr":
            raise packages.PackageNotFoundError(name)
        return "1"

    monkeypatch.setattr(packages, "version", version)
    sidecar = tmp_path / "manual.json"
    assert main([*SERIES, "--metadata", str(sidecar)]) == 0
    assert json.loads(sidecar.read_text())["versions"]["rapidocr"] is None


@pytest.mark.parametrize(
    "image", [PANELS, INSET, LOGARITHMIC, str(EXAMPLES / "skewed.png")]
)
def test_trace_ranges_use_each_plots_calibration(
    image: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([image, "--trace-range"]) == 0
    rows = list(csv.reader(capsys.readouterr().out.splitlines()))
    assert rows[0][-2:] == ["trace_low", "trace_high"]
    for row in rows[1:]:
        y, lo, hi = map(float, row[-3:])
        assert lo <= y <= hi


@pytest.mark.parametrize(
    "args", [[LABELLED_PDF], [LABELLED_SVG], [*MARKERS, *MARKER_KEYS]]
)
def test_trace_ranges_leave_vector_and_marker_rows_empty(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*args, "--trace-range"]) == 0
    output = capsys.readouterr().out.splitlines()
    assert output[0].endswith("trace_low,trace_high")
    assert len(output) > 1
    assert all(row.endswith(",,") for row in output[1:])


def test_trace_ranges_and_error_bars_reverse_both_bounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        *ERRORS,
        "-p",
        "0,0",
        "-p",
        "10,0",
        "-p",
        "0,-1",
        *ERROR_LOCATIONS,
        "--trace-range",
    ]
    sidecar = tmp_path / "err.json"
    assert main([*args, "--metadata", str(sidecar)]) == 0
    first = capsys.readouterr().out
    rows = list(csv.DictReader(first.splitlines()))
    assert list(rows[0])[-6:] == [
        "y_low",
        "y_high",
        "x_low",
        "x_high",
        "trace_low",
        "trace_high",
    ]
    marked = [r for r in rows if r["y_low"]]
    assert marked
    assert any(r["trace_low"] == "" for r in marked)
    traced = [r for r in rows if r["trace_low"]]
    assert traced
    assert all(
        float(r["trace_low"]) <= float(r["y"]) <= float(r["trace_high"]) for r in traced
    )
    assert main(shlex.split(json.loads(sidecar.read_text())["reproduce"])[1:]) == 0
    assert capsys.readouterr().out == first


@pytest.mark.parametrize(
    ("titles", "labels", "expected"),
    [
        (("Value", "Value"), (None,), "Value (x),Value (y)"),
        (("series", "Signal (V)"), (None, None), "series,series (x),Signal (V)"),
        (("Time (s)", "Signal (V)"), ("data", "data"), ["data 1", "data 2"]),
    ],
)
def test_names_in_the_csv_are_distinct(
    titles: tuple[str, str],
    labels: tuple[str | None, ...],
    expected: str | list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Titles and legend labels that clash are told apart (#86).

    ``expected`` is the header, or the names of the series.
    """
    figure = Figure(figsize=(6.4, 4.8))
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    for label, function in zip(labels, (np.sin, np.cos), strict=False):
        axes.plot(x, function(x), label=label)
    if labels[0]:
        axes.legend()
    axes.set_xlabel(titles[0])
    axes.set_ylabel(titles[1])
    path = tmp_path / "clash.pdf"
    figure.savefig(path)

    assert main([str(path), "-n", str(len(labels))]) == 0
    captured = capsys.readouterr()
    rows = list(csv.reader(io.StringIO(captured.out)))
    assert len(set(rows[0])) == len(rows[0])
    if isinstance(expected, str):
        assert ",".join(rows[0]) == expected
    else:
        assert sorted({row[0] for row in rows[1:]}) == expected
        assert "2 series are named data, so they are written as data 1, data 2" in (
            captured.err
        )


def test_axis_titles_never_take_the_name_of_another_column() -> None:
    assert _distinct_columns(("Time (s)", "y_low"), {"series", "y_low", "y_high"}) == [
        "Time (s)",
        "y_low (y)",
    ]
    assert _distinct_columns(("Phase", "Amp", "Phase"), set()) == [
        "Phase (x)",
        "Amp",
        "Phase (right)",
    ]
    assert _distinct_columns(("a (y)", "a", "a"), set()) == [
        "a (y) 1",
        "a (y) 2",
        "a (right)",
    ]


@pytest.mark.parametrize(
    ("suffix", "threshold"),
    [("png", 1), ("pdf", 1), ("svg", 1), ("png", 2), ("png", 0.1)],
)
def test_reads_a_symlog_axis(
    suffix: str, threshold: float, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Powers of ten around 0 are a symmetric logarithmic axis's labels (#104).

    Its linear threshold is the one, 1, 2 or 5 times a power of ten, that
    puts the most of them in line.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 400)
    axes.plot(x, 50 * np.sin(x) * np.exp(-x / 4))
    axes.set_yscale("symlog", linthresh=threshold)
    axes.set_xlim(0, 10)
    path = tmp_path / f"symlog.{suffix}"
    figure.savefig(path)
    sidecar = tmp_path / "symlog.json"

    assert main([str(path), "--metadata", str(sidecar)]) == 0
    captured = capsys.readouterr()
    assert f"symlog y-axis, linear within {threshold:g} of 0," in captured.err
    rows = np.array(list(csv.reader(captured.out.splitlines()))[1:], dtype=float)
    # Within 1% of the plotted range of the curve, as the axis scales it, as
    # for -p points.
    dense = np.linspace(0, 10, 20000)
    scaled = to_symlog(50 * np.sin(dense) * np.exp(-dense / 4), threshold)
    span = np.ptp(scaled)
    curve = np.column_stack([dense / 10, scaled / span])
    found = np.column_stack([rows[:, 0] / 10, to_symlog(rows[:, 1], threshold) / span])
    distances = np.linalg.norm(found[:, None] - curve[None], axis=2).min(axis=1)
    assert np.percentile(distances, 99) < 0.01
    record = json.loads(sidecar.read_text())
    (entry,) = record["inputs"]
    assert entry["plots"][0]["calibration"]["y"]["symlog"] == pytest.approx(threshold)
    replay = shlex.split(record["reproduce"])
    assert main(replay[1:]) == 0
    assert capsys.readouterr().out == captured.out


@pytest.mark.parametrize("suffix", ["pdf", "svg", "png"])
def test_refuses_a_symlog_axis_out_of_line(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Read as logarithmic, every value below 1 came out small and positive (#83).

    With a linscale other than 1, the labels are in line on no symlog scale
    that plottracer reads.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    axes.plot(x, 100 * np.sin(x))
    axes.set_yscale("symlog", linthresh=1, linscale=3)
    path = tmp_path / f"symlog.{suffix}"
    figure.savefig(path)

    assert main([str(path)]) == 1
    assert "as on a symmetric logarithmic (symlog) axis, but are not in line " in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ("curve", "scale", "bounds"),
    [
        ("100 * np.cos(x) + 200", "linear", (100, 300)),
        ("100 * np.cos(x)", "linear", (-100, 100)),
        ("10 ** (x / 4)", "log", (1, 10**2.5)),
    ],
)
def test_right_axes_with_coloured_tick_marks_are_read(
    curve: str,
    scale: str,
    bounds: tuple[float, float],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """OCR read their tick marks as minus signs, or missed the axis (#82).

    Negative labels keep their minus signs, which stand apart from the marks.
    """
    log = scale == "log"
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    axes.plot(x, np.sin(x) + 1.5, color="C0")
    right = axes.twinx()
    right.plot(x, eval(curve), color="C1")  # noqa: S307
    right.set_yscale(scale)
    right.tick_params(axis="y", colors="C1")
    path = tmp_path / "twin.png"
    figure.savefig(path)

    assert main([str(path), "-n", "2", "--y2", "ff7f0e"]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    values = np.array([float(row["y2"]) for row in rows if row["y2"]])
    low, high = bounds
    if log:
        assert abs(np.log10(values.min() / low)) < 0.02
        assert abs(np.log10(values.max() / high)) < 0.02
    else:
        assert values.min() == pytest.approx(low, abs=0.01 * (high - low))
        assert values.max() == pytest.approx(high, abs=0.01 * (high - low))


@pytest.mark.parametrize("suffix", ["pdf", "png"])
def test_tick_labels_that_lost_their_minus_signs_are_refused(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """As matplotlib 3.10's PDFs lose them, reversing the axis (#78)."""
    figure = Figure(figsize=(4, 3), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 2 * np.pi, 200)
    axes.plot(x, np.sin(x))
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):.1f}"))
    path = tmp_path / f"sine.{suffix}"
    figure.savefig(path)

    assert main([str(path)]) == 1
    assert "y-axis tick labels 0.5, 1 would be in line with the others if their " in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_reads_y_titles_of_two_lines_from_drawings(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Their glyph boxes, tighter than OCR's, set the lines too far apart (#94)."""
    figure = Figure(figsize=(6.4, 4.8), layout="constrained")
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    axes.plot(x, np.sin(x) + 2)
    axes.set_xlabel("Photon energy\n(eV)")
    axes.set_ylabel("Absorbance\n(arb. units)")
    path = tmp_path / f"titled.{suffix}"
    figure.savefig(path)

    assert main([str(path)]) == 0
    header = capsys.readouterr().out.splitlines()[0]
    assert header == "Photon energy (eV),Absorbance (arb. units)"


@pytest.mark.parametrize("suffix", ["png", "pdf", "svg"])
@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (["0.5", "0.1", "1.0"], ["0.5", "0.1", "1.0"]),
        # A label without letters among others, which kept the next one too.
        (["alpha", "beta", "=1+2", "delta"], ["alpha", "beta", "=1+2", "delta"]),
    ],
)
def test_legend_labels_without_letters_are_read(
    suffix: str,
    names: list[str],
    expected: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Such as numbers, which were skipped as tick labels are (#87).

    The curve labelled with the i-th name peaks at i + 2.
    """
    figure = Figure(figsize=(6.4, 4.8), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    for i, name in enumerate(names):
        axes.plot(x, np.sin(x) + i + 1, label=name)
    axes.legend(title="c (mM)" if names[0] == "0.5" else None, loc="upper right")
    axes.set_ylim(-0.5, len(names) + 4)
    path = tmp_path / f"legend.{suffix}"
    figure.savefig(path)

    assert main([str(path), "-n", str(len(names))]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    peaks = {
        name: max(float(row["y"]) for row in rows if row["series"] == name)
        for name in {row["series"] for row in rows}
    }
    assert sorted(peaks) == sorted(expected)
    for i, name in enumerate(expected):
        assert peaks[name] == pytest.approx(i + 2, abs=0.05)


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("options", [["--bars", "-n", "1"], ["-c", "1f77b4:bars"]])
def test_reads_bars_hanging_from_the_top(
    inverted: bool,
    options: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Covering most of the plot's top, they were taken for its background (#84).

    Bars of negative values hang from the top, as do those on an inverted axis.
    """
    heights = np.array([3, 5, 2, 6, 4, 1])
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    axes.bar(np.arange(1, 7), heights if inverted else -heights)
    if inverted:
        axes.invert_yaxis()
    path = tmp_path / "bars.png"
    figure.savefig(path)

    assert main([str(path), *options]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    values = np.array([float(row["y"]) for row in rows])
    expected = heights if inverted else -heights
    np.testing.assert_allclose(values, expected, atol=0.01 * 6)


@pytest.mark.parametrize("suffix", ["png", "pdf", "svg"])
@pytest.mark.parametrize(
    ("scale", "ticks"),
    [
        ((1000, 9000, None), "2000, 3000, 4000, 5000, 6000, 7000, 8000"),  # 2 kHz …
        ((0, 2000, 500), "0, 500, 1000, 1500, 2000"),  # 0 Hz, 500 Hz, 1 kHz …
    ],
)
def test_reads_tick_labels_with_si_prefixes_and_units(
    suffix: str,
    scale: tuple[float, float, float | None],
    ticks: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """As matplotlib's EngFormatter writes them, which were no numbers (#97)."""
    low, high, step = scale  # the curve's span, and the step of the ticks, if set
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    axes.plot(x, low + (high - low) * (0.5 + 0.45 * np.sin(x)))
    axes.yaxis.set_major_formatter(ticker.EngFormatter(unit="Hz"))
    if step:
        axes.set_ylim(low, high)
        axes.yaxis.set_major_locator(ticker.MultipleLocator(step))
    path = tmp_path / f"eng.{suffix}"
    figure.savefig(path)

    assert main([str(path)]) == 0
    captured = capsys.readouterr()
    assert f'y-axis "y (Hz)" with ticks at {ticks}\n' in captured.err
    # The axis has no title, so its column is named with its labels' unit.
    assert captured.out.startswith("x,y (Hz)\n")
    rows = np.array(
        [
            (float(row["x"]), float(row["y (Hz)"]))
            for row in csv.DictReader(captured.out.splitlines())
        ]
    )
    expected = low + (high - low) * (0.5 + 0.45 * np.sin(rows[:, 0]))
    # Nearly every point, as a traced image can stray at a point or two.
    close = np.abs(rows[:, 1] - expected) <= 0.01 * (high - low)
    assert np.mean(close) > 0.99


@pytest.mark.parametrize("suffix", ["png", "pdf"])
@pytest.mark.parametrize(
    "spans",
    [
        # (left axis, right axis) of each panel
        [((0.5, 2.5), (10, 30)), ((0.5, 2.5), (10, 30))],
        [((0.5, 2.5), (10, 30)), ((100, 300), (0.2, 0.4))],
    ],
)
def test_reads_side_by_side_panels_with_second_y_axes(
    suffix: str,
    spans: list[tuple[tuple[float, float], tuple[float, float]]],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The labels between them were all given to the panel on the right (#81)."""
    figure = Figure(figsize=(9, 3.5), dpi=100)
    x = np.linspace(0, 10, 200)
    for axes, (left, right) in zip(figure.subplots(1, 2), spans, strict=True):
        axes.plot(x, np.mean(left) + np.ptp(left) / 2 * np.sin(x), color="C0")
        twin = axes.twinx()
        twin.plot(x, np.mean(right) + np.ptp(right) / 2 * np.cos(x), color="C1")
    figure.tight_layout()
    path = tmp_path / f"twins.{suffix}"
    figure.savefig(path)
    output = tmp_path / "twins.csv"

    assert main([str(path), "-n", "2", "--y2", "ff7f0e", "-o", str(output)]) == 0
    capsys.readouterr()
    for number, (left, right) in enumerate(spans, 1):
        text = output.with_stem(f"twins_{number}").read_text()
        rows = list(csv.DictReader(text.splitlines()))
        for column, (low, high) in (("y", left), ("y2", right)):
            values = [float(row[column]) for row in rows if row[column]]
            assert min(values) == pytest.approx(low, abs=0.01 * (high - low))
            assert max(values) == pytest.approx(high, abs=0.01 * (high - low))


@pytest.mark.parametrize("suffix", ["png", "pdf", "svg"])
def test_reads_side_by_side_panels_labelled_on_the_right(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The left panel's labels were read as the right one's y-axis (#81)."""
    figure = Figure(figsize=(8, 3.5), dpi=100)
    first, second = figure.subplots(1, 2)
    x = np.linspace(0, 10, 200)
    first.plot(x, np.sin(x) + 1.5)
    second.plot(x, 10 * np.cos(x) + 20)
    first.yaxis.tick_right()
    second.yaxis.tick_right()
    figure.tight_layout()
    path = tmp_path / f"right.{suffix}"
    figure.savefig(path)

    assert main([str(path), "-o", str(tmp_path / "right.csv")]) == 0
    err = capsys.readouterr().err
    assert "panel 1: y-axis with ticks at 0.5, 0.75, 1," in err
    assert "panel 2: y-axis with ticks at 10, 12.5, 15," in err
    assert "right y-axis" not in err


@pytest.mark.parametrize(
    ("meminfo", "refused"),
    [
        ("MemTotal: 8000000 kB\nMemAvailable: 1000 kB\n", True),
        ("MemTotal: 8000000 kB\nMemAvailable: 8000000 kB\n", False),
        ("MemTotal: 8000000 kB\n", False),  # not said, so not checked
        (None, False),  # no such file, as on other systems than Linux
    ],
)
def test_refuses_images_too_large_for_the_memory_available(
    meminfo: str | None,
    refused: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rather than being killed when memory runs out (#65)."""
    path = tmp_path / "meminfo"
    if meminfo is not None:
        path.write_text(meminfo)
    monkeypatch.setattr(cli, "_MEMINFO", path)

    status = main([*SERIES, "-o", str(tmp_path / "out.csv")])

    err = capsys.readouterr().err
    assert status == int(refused)
    assert ("out of memory: the image is 640 by 400 pixels" in err) == refused


@pytest.mark.parametrize("suffix", ["png", "pdf"])
def test_reads_years_at_uneven_steps_as_a_linear_axis(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """They were read as logarithmic, as in line too over so narrow a range (#99)."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    years = [2001, 2004, 2008, 2015]
    axes.plot(years, [3, 5, 2, 6])
    axes.set_xticks(years)
    path = tmp_path / f"years.{suffix}"
    figure.savefig(path)

    assert main([str(path)]) == 0
    captured = capsys.readouterr()
    assert "plottracer: x-axis with ticks at 2001, 2004, 2008, 2015\n" in captured.err
    rows = list(csv.DictReader(captured.out.splitlines()))
    x = np.array([float(row["x"]) for row in rows])
    y = np.array([float(row["y"]) for row in rows])
    np.testing.assert_allclose(np.interp(years, x, y), [3, 5, 2, 6], atol=0.04)


@pytest.mark.parametrize("suffix", ["png", "pdf"])
@pytest.mark.parametrize("labels", [["100 K", "200 K", "300 K"], ["1a", "2a", "3a"]])
def test_legend_labels_with_units_below_the_plot_are_not_read_as_ticks(
    labels: list[str], suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A legend's row of labels such as 100 K reads as numbers with units (#97).

    The x-axis is the row of plain numbers, though the legend's row is lower.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100, layout="constrained")
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    for offset, label in enumerate(labels, start=1):
        axes.plot(x, np.sin(x) + offset, label=label)
    axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    path = tmp_path / f"legend.{suffix}"
    figure.savefig(path)

    assert main([str(path), "-n", "3", "-o", str(tmp_path / "out.csv")]) == 0
    assert "with ticks at 0, 2, 4, 6, 8, 10\n" in capsys.readouterr().err


@pytest.mark.parametrize("suffix", ["png", "pdf", "svg"])
def test_a_right_axis_tick_label_is_not_read_as_a_legend_entry(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A tick label beside its short tick mark, near a legend, is not an entry (#87).

    90, at the top of the right y-axis, was read as an entry in black, being
    aligned with the legend's entries.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    axes.plot(x, np.sin(x) + 1.5, color="C0", label="speed")
    right = axes.twinx()
    right.plot(x, 50 + 40 * np.cos(x), color="C1", label="load")
    figure.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88))
    path = tmp_path / f"twin.{suffix}"
    figure.savefig(path)

    out = str(tmp_path / "out.csv")
    assert main([str(path), "-n", "2", "--y2", "ff7f0e", "-o", out]) == 0
    assert (
        "legend (in this plot): speed = -c 1f77b4, load = -c ff7f0e\n"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("layout", ["tight", "constrained"])
@pytest.mark.parametrize("suffix", ["png", "pdf", "svg"])
def test_side_by_side_panels_keep_their_second_y_axes_titles(
    suffix: str,
    layout: Literal["tight", "constrained"],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The left panel's right-axis title was given to the panel on its right (#81).

    In an SVG, the titles upwards were also read as legend labels, with the
    right axis's tick marks as their keys.
    """
    figure = Figure(figsize=(12, 4), dpi=100, layout=layout)
    x = np.linspace(0, 10, 200)
    for number, axes in enumerate(figure.subplots(1, 2), 1):
        axes.plot(x, np.sin(x) + 1.5, color="C0")
        axes.set_ylabel(f"left {number}")
        twin = axes.twinx()
        twin.plot(x, 50 + 40 * np.cos(x), color="C1")
        twin.set_ylabel(f"right {number}")
    path = tmp_path / f"titled.{suffix}"
    figure.savefig(path)
    output = tmp_path / "titled.csv"

    assert main([str(path), "-n", "2", "--y2", "ff7f0e", "-o", str(output)]) == 0
    capsys.readouterr()
    for number in (1, 2):
        header = output.with_stem(f"titled_{number}").read_text().splitlines()[0]
        assert header.endswith(f",left {number},right {number}")


@pytest.mark.parametrize("suffix", ["png", "pdf", "svg"])
@pytest.mark.parametrize("second", [True, False])
def test_names_an_untitled_right_axis_by_its_labels_unit(
    second: bool, suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second y-axis in Hz was named y2, and one labelled only on the right y."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    if second:
        axes.plot(x, np.sin(x) + 1.5, color="C0")
        axes = axes.twinx()
    axes.plot(x, 5000 + 4000 * np.cos(x), color="C1")
    axes.yaxis.tick_right()
    axes.yaxis.set_major_formatter(ticker.EngFormatter(unit="Hz"))
    path = tmp_path / f"hz.{suffix}"
    figure.savefig(path)

    arguments = ["-n", "2", "--y2", "ff7f0e"] if second else []
    assert main([str(path), *arguments]) == 0
    header = capsys.readouterr().out.splitlines()[0]
    assert header == ("series,x,y,y2 (Hz)" if second else "x,y (Hz)")


@pytest.mark.parametrize("suffix", ["png", "pdf"])
def test_reads_a_y_axis_with_units_beside_a_plain_second_y_axis(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plain right axis is not taken for the y-axis over the one in Hz (#97)."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    axes.plot(x, 5000 + 4000 * np.sin(x), color="C0")
    axes.yaxis.set_major_formatter(ticker.EngFormatter(unit="Hz"))
    axes.twinx().plot(x, 50 + 40 * np.cos(x), color="C1")
    path = tmp_path / f"hz.{suffix}"
    figure.savefig(path)

    out = str(tmp_path / "out.csv")
    assert main([str(path), "-n", "2", "--y2", "ff7f0e", "-o", out]) == 0
    err = capsys.readouterr().err
    assert 'y-axis "y (Hz)" with ticks at 1000, 2000, 3000' in err
    assert "right y-axis with ticks at 10, 20, 30" in err


@pytest.mark.parametrize("suffix", ["png", "pdf", "svg"])
def test_reads_numbered_legend_entries_with_marker_keys(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A year beside a marker, short as tick marks are, is a legend's entry (#87)."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 12)
    axes.plot(x, np.sin(x) + 2, color="C0", label="model")
    axes.plot(x, np.cos(x) + 2, "o", color="C1", label="2019")
    # Too far below the entry with a letter to be aligned with it (#107)
    axes.plot(x, np.sin(x / 2) + 2, "s", color="C2", label="2020")
    axes.legend(loc="upper right")
    path = tmp_path / f"markers.{suffix}"
    figure.savefig(path)

    assert main([str(path), "-n", "3", "-o", str(tmp_path / "out.csv")]) == 0
    assert (
        "legend (in this plot): model = -c 1f77b4, 2019 = -c ff7f0e, "
        "2020 = -c 2ca02c\n" in capsys.readouterr().err
    )


@pytest.mark.parametrize("suffix", ["png", "pdf", "svg"])
@pytest.mark.parametrize("title", [None, "time (s)"])
def test_a_legend_below_the_plot_does_not_title_the_x_axis(
    title: str | None,
    suffix: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Its first label named the x column of an untitled x-axis (#106)."""
    figure = Figure(figsize=(6.4, 4), dpi=100, layout="constrained")
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    for offset, label in enumerate(["alpha", "beta", "gamma"], start=1):
        axes.plot(x, np.sin(x) + offset, label=label)
    if title:
        axes.set_xlabel(title)
    anchor = (0.5, -0.2 if title else -0.15)
    axes.legend(loc="upper center", bbox_to_anchor=anchor, ncol=3)
    path = tmp_path / f"below.{suffix}"
    figure.savefig(path)

    assert main([str(path), "-n", "3"]) == 0
    header = capsys.readouterr().out.splitlines()[0]
    assert header == f"series,{title or 'x'},y"


@pytest.mark.parametrize("suffix", ["png", "pdf"])
@pytest.mark.parametrize("above", ["legend", "top axis"])
def test_reads_an_x_axis_with_units_below_a_row_of_plain_numbers(
    above: str, suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A legend of years in the plot, or a plain top axis, is not the x-axis (#97).

    Unlike the plain x-axis above a legend below the plot, they have y-axis
    tick labels below them.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100, layout="constrained")
    axes = figure.subplots()
    x = np.linspace(1000, 9000, 200)
    if above == "legend":
        for offset, label in enumerate(["2019", "2020", "2021"]):
            axes.plot(x, np.sin(x / 1000) + offset, label=label)
        axes.legend(ncol=3, loc="upper center")
        axes.set_ylim(-1.5, 5)
    else:

        def kilo(values: npt.ArrayLike) -> npt.ArrayLike:
            return np.divide(values, 1000)

        def units(values: npt.ArrayLike) -> npt.ArrayLike:
            return np.multiply(values, 1000)

        axes.plot(x, np.sin(x / 1000))
        axes.secondary_xaxis("top", functions=(kilo, units))
    axes.xaxis.set_major_formatter(ticker.EngFormatter(unit="Hz"))
    path = tmp_path / f"hz.{suffix}"
    figure.savefig(path)

    count = "3" if above == "legend" else "1"
    assert main([str(path), "-n", count, "-o", str(tmp_path / "out.csv")]) == 0
    assert 'x-axis "x (Hz)" with ticks at 1000, 2000' in capsys.readouterr().err


def test_scatter_series_of_one_shape_keep_their_own_markers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each colour's markers alone took in the other's too, as on PlotQA's dots."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    years = np.arange(1993, 1998)
    high, low = np.array([2.9, 2.9, 3.4, 4.3, 3.9]), np.array([0.9, 1.0, 0.8, 1.0, 0.8])
    axes.plot(years, high, "o", color="#40e0d0", label="high")
    axes.plot(years, low, "o", color="#00ff7f", label="low")
    axes.set_xticks(years)
    axes.set_ylim(0, 5)
    axes.legend(loc="center right")
    path = tmp_path / "dots.png"
    figure.savefig(path)

    assert main([str(path), "-n", "2"]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    for name, values in (("high", high), ("low", low)):
        own = [row for row in rows if row["series"] == name]
        np.testing.assert_allclose([float(r["x"]) for r in own], years, atol=0.05)
        np.testing.assert_allclose([float(r["y"]) for r in own], values, atol=0.05)


def test_reads_markers_centred_on_the_axes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Those at the first category or at 0 lie half outside the plot area (#108)."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x, y = np.arange(5), np.array([2.0, 3.0, 0.0, 4.0, 1.0])
    axes.plot(x, y, "o", color="C2", markersize=8, clip_on=False)
    axes.set(xlim=(0, 4.5), ylim=(0, 4.5))
    path = tmp_path / "edges.png"
    figure.savefig(path)

    assert main([str(path), "-n", "1"]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    found = np.array([(float(row["x"]), float(row["y"])) for row in rows])
    np.testing.assert_allclose(found, np.column_stack([x, y]), atol=0.03)


def test_reads_few_markers_beside_a_legend_outside_the_plot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Four dots a colour, too few to span the plot once its keys were painted out."""
    figure = Figure(figsize=(12.2, 6.5), dpi=100)
    axes = figure.subplots()
    x = np.arange(4)
    exports, imports = np.array([2.4, 3.5, 4.6, 7.7]), np.array([0.7, 0.8, 1.1, 2.0])
    axes.plot(x, exports, "o", color="#00fa9a", markersize=8, label="exports")
    axes.plot(x, imports, "o", color="#bdb76b", markersize=8, label="imports")
    axes.set_xticks(x, [str(year) for year in range(1970, 1974)])
    axes.set_ylim(0, 8)
    for spine in axes.spines.values():
        spine.set_color("#ebebeb")  # too pale to close the plot, as PlotQA's
    axes.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    figure.subplots_adjust(right=0.8)
    path = tmp_path / "few.png"
    figure.savefig(path)
    hints = []  # as PlotQA's are given, the tick labels being read elsewhere
    (left, right), top = axes.get_xlim(), 8
    for point in ((left, 0), (right, 0), (left, top)):
        place = axes.transData.transform(point)  # in pixels from the bottom left
        hints += ["-p", "{:g},{:g}".format(*point), "-l", "{:g},{:g}".format(*place)]

    assert main([str(path), "-n", "2", *hints]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    for name, values in (("exports", exports), ("imports", imports)):
        own = [row for row in rows if row["series"] == name]
        np.testing.assert_allclose([float(r["y"]) for r in own], values, atol=0.05)


def _dated_plot(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Draw a curve against dates, and return -p and -l options for three of them."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    days = np.arange(18262, 18445.0)  # 2020-01-01 to 07-01, in days from 1970
    values = 2 + np.sin(np.arange(len(days)) / 30)
    axes.plot(days, values, color="C0")
    axes.set_ylim(0, 4)
    figure.savefig(path)
    hints = []
    for date, y in (("2020-01-01", 1.0), ("2020-07-01", 1.0), ("2020-01-01", 3.0)):
        x = float(np.datetime64(date, "D").astype(np.int64))  # days from 1970
        place = axes.transData.transform((x, y))  # in pixels from the bottom left
        hints += ["-p", f"{date},{y}", "-l", "{:g},{:g}".format(*place)]
    return hints, days, values


def test_writes_x_as_dates_given_dated_reference_points(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """-p takes an ISO date as x, and the CSV gives x as dates then (#69)."""
    path = tmp_path / "dated.png"
    hints, days, values = _dated_plot(path)
    sidecar = tmp_path / "dated.json"

    assert main([str(path), *hints, "--metadata", str(sidecar)]) == 0
    out = capsys.readouterr().out
    rows = list(csv.DictReader(out.splitlines()))
    assert rows[0]["x"].startswith("2020-01-0")
    found = np.array([dates.parse(row["x"]) for row in rows])
    assert days[0] - 1 < found.min() < days[0] + 2
    assert days[-1] - 2 < found.max() < days[-1] + 1
    np.testing.assert_allclose(
        [float(row["y"]) for row in rows], np.interp(found, days, values), atol=0.03
    )
    replay = shlex.split(json.loads(sidecar.read_text())["reproduce"])
    assert "2020-07-01,1.0" in replay
    assert main(replay[1:]) == 0
    assert capsys.readouterr().out == out


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["-p", "18300,2"], "as a date, or of none"),
        (["--log", "x"], "--log x cannot be used with dates"),
        (["-p", "2020-13-01,2"], "x a number or an ISO date"),
    ],
)
def test_refuses_dates_given_so_they_cannot_be_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    path = tmp_path / "dated.png"
    hints, _, _ = _dated_plot(path)
    with pytest.raises(SystemExit):
        main([str(path), *hints, *extra])
    assert message in capsys.readouterr().err


def test_traces_a_line_drawn_many_pixels_thick(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A line 25 pixels wide, as at 1200 dpi, was taken for a filled area (#111)."""
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    axes.plot(x, np.sin(x) + 1.5, linewidth=9)  # 25 pixels at 200 dpi
    path = tmp_path / "thick.png"
    figure.savefig(path, dpi=200)

    assert main([str(path)]) == 0
    rows = np.array(list(csv.reader(capsys.readouterr().out.splitlines()))[1:], float)
    inside = rows[(rows[:, 0] >= 0.2) & (rows[:, 0] <= 9.8)]  # beyond, the caps
    assert len(inside) > 750
    errors = np.abs(inside[:, 1] - np.sin(inside[:, 0]) - 1.5)
    assert np.percentile(errors, 99) < 0.02  # 1% of the range


def test_keeps_the_hours_of_dates_a_few_days_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Dates were rounded to tenths of a day, and replayed as numbers (#69)."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    hours = 18262 + np.arange(169) / 24  # 2020-01-01 to -08, in days from 1970
    axes.plot(hours, 2 + np.sin(np.arange(len(hours)) / 20), label="prices")
    axes.set_ylim(0, 4)
    axes.legend()
    # Text in the plot, so --metadata replays the axes with --axes-from.
    axes.text(18263, 3.5, "Weekly prices", fontsize=14)
    path = tmp_path / "week.png"
    figure.savefig(path)
    hints = []
    for date, y in (("2020-01-01", 1.0), ("2020-01-08", 1.0), ("2020-01-01", 3.0)):
        x = float(np.datetime64(date, "D").astype(np.int64))  # days from 1970
        place = axes.transData.transform((x, y))  # in pixels from the bottom left
        hints += ["-p", f"{date},{y}", "-l", "{:g},{:g}".format(*place)]
    sidecar = tmp_path / "week.json"

    assert main([str(path), *hints, "--metadata", str(sidecar)]) == 0
    out = capsys.readouterr().out
    xs = [row["x"] for row in csv.DictReader(out.splitlines())]
    assert len(set(xs)) == len(xs) > 400
    replay = shlex.split(json.loads(sidecar.read_text())["reproduce"])
    assert "--axes-from" in replay
    assert main(replay[1:]) == 0
    assert capsys.readouterr().out == out


@pytest.mark.parametrize("days", [[], [18262.0], [18262.0, 18262.0]])
def test_writes_dates_of_no_span_to_the_usual_figures(days: list[float]) -> None:
    curve = np.column_stack([days, np.ones(len(days))])
    assert _date_figures([curve]) == _FIGURES


def test_keeps_a_thin_layer_of_a_stacked_area_chart_an_area(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A thin layer between others is as thick as a line drawn thick (#111)."""
    figure = Figure(figsize=(6.4, 4))
    axes = figure.subplots()
    x = np.linspace(0, 10, 200)
    thin = 0.06 + 0.03 * np.sin(3 * x)
    axes.stackplot(x, 1 + 0.3 * np.sin(x), thin, 1 + 0.2 * np.cos(x))
    path = tmp_path / "stack.png"
    figure.savefig(path, dpi=250)

    assert main([str(path), "--areas", "-n", "3", "-o", str(tmp_path / "s.csv")]) == 0
    chosen = re.search(r"colours: (.*)", capsys.readouterr().err)
    assert chosen
    assert chosen.group(1).count(":area") == 3


@pytest.mark.parametrize("suffix", ["png", "pdf"])
def test_calibrates_a_symlog_axis_from_reference_points(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--symlog gives -p points on a symmetric logarithmic axis (#104)."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 400)
    axes.plot(x, 50 * np.sin(x) * np.exp(-x / 4))
    axes.set_yscale("symlog", linthresh=1)
    axes.set_xlim(0, 10)
    path = tmp_path / f"symlog.{suffix}"
    figure.savefig(path)
    factor = 0.72 if suffix == "pdf" else 1  # PDF positions are in points
    hints = []
    for point in ((0, -10), (10, -10), (0, 10), (0, 0)):
        place = axes.transData.transform(point) * factor
        hints += ["-p", "{},{}".format(*point), "-l", "{:g},{:g}".format(*place)]
    sidecar = tmp_path / "symlog.json"

    args = [str(path), *hints, "--symlog", "y=1", "--metadata", str(sidecar)]
    assert main(args) == 0
    captured = capsys.readouterr()
    rows = np.array(list(csv.reader(captured.out.splitlines()))[1:], dtype=float)
    # Within 1% of the plotted range of the curve, as the axis scales it, as
    # far as the plot goes: steep where it crosses 0, a point a little off in
    # x is much further off in y.
    dense = np.linspace(0, 10, 20000)
    scaled = to_symlog(50 * np.sin(dense) * np.exp(-dense / 4), 1)
    span = np.ptp(scaled)
    curve = np.column_stack([dense / 10, scaled / span])
    found = np.column_stack([rows[:, 0] / 10, to_symlog(rows[:, 1], 1) / span])
    distances = np.linalg.norm(found[:, None] - curve[None], axis=2).min(axis=1)
    assert np.percentile(distances, 99) < 0.01
    assert (rows[:, 1] < -1).any()
    assert (rows[:, 1] > 1).any()
    replay = shlex.split(json.loads(sidecar.read_text())["reproduce"])
    assert replay[replay.index("--symlog") + 1] == "y=1.0"
    assert main(replay[1:]) == 0
    assert capsys.readouterr().out == captured.out


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--symlog", "z=1"], "expected x=C or y=C"),
        (["--symlog", "y=-1"], "expected x=C or y=C"),
        (["--symlog", "y"], "expected x=C or y=C"),
        (["--symlog", "y=1", "--symlog", "y=2"], "give --symlog once for each axis"),
        (["--symlog", "y=1", "--log", "y"], "cannot be both --log and --symlog"),
        (["--symlog", "x=1", "-p", "2020-01-01,0"], "cannot be used with dates"),
    ],
)
def test_refuses_symlog_given_so_it_cannot_be_used(
    extra: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    points = [] if "2020-01-01,0" in extra else POINTS
    if "2020-01-01,0" in extra:
        points = ["-p", "2020-01-02,0", "-p", "2020-01-01,1"]
    with pytest.raises(SystemExit):
        main([str(EXAMPLES / "series.png"), *points, *extra])
    assert message in capsys.readouterr().err


def test_says_the_resolution_of_a_symlog_axis(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    figure = Figure(figsize=(3.6, 3), dpi=100)  # small, so the resolution is said
    axes = figure.subplots()
    axes.plot([0, 10], [-20, 20])
    axes.set_yscale("symlog", linthresh=1)
    path = tmp_path / "small.png"
    figure.savefig(path)
    hints = []
    for point in ((0, -10), (10, -10), (0, 10)):
        place = axes.transData.transform(point)
        hints += ["-p", "{},{}".format(*point), "-l", "{:g},{:g}".format(*place)]

    assert (
        main([str(path), *hints, "--symlog", "y=1", "-o", str(tmp_path / "s.csv")]) == 0
    )
    assert "units of its symlog scale on y" in capsys.readouterr().err


def test_symlog_needs_reference_points(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main([str(EXAMPLES / "series.png"), "--symlog", "y=1"])
    assert "--symlog needs -p" in capsys.readouterr().err


@pytest.mark.parametrize("start", [-0.5, 0])
def test_finds_markers_drawn_larger_than_their_legend_keys(
    start: float, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """PlotQA's legend draws its dots smaller than the plot does (#53).

    Starting at 0, the y-axis cuts through the first markers, as in PlotQA.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.arange(6)
    low, high = (
        np.array([2.0, 2.8, 1.9, 1.9, 2.3, 2.2]),
        np.array([3, 3.8, 3, 3.1, 3.5, 3.4]),
    )
    for values, colour, name in ((low, "#f0e68c", "low"), (high, "#66cdaa", "high")):
        axes.plot(x, values, "o", color=colour, ms=10, label=name, clip_on=False)
    axes.set(xlim=(start, 5.5), ylim=(0, 4.5))
    legend = axes.legend(loc="lower right", markerscale=0.6)
    path = tmp_path / "keys.png"
    figure.savefig(path)
    hints = []
    for handle in legend.legend_handles:
        assert handle is not None
        box = handle.get_window_extent()
        hints += ["-m", f"{(box.x0 + box.x1) / 2:g},{(box.y0 + box.y1) / 2:g}"]
    for point in ((start, 0), (5.5, 0), (start, 4)):  # the axes' corners
        place = axes.transData.transform(point)  # in pixels from the bottom left
        hints += ["-p", "{},{}".format(*point), "-l", "{:g},{:g}".format(*place)]

    assert main([str(path), *hints]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    for name, values in (("low", low), ("high", high)):
        own = [row for row in rows if row["series"] == name]
        np.testing.assert_allclose([float(r["x"]) for r in own], x, atol=0.05)
        np.testing.assert_allclose([float(r["y"]) for r in own], values, atol=0.05)


def test_sizes_a_black_key_by_its_markers_not_a_title(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A black title within the plot's area does not size a black key (#112).

    Without a top spine, PlotQA's title lies within the area searched for
    markers, and its round letters, nearly the key's size, outnumber the
    markers.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.arange(5)
    low, high = np.array([1.1, 1.3, 1.6, 1.5, 1.2]), np.array([1.3, 1.4, 1.4, 1.8, 1.5])
    for values, colour, name in (
        (high, "#008080", "exports"),
        (low, "#000000", "imports"),
    ):
        axes.plot(x, values, "o", color=colour, ms=10, label=name)
    axes.set(xlim=(-0.5, 4.5), ylim=(0, 2.2))
    axes.spines[["top", "right"]].set_visible(False)
    axes.text(0, 2.1, "Trade statistics of Indonesia and Latin America", fontsize=12)
    legend = axes.legend(loc="lower right", markerscale=0.6)
    path = tmp_path / "titled.png"
    figure.savefig(path)

    assert main([str(path), *_key_hints(legend)]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    for name, values in (("exports", high), ("imports", low)):
        own = [row for row in rows if row["series"] == name]
        np.testing.assert_allclose([float(r["x"]) for r in own], x, atol=0.05)
        np.testing.assert_allclose([float(r["y"]) for r in own], values, atol=0.05)


def test_finds_markers_at_a_first_category_given_as_a_reference_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plot area runs to the axes, not the leftmost point given (#112).

    The first category's tick lies inside the axes, as in PlotQA, and an
    area from it would cut its markers in half.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.arange(3)
    low, high = np.array([10.6, 8.3, 6.3]), np.array([22.5, 22.8, 20.4])
    for values, colour, name in ((high, "#d2b48c", "high"), (low, "#556b2f", "low")):
        axes.plot(x, values, "o", color=colour, ms=10, label=name)
    axes.set(xlim=(-0.2, 2.2), ylim=(0, 25), xticks=x)
    legend = axes.legend(loc="center right", markerscale=0.6)
    path = tmp_path / "first.png"
    figure.savefig(path)
    hints = _key_hints(legend)
    for point in ((0, 0), (2, 0), (0, 20)):  # ticks, the first on the x-axis
        place = axes.transData.transform(point)
        hints += ["-p", "{},{}".format(*point), "-l", "{:g},{:g}".format(*place)]

    assert main([str(path), *hints]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    for name, values in (("high", high), ("low", low)):
        own = [row for row in rows if row["series"] == name]
        np.testing.assert_allclose([float(r["x"]) for r in own], x, atol=0.05)
        np.testing.assert_allclose([float(r["y"]) for r in own], values, atol=0.1)


@pytest.mark.parametrize(
    ("form", "months", "suffix"),
    [
        *(
            (form, months, suffix)
            for suffix in ("pdf", "svg")
            for form, months in (("%Y-%m", 1), ("%b %Y", 2), ("%Y-%m-%d", 2))
        ),
        ("%Y-%m", 2, "png"),
        ("%b %Y", 2, "png"),
    ],
)
def test_reads_an_x_axis_labelled_with_dates(
    form: str,
    months: int,
    suffix: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dated tick labels are read as dates, a month or so apart (#69).

    Labelled every two months, the labels run together in the drawing, and
    OCR reads a row of labels with words in them, such as Jan 2020, as one
    line in a PNG, which is parted at the gaps between them.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    days = np.arange(18262, 18628.0)  # 2020-01-01 to 2020-12-31, in days from 1970
    axes.plot(days, 2 + np.sin((days - days[0]) / 30), color="C0")
    starts = [dt.date(2020 + month // 12, month % 12 + 1, 1) for month in range(13)]
    ticks = [(start - dt.date(1970, 1, 1)).days for start in starts[::months]]
    axes.xaxis.set_major_locator(FixedLocator(ticks))
    axes.xaxis.set_major_formatter(
        FuncFormatter(
            lambda x, _: (dt.date(1970, 1, 1) + dt.timedelta(float(x))).strftime(form)
        )
    )
    path = tmp_path / f"dated.{suffix}"
    figure.savefig(path)
    sidecar = tmp_path / "dated.json"

    assert main([str(path), "--metadata", str(sidecar)]) == 0
    captured = capsys.readouterr()
    shown = ", ".join(start.isoformat() for start in starts[::months])
    assert f"x-axis with ticks at {shown}" in captured.err
    rows = list(csv.reader(captured.out.splitlines()))[1:]
    found = np.array([dates.parse(x) for x, _ in rows])
    values = np.array([float(y) for _, y in rows])
    near = 0.05 if suffix == "png" else 0.02  # a PNG's line caps reach past its ends
    np.testing.assert_allclose(values, 2 + np.sin((found - days[0]) / 30), atol=near)
    assert found.min() < days[0] + 1
    assert found.max() > days[-1] - 1
    replay = shlex.split(json.loads(sidecar.read_text())["reproduce"])
    assert main(replay[1:]) == 0
    assert capsys.readouterr().out == captured.out


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_does_not_read_spans_of_years_as_dates(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Financial years, such as 2008-09, are not months, though written alike."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    axes.plot([0, 1, 2, 3], [3, 5, 4, 6])
    axes.set_xticks([0, 1, 2, 3], ["2008-09", "2009-10", "2010-11", "2011-12"])
    path = tmp_path / f"years.{suffix}"
    figure.savefig(path)

    main([str(path)])
    assert "2008-09-01" not in capsys.readouterr().err


def test_takes_markers_on_a_line_as_that_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A line drawn with markers is one series, so -n counts it once (#52)."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.arange(5)
    # The line cuts the corners at its peaks, past where markers hide it.
    axes.plot(x, [20, 26, 19, 25, 21], "o--", color="green")
    axes.plot(x, [2, 3, 4, 5, 6], "^-", color="red")
    axes.set_ylim(0, 27)
    path = tmp_path / "marked.png"
    figure.savefig(path)

    assert main([str(path), "-n", "2"]) == 0
    captured = capsys.readouterr()
    colours = next(line for line in captured.err.splitlines() if "colours:" in line)
    options = colours.split()[3::2]
    assert sorted(options) == ["008000:dashed", "ff0000:solid"]  # neither markers
    rows = list(csv.reader(captured.out.splitlines()))[1:]
    assert {row[0] for row in rows} == {"1", "2"}
    # The line is traced through its markers, so it reaches its peaks.
    green = [float(y) for name, _, y in rows if name == "2"]
    assert max(green) == pytest.approx(26, abs=0.1)
    assert min(green) == pytest.approx(19, abs=0.1)

    # The markers are still there to choose, and the options replay the lines.
    assert main([str(path), "-c", "008000:markers"]) == 0
    marks = list(csv.reader(capsys.readouterr().out.splitlines()))[1:]
    assert len(marks) == len(x)
    replay = [arg for option in options for arg in ("-c", option)]
    assert main([str(path), *replay]) == 0
    assert capsys.readouterr().out == captured.out


def test_keeps_markers_scattered_about_a_line_of_their_colour(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Data and the line fitted to them, in one colour, are two series."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.linspace(0, 10, 12)
    noise = np.array([1.5, -1.2, 1.8, -1.6, 1.3, -1.9, 1.4, -1.5, 1.7, -1.3, 1.6, -1.4])
    axes.plot(x, 2 * x + 3 + noise, "o", color="C0")
    axes.plot(x, 2 * x + 3, "-", color="C0")
    path = tmp_path / "fitted.png"
    figure.savefig(path)

    assert main([str(path), "-n", "2"]) == 0
    assert ":markers -c 1f77b4:solid" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [[], ["--remove-grid"]])
@pytest.mark.parametrize(
    "level",
    [
        # Nearly level, as a reference line is, though dotted and with markers.
        ([2.3, 2.5, 2.7, 2.9], "D:", "green"),
        # Level, as one grid line is, as in ChartX's line_num_496 (#55).
        ([2.6, 2.6, 2.6, 2.6], "-", "#f4b400"),
    ],
)
def test_takes_a_level_series_for_a_curve_when_n_asks_for_it(
    level: tuple[list[float], str, str],
    extra: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A level series looks like a reference line, unless -n needs it for a curve."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.arange(2001, 2005)
    axes.plot(x, [30, 34, 31, 36], "o-", color="red")
    axes.plot(x, [20, 22, 25, 21], "s-", color="blue")
    values, style, colour = level
    axes.plot(x, values, style, color=colour)
    axes.set(xticks=x, ylim=(0, 40))
    path = tmp_path / "level.png"
    figure.savefig(path)

    assert main([str(path), "-n", "3", *extra]) == 0
    captured = capsys.readouterr()
    assert "took reference lines for curves, as -n 3 asks" in captured.err
    rows = list(csv.reader(captured.out.splitlines()))[1:]
    found = [float(y) for name, _, y in rows if name == "3"]
    assert 2.2 < min(found) <= max(found) < 3

    assert main([str(path), "-n", "5"]) == 1  # too many, either way
    assert "found only 2 of 5 curves" in capsys.readouterr().err


@pytest.mark.parametrize("suffix", ["png", "pdf", "svg"])
def test_reads_an_x_axis_of_categories(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Words along the x-axis are categories, and the CSV names them (#54)."""
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
    values = [3.0, 5.0, 4.0, 6.0, 7.0, 5.0]
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    axes.plot(months, values, "-", color="C1")
    axes.set_xlabel("Month")
    path = tmp_path / f"months.{suffix}"
    figure.savefig(path)
    sidecar = tmp_path / "months.json"

    assert main([str(path), "--metadata", str(sidecar)]) == 0
    captured = capsys.readouterr()
    assert 'x-axis "Month" with categories Jan, Feb, Mar, Apr, May, Jun' in captured.err
    rows = list(csv.reader(captured.out.splitlines()))
    assert rows[0] == ["Month", "y"]
    assert [x for x, _ in rows[1:]] == months
    np.testing.assert_allclose([float(y) for _, y in rows[1:]], values, atol=0.05)

    replay = shlex.split(json.loads(sidecar.read_text())["reproduce"])
    assert main(replay[1:]) == 0
    assert capsys.readouterr().out == captured.out


def test_reads_categories_of_several_words(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A category may be named in several words, as a country is."""
    countries = ["United States", "China", "Japan", "Germany"]
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    axes.plot(countries, [3, 5, 4, 6], "-")
    path = tmp_path / "countries.pdf"
    figure.savefig(path)

    assert main([str(path)]) == 0
    rows = list(csv.reader(capsys.readouterr().out.splitlines()))[1:]
    assert rows == [
        ["United States", "3"],
        ["China", "5"],
        ["Japan", "4"],
        ["Germany", "6"],
    ]


@pytest.mark.parametrize("suffix", ["png", "pdf"])
def test_does_not_read_a_legend_below_too_few_tick_labels_as_categories(
    suffix: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two numbers along x are an axis's, so a legend below them is no category."""
    figure = Figure(figsize=(6.4, 4.8), dpi=100)
    axes = figure.subplots()
    for offset, name in enumerate(["Alpha", "Beta", "Gamma"]):
        axes.plot([0, 10], [offset, offset + 2], label=name)
    axes.set_xticks([0, 10])
    figure.legend(ncol=3, loc="lower center")
    figure.subplots_adjust(bottom=0.2)
    path = tmp_path / f"legend.{suffix}"
    figure.savefig(path)

    assert main([str(path), "-n", "3"]) == 1
    assert "found no row of 3 or more numbers" in capsys.readouterr().err


def test_gives_grouped_bars_and_error_bars_at_their_categories(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Bars beside their category, and markers' bounds, keep to their category."""
    regions = ["North", "South", "East", "West"]
    x = np.arange(4)
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    axes.bar(x - 0.2, [3, 5, 4, 6], 0.4, color="C0")
    axes.bar(x + 0.2, [2, 4, 5, 3], 0.4, color="C1")
    axes.set_xticks(x, regions)
    path = tmp_path / "grouped.png"
    figure.savefig(path)

    assert main([str(path), "--bars", "-n", "2"]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert [row["x"] for row in rows] == regions * 2
    heights = [float(row["y"]) for row in rows]
    np.testing.assert_allclose(heights, [3, 5, 4, 6, 2, 4, 5, 3], atol=0.05)

    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    axes.errorbar(regions, [3, 5, 4, 6], yerr=0.5, fmt="o", color="C0", capsize=3)
    path = tmp_path / "errors.png"
    figure.savefig(path)

    assert main([str(path), "--error-bars", "-n", "1"]) == 0
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert [row["x"] for row in rows] == regions
    lows = [float(row["y_low"]) for row in rows]
    np.testing.assert_allclose(lows, [2.5, 4.5, 3.5, 5.5], atol=0.05)


def test_finds_two_markers_of_a_brown_key_under_a_grey_title(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Grey letters lie near a brown, but are not its markers (#112).

    Two markers are few to size the key by, and the key is smaller than
    they are, as in PlotQA.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.arange(2)
    for offset, colour in ((3, "#a52a2a"), (6, "#1f77b4")):
        axes.plot(x, offset + x, "o", color=colour, ms=9, label=colour)
    axes.set_title("Proportion of people over 60 in each region", color="#444444")
    legend = axes.legend(loc="center right", markerscale=0.6)
    path = tmp_path / "brown.png"
    figure.savefig(path)
    hints = []
    for handle in legend.legend_handles:
        assert handle is not None
        box = handle.get_window_extent()
        hints += ["-m", f"{(box.x0 + box.x1) / 2:g},{(box.y0 + box.y1) / 2:g}"]

    assert main([str(path), *hints]) == 0
    captured = capsys.readouterr()
    assert "markers found in each series: 2, 2" in captured.err
    rows = list(csv.DictReader(captured.out.splitlines()))
    ys = sorted(round(float(row["y"])) for row in rows)
    assert ys == [3, 4, 6, 7]


def _key_hints(legend: Legend) -> list[str]:
    """Return ``-m`` options for the middles of a legend's keys."""
    hints = []
    for handle in legend.legend_handles:
        assert handle is not None
        box = handle.get_window_extent()
        hints += ["-m", f"{(box.x0 + box.x1) / 2:g},{(box.y0 + box.y1) / 2:g}"]
    return hints


@pytest.mark.parametrize(
    "colours",
    [("#808000", "#b8860b"), ("#000000", "#556b2f")],
    ids=["olive-goldenrod", "black-olive"],
)
def test_tells_apart_keys_of_near_hues(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], colours: tuple[str, str]
) -> None:
    """Olive and dark goldenrod differ in hue less than in lightness (#112)."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.arange(5)
    for offset, colour in zip((3, 6), colours, strict=True):
        axes.plot(x, offset + x / 4, "o", color=colour, ms=9, label=colour)
    legend = axes.legend(loc="center right")
    path = tmp_path / "hues.png"
    figure.savefig(path)

    assert main([str(path), *_key_hints(legend)]) == 0
    captured = capsys.readouterr()
    assert "markers found in each series: 5, 5" in captured.err
    assert "look alike" not in captured.err
    rows = list(csv.DictReader(captured.out.splitlines()))
    names = list(dict.fromkeys(row["series"] for row in rows))
    assert len(names) == 2
    for offset, name in zip((3, 6), names, strict=True):
        ys = [float(row["y"]) for row in rows if row["series"] == name]
        np.testing.assert_allclose(ys, offset + x / 4, atol=0.05)


def test_sizes_a_key_by_its_one_whole_marker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The y-axis cuts one of two markers in half, as in PlotQA (#112).

    The half is not round, so the key is sized by the whole marker alone.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    x = np.arange(2)
    for offset, colour in ((70, "#90ee90"), (82, "#a52a2a")):
        axes.plot(
            x, offset + 10 * x, "o", color=colour, ms=12, label=colour, clip_on=False
        )
    axes.set(xlim=(0, 1.1), ylim=(0, 100))
    legend = axes.legend(loc="center right", markerscale=0.6)
    path = tmp_path / "cut.png"
    figure.savefig(path)
    hints = _key_hints(legend)
    for point in ((0, 0), (1.1, 0), (0, 100)):  # the axes' corners
        place = axes.transData.transform(point)  # in pixels from the bottom left
        hints += ["-p", "{},{}".format(*point), "-l", "{:g},{:g}".format(*place)]

    assert main([str(path), *hints]) == 0
    captured = capsys.readouterr()
    assert "markers found in each series: 2, 2" in captured.err
    rows = list(csv.DictReader(captured.out.splitlines()))
    ys = sorted(round(float(row["y"])) for row in rows)
    assert ys == [70, 80, 82, 92]


@pytest.mark.parametrize("rotation", [0, -90])
def test_reads_thin_grey_tick_labels(
    rotation: float, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Otsu's method splits thin grey digits, as PlotQA draws them (#52).

    Their pieces were taken for more characters than OCR read, as if it had
    lost a decimal point.
    """
    figure = Figure(figsize=(9, 6.5), dpi=100)
    axes = figure.subplots()
    x = np.arange(2007, 2011)
    axes.plot(x, [6.4, 6.9, 10.8, 11.0], "o", color="#ffa500", ms=9)
    axes.set_xticks(x)
    axes.tick_params(labelcolor="#808080")
    axes.tick_params(axis="x", labelrotation=rotation)
    axes.set_ylim(0, 50)
    path = tmp_path / "grey.png"
    figure.savefig(path)

    assert main([str(path)]) == 0
    captured = capsys.readouterr()
    assert "x-axis with ticks at 2007, 2008" in captured.err
    rows = np.array(list(csv.reader(captured.out.splitlines()))[1:], dtype=float)
    np.testing.assert_allclose(rows[:, 1], [6.4, 6.9, 10.8, 11.0], atol=0.2)


@pytest.mark.parametrize(
    "years",
    [["2003", "2004", "2006", "2012"], ["1996", "2002", "2005", "2008", "2012"]],
)
def test_reads_years_at_even_spacing_as_categories(
    years: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """PlotQA spaces the years of its data evenly, whatever their steps (#52).

    Three of 1996, 2002, 2005, 2008 and 2012 are in line, and were read as
    a linear axis without the others.
    """
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    values = 3 + np.arange(len(years)) ** 2 / 4
    axes.plot(range(len(years)), values, "o", color="#c71585", ms=9)
    axes.set_xticks(range(len(years)), years)
    axes.set_ylim(0, 10)
    path = tmp_path / "years.png"
    figure.savefig(path)

    assert main([str(path)]) == 0
    captured = capsys.readouterr()
    assert f"x-axis with categories {', '.join(years)}" in captured.err
    rows = list(csv.reader(captured.out.splitlines()))[1:]
    assert [x for x, _ in rows] == years
    np.testing.assert_allclose([float(y) for _, y in rows], values, atol=0.05)
