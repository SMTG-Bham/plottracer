"""Tests for reading bar charts, and area charts along the edges of their areas."""

import csv
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from matplotlib.axes import Axes as PlotAxes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from plottracer import (
    FILLED,
    ErrorBars,
    find_area_colours,
    find_pdf_area_colours,
    load_image,
    load_pdf,
    load_svg,
    read_pdf_axes,
    trace_areas,
    trace_bars,
    trace_pdf_areas,
    trace_pdf_bars,
)
from plottracer import pdf as pdf_module
from plottracer.cli import _shape_dots, main
from plottracer.digitize import _bar_series
from plottracer.pdf import _crossings, _rectangle

EXAMPLES = Path(__file__).parents[1] / "examples"
SITES = np.arange(1, 6)
HEIGHTS = np.array([3, 7, 2, 5, 4])
OTHERS = np.array([2, 1, 3, 2, 1])  # the second series, grouped or stacked
X = np.linspace(0, 10, 200)
Y = np.sin(X) + 1.5
BLUE, ORANGE = (31, 119, 180), (255, 127, 14)


def bars(axes: PlotAxes) -> None:
    """Draw the bars of issue #70."""
    axes.bar(SITES, HEIGHTS)


def grouped(axes: PlotAxes) -> None:
    """Draw two series of bars side by side."""
    axes.bar(SITES - 0.2, HEIGHTS, 0.4)
    axes.bar(SITES + 0.2, OTHERS, 0.4)


def stacked(axes: PlotAxes) -> None:
    """Draw a series of bars on top of another."""
    axes.bar(SITES, HEIGHTS)
    axes.bar(SITES, OTHERS, bottom=HEIGHTS)


def across(axes: PlotAxes) -> None:
    """Draw the bars of issue #70 running across, as barh does."""
    axes.barh(SITES, HEIGHTS)


def lined(axes: PlotAxes) -> None:
    """Draw the bars of issue #70, and a black line across them."""
    axes.bar(SITES, HEIGHTS)
    axes.plot(SITES, OTHERS, color="black")


def area(axes: PlotAxes) -> None:
    """Draw the area chart of issue #71."""
    axes.fill_between(X, 0, Y)


def stack(axes: PlotAxes) -> None:
    """Draw the stacked area chart of issue #71."""
    axes.stackplot(X, Y, 0.5 * Y)


def drawn(
    tmp_path: Path, draw: Callable[[PlotAxes], None], suffix: str
) -> tuple[Path, PlotAxes]:
    """Draw a plot on a 6.4 by 4 inch figure, save it, and return its file and axes."""
    figure = Figure(figsize=(6.4, 4), dpi=100)
    axes = figure.subplots()
    draw(axes)
    path = tmp_path / f"{draw.__name__}.{suffix}"
    figure.savefig(path)
    return path, axes


def located(axes: PlotAxes) -> list[str]:
    """Return -p and -l options for three points, from where matplotlib drew them."""
    (left, right), (bottom, top) = axes.get_xlim(), axes.get_ylim()
    points = [(left, bottom), (right, bottom), (left, top)]
    options = []
    for x, y in points:
        options += ["-p", f"{float(x)!r},{float(y)!r}"]
    for x, y in axes.transData.transform(points):
        options += ["-l", f"{float(x)!r},{float(y)!r}"]
    return options


def read(path: Path) -> dict[str, list[dict[str, float]]]:
    """Return the rows of each series in a CSV file, by its number or name."""
    series: dict[str, list[dict[str, float]]] = {}
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            name = row.pop("series", "1")
            series.setdefault(name, []).append(
                {key: float(value or "nan") for key, value in row.items()}
            )
    return series


def column(rows: list[dict[str, float]], key: str) -> npt.NDArray[np.float64]:
    """Return a column of rows as an array."""
    return np.array([row[key] for row in rows])


def corner_of(axes: PlotAxes) -> tuple[float, float]:
    """Return the pixel position where the axes cross, from where matplotlib drew it."""
    x, y = axes.transData.transform((axes.get_xlim()[0], axes.get_ylim()[0]))
    return float(x), float(y)


def span(axes: PlotAxes) -> float:
    """Return how far the y-axis runs."""
    bottom, top = axes.get_ylim()
    return float(top - bottom)


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_reads_bars_exactly_from_drawings(tmp_path: Path, suffix: str) -> None:
    path, _ = drawn(tmp_path, bars, suffix)

    assert main([str(path), "--bars", "-o", str(tmp_path / "out.csv")]) == 0

    (rows,) = read(tmp_path / "out.csv").values()
    np.testing.assert_allclose(column(rows, "x"), SITES, atol=1e-5)
    np.testing.assert_allclose(column(rows, "y"), HEIGHTS, atol=1e-5)
    np.testing.assert_allclose(column(rows, "y_low"), 0, atol=1e-5)
    np.testing.assert_allclose(column(rows, "y_high"), HEIGHTS, atol=1e-5)
    np.testing.assert_allclose(column(rows, "x_low"), SITES - 0.4, atol=1e-5)
    np.testing.assert_allclose(column(rows, "x_high"), SITES + 0.4, atol=1e-5)


def test_reads_bars_from_an_image(tmp_path: Path) -> None:
    path, axes = drawn(tmp_path, bars, "png")

    assert main([str(path), "--bars", "-o", str(tmp_path / "out.csv")]) == 0

    (rows,) = read(tmp_path / "out.csv").values()
    np.testing.assert_allclose(column(rows, "x"), SITES, atol=0.02)
    np.testing.assert_allclose(column(rows, "y"), HEIGHTS, atol=0.005 * span(axes))
    np.testing.assert_allclose(column(rows, "y_low"), 0, atol=0.005 * span(axes))


@pytest.mark.parametrize("suffix", ["png", "pdf"])
@pytest.mark.parametrize("draw", [grouped, stacked])
def test_reads_grouped_and_stacked_bars(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    draw: Callable[[PlotAxes], None],
    suffix: str,
) -> None:
    path, axes = drawn(tmp_path, draw, suffix)
    calibration = located(axes) if suffix == "png" else []
    output = ["-o", str(tmp_path / "out.csv")]

    assert main([str(path), *calibration, "--bars", "-n", "2", *output]) == 0
    assert "colours: -c 1f77b4:bars -c ff7f0e:bars" in capsys.readouterr().err
    first, second = read(tmp_path / "out.csv").values()
    assert (
        main([str(path), *calibration, "--bars", "-n", "2", "--stacked", *output]) == 0
    )
    own = read(tmp_path / "out.csv")["2"]

    tolerance = 0.005 * span(axes) if suffix == "png" else 1e-5
    np.testing.assert_allclose(column(first, "y"), HEIGHTS, atol=tolerance)
    if draw is grouped:
        np.testing.assert_allclose(column(first, "x"), SITES - 0.2, atol=0.02)
        np.testing.assert_allclose(column(second, "x"), SITES + 0.2, atol=0.02)
        np.testing.assert_allclose(column(second, "y"), OTHERS, atol=tolerance)
        np.testing.assert_allclose(column(own, "y"), OTHERS, atol=tolerance)
    else:
        np.testing.assert_allclose(column(second, "x"), SITES, atol=0.02)
        np.testing.assert_allclose(
            column(second, "y"), HEIGHTS + OTHERS, atol=tolerance
        )
        np.testing.assert_allclose(column(second, "y_low"), HEIGHTS, atol=tolerance)
        np.testing.assert_allclose(column(own, "y"), OTHERS, atol=2 * tolerance)


@pytest.mark.parametrize("suffix", ["png", "pdf"])
def test_reads_bars_that_run_across(tmp_path: Path, suffix: str) -> None:
    path, axes = drawn(tmp_path, across, suffix)
    calibration = located(axes) if suffix == "png" else []

    assert main([str(path), *calibration, "--bars", "-o", str(tmp_path / "o.csv")]) == 0

    (rows,) = read(tmp_path / "o.csv").values()
    tolerance = 0.005 * float(np.ptp(axes.get_xlim())) if suffix == "png" else 1e-5
    np.testing.assert_allclose(column(rows, "x"), HEIGHTS, atol=tolerance)
    np.testing.assert_allclose(column(rows, "x_low"), 0, atol=tolerance)
    np.testing.assert_allclose(column(rows, "y"), SITES, atol=0.02)
    np.testing.assert_allclose(
        column(rows, "y_high") - column(rows, "y_low"), 0.8, atol=0.02
    )


def test_bars_below_their_baseline_give_their_bottoms(tmp_path: Path) -> None:
    values = np.array([3, -2, 5, -4, 1])

    def negative(axes: PlotAxes) -> None:
        axes.bar(SITES, values)
        axes.set_yticks([0, 2, 4])  # positive labels, as PDFium reads them

    path, _ = drawn(tmp_path, negative, "pdf")
    output = ["-o", str(tmp_path / "out.csv")]

    assert main([str(path), "-c", "1f77b4:bars", *output]) == 0
    (rows,) = read(tmp_path / "out.csv").values()
    assert main([str(path), "-c", "1f77b4:bars", "--stacked", *output]) == 0
    (own,) = read(tmp_path / "out.csv").values()

    np.testing.assert_allclose(column(rows, "y"), values, atol=1e-5)
    np.testing.assert_allclose(column(own, "y"), values, atol=1e-5)
    np.testing.assert_allclose(column(rows, "y_high"), np.maximum(values, 0), atol=1e-5)


@pytest.mark.parametrize("suffix", ["pdf", "svg", "png"])
def test_traces_an_area_along_its_upper_edge(tmp_path: Path, suffix: str) -> None:
    path, axes = drawn(tmp_path, area, suffix)

    assert main([str(path), "-c", "1f77b4:area", "-o", str(tmp_path / "o.csv")]) == 0

    (rows,) = read(tmp_path / "o.csv").values()
    assert list(rows[0]) == ["x", "y", "y_low", "y_high"]
    x, y = column(rows, "x"), column(rows, "y")
    tolerance = 0.01 * span(axes) if suffix == "png" else 1e-5
    np.testing.assert_allclose(y, np.sin(x) + 1.5, atol=tolerance)
    np.testing.assert_allclose(column(rows, "y_high"), y)
    np.testing.assert_allclose(column(rows, "y_low"), 0, atol=tolerance)
    if suffix != "png":
        np.testing.assert_allclose(x, X, atol=1e-5)


@pytest.mark.parametrize("suffix", ["png", "pdf"])
def test_traces_each_layer_of_a_stack(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], suffix: str
) -> None:
    path, axes = drawn(tmp_path, stack, suffix)
    calibration = located(axes) if suffix == "png" else []
    output = ["-o", str(tmp_path / "out.csv")]

    assert main([str(path), *calibration, "--areas", "-n", "2", *output]) == 0
    assert "colours: -c 1f77b4:area -c ff7f0e:area" in capsys.readouterr().err
    lower, upper = read(tmp_path / "out.csv").values()
    assert (
        main([str(path), *calibration, "--areas", "-n", "2", "--stacked", *output]) == 0
    )
    _, own = read(tmp_path / "out.csv").values()

    tolerance = 0.01 * span(axes) if suffix == "png" else 1e-5
    for rows, layer in ((lower, Y), (upper, 1.5 * Y), (own, 0.5 * Y)):
        x, y = column(rows, "x"), column(rows, "y")
        if suffix == "pdf":  # a point at each corner of the outline, as drawn
            np.testing.assert_allclose(x, X, atol=1e-5)
            np.testing.assert_allclose(y, layer, atol=tolerance)
        else:
            inside = (x > 0.05) & (x < 9.95)  # the ends are upright
            truth = np.interp(x, X, layer)
            np.testing.assert_allclose(y[inside], truth[inside], atol=tolerance)
    np.testing.assert_allclose(
        column(upper, "y_low"), column(lower, "y"), atol=tolerance
    )


def test_bands_are_left_out_unless_picked_as_areas(tmp_path: Path) -> None:
    def banded(axes: PlotAxes) -> None:
        axes.plot(X, Y, color="C0")
        axes.fill_between(X, Y - 0.3, Y + 0.3, color="C0", alpha=0.2, linewidth=0)

    path, axes = drawn(tmp_path, banded, "png")
    options = [str(path), *located(axes), "-o", str(tmp_path / "out.csv")]

    assert main(options) == 0
    (curve,) = read(tmp_path / "out.csv").values()
    assert main([*options, "-c", "1f77b4", "-c", "d2e4f0:area"]) == 0  # its blend
    line, band = read(tmp_path / "out.csv").values()

    assert list(curve[0]) == ["x", "y"]
    np.testing.assert_array_equal(column(line, "y"), column(curve, "y"))
    x = column(band, "x")
    for key, offset in (("y_low", -0.3), ("y_high", 0.3)):
        truth = np.interp(x, X, Y + offset)
        assert np.max(np.abs(column(band, key) - truth)) < 0.01 * span(axes)


HINT = "give --bars to read bars, or --areas to trace areas"


@pytest.mark.parametrize(
    ("plotted", "extra", "message"),
    [
        (
            (bars, "png"),
            ["-n", "1"],
            "no curve found; left out #1f77b4 (65906 pixels), as it fills areas; "
            + HINT,
        ),
        (
            (bars, "png"),
            ["-c", "1f77b4"],
            (
                "colour #1f77b4 fills areas rather than a curve; give -c 1f77b4:bars "
                "for its bars, or -c 1f77b4:area for its edges"
            ),
        ),
        (
            (bars, "png"),
            ["--bars", "-n", "2"],
            "found only 1 of 2 curves, -c 1f77b4:bars\n",
        ),
        (
            (area, "pdf"),
            ["-n", "1"],
            f"no curve found; left out #1f77b4, as it fills areas; {HINT}",
        ),
        (
            (bars, "pdf"),
            ["-c", "1f77b4:bars2"],
            "found only 1 bars series of colour #1f77b4",
        ),
    ],
)
def test_says_how_to_read_colours_that_fill_areas(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    plotted: tuple[Callable[[PlotAxes], None], str],
    extra: list[str],
    message: str,
) -> None:
    draw, suffix = plotted
    path, axes = drawn(tmp_path, draw, suffix)
    calibration = located(axes) if suffix == "png" else []

    assert main([str(path), *calibration, *extra]) == 1

    assert f"plottracer: error: {message}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            ["--bars", "--error-bars"],
            "--error-bars reads markers; bars and areas have bounds of their own",
        ),
        (
            ["-c", "1f77b4:area", "--error-bars"],
            "--error-bars reads markers; bars and areas have bounds of their own",
        ),
        (["--stacked"], "--stacked needs --bars, --areas, or -c with :bars or :area"),
    ],
)
def test_refuses_options_that_do_not_go_with_bars_and_areas(
    capsys: pytest.CaptureFixture[str], options: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as raised:
        main([str(EXAMPLES / "series.pdf"), *options])

    assert raised.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("example", "options"),
    [
        ("series.png", ["-p", "0,0", "-p", "10,0", "-p", "0,1", "-l", "80,44"]),
        ("series.pdf", []),
    ],
)
def test_reads_curves_as_before_without_areas_to_read(
    capsys: pytest.CaptureFixture[str], example: str, options: list[str]
) -> None:
    located = [*options, "-l", "576,44", "-l", "80,147"] if options else []
    command = [str(EXAMPLES / example), *located, "-n", "4"]

    assert main(command) == 0
    plain = capsys.readouterr()
    assert main([*command, "--areas"]) == 0

    assert capsys.readouterr() == plain


def test_previews_and_records_bars(tmp_path: Path) -> None:
    path, axes = drawn(tmp_path, stacked, "png")
    preview, record = tmp_path / "preview.png", tmp_path / "run.json"

    options = ["--bars", "-n", "2", "--stacked", "--preview", str(preview)]
    assert main([str(path), *located(axes), *options, "--metadata", str(record)]) == 0

    command = json.loads(record.read_text())["reproduce"].split()
    assert command[-4:] == ["-c", "1f77b4:bars", "-c", "ff7f0e:bars"]
    assert "--stacked" in command
    shown = load_image(preview)
    x, y = axes.transData.transform((1.4, 4)).round().astype(int)  # a bar's side
    assert tuple(shown[shown.shape[0] - y, x]) == ORANGE


def test_previews_areas_in_drawings(tmp_path: Path) -> None:
    path, _ = drawn(tmp_path, stack, "pdf")
    preview = tmp_path / "preview.png"

    assert main([str(path), "--areas", "-n", "2", "--preview", str(preview)]) == 0

    shown = load_image(preview)
    assert np.any(np.all(shown == ORANGE, axis=2))


def test_leaves_filled_areas_in_the_classes_traced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, axes = drawn(tmp_path, lined, "png")
    options = [str(path), *located(axes), "--classes", str(tmp_path / "c.png")]

    assert main([*options, "-c", "000000"]) == 0
    line = capsys.readouterr().err.split("excluded from line traces")[1]
    assert main([*options, "-c", "000000", "-c", "1f77b4:bars"]) == 0
    both = capsys.readouterr().err.split("excluded from line traces")[1]

    fills = ("shaded band", "background span", "filled area")
    assert any(f"{kind} (" in line for kind in fills)
    assert not any(kind in both for kind in fills)


def test_measures_the_strokes_of_curves_beside_bars(tmp_path: Path) -> None:
    path, axes = drawn(tmp_path, lined, "png")
    output = ["-o", str(tmp_path / "out.csv"), "--trace-range"]
    picks = ["-c", "1f77b4:bars", "-c", "000000"]

    assert main([str(path), *located(axes), *picks, *output]) == 0

    shapes, line = read(tmp_path / "out.csv").values()
    assert np.isnan(column(shapes, "trace_low")).all()
    assert np.isfinite(column(line, "trace_low")).any()
    assert np.isnan(column(line, "y_low")).all()


def test_finds_the_colours_that_fill_areas(tmp_path: Path) -> None:
    path, axes = drawn(tmp_path, stacked, "png")
    image = load_image(path)
    origin = corner_of(axes)
    pdf = load_pdf(drawn(tmp_path, stacked, "pdf")[0])
    corner = read_pdf_axes(pdf).calibration.origin

    assert find_area_colours(image, 2, origin) == [BLUE, ORANGE]
    assert find_pdf_area_colours(pdf, 2, corner) == [BLUE, ORANGE]
    with pytest.raises(ValueError, match="found only 2 of 3 colours that fill areas"):
        find_area_colours(image, 3, origin)
    with pytest.raises(ValueError, match="found only 2 of 3 colours that fill areas"):
        find_pdf_area_colours(pdf, 3, corner)
    with pytest.raises(ValueError, match="no colour fills areas"):
        find_area_colours(load_image(EXAMPLES / "series.png"), 1, (80, 44))
    with pytest.raises(ValueError, match="no colour fills areas"):
        find_pdf_area_colours(load_pdf(EXAMPLES / "series.pdf"), 1, (57.6, 31.68))


def test_traces_bars_and_areas_in_python(tmp_path: Path) -> None:
    path, axes = drawn(tmp_path, stacked, "png")
    image = load_image(path)
    origin = corner_of(axes)

    lower, upper = trace_bars(image, [BLUE, ORANGE], origin)
    (edges,) = trace_areas(image, [ORANGE], origin)

    assert (lower.style, upper.style, edges.style) == ("bars", "bars", "area")
    assert set(FILLED) == {"area", "bars"}
    assert upper.bounds is not None
    assert edges.bounds is not None
    data = axes.transData.inverted()
    np.testing.assert_allclose(
        data.transform(upper.points)[:, 1], HEIGHTS + OTHERS, atol=0.05
    )
    bottoms = data.transform(upper.bounds[:, [2, 0]])[:, 1]
    np.testing.assert_allclose(bottoms, HEIGHTS, atol=0.05)
    assert np.isnan(edges.bounds[:, 2:]).all()
    assert lower.width == pytest.approx(0.8 * axes.transData.get_matrix()[0, 0], abs=1)


def test_leaves_out_shapes_that_are_not_bars_or_areas(tmp_path: Path) -> None:
    def busy(axes: PlotAxes) -> None:
        axes.bar([1, 2], [3, 5], color="C0")
        axes.scatter([1.5, 2.5], [1, 2], marker="s", color="C1")  # in forms
        axes.fill([2.6, 3.0, 2.8], [1, 1, 4], color="C2")  # not a rectangle
        axes.figure.patches.append(  # left of the axes
            Rectangle(
                (0.01, 0.4), 0.05, 0.2, color="C3", transform=axes.figure.transFigure
            )
        )
        axes.set_xlim(0.5, 3.5)

    path, _ = drawn(tmp_path, busy, "pdf")
    drawing = load_pdf(path)
    calibration = read_pdf_axes(drawing).calibration
    origin = calibration.origin

    assert find_pdf_area_colours(drawing, 2, origin) == [BLUE, (44, 160, 44)]
    (found,) = trace_pdf_bars(drawing, [BLUE], origin)
    assert calibration.to_data(found.points).round(6).tolist() == [[1, 3], [2, 5]]
    (empty,) = trace_pdf_bars(drawing, [(44, 160, 44)], origin)
    assert len(empty.points) == 0
    (peak,) = trace_pdf_areas(drawing, [(44, 160, 44)], origin)
    np.testing.assert_allclose(
        calibration.to_data(peak.points)[:, 1], [1, 4, 1], atol=1e-5
    )
    assert found.bounds is not None
    left, bottom, right, top = found.bounds[0][[2, 0, 3, 1]]
    masked = replace(drawing, masks=((left, bottom, right, top),))
    (fewer,) = trace_pdf_bars(masked, [BLUE], origin)
    assert len(fewer.points) == 1


def test_reads_the_baseline_of_lone_or_missing_bars() -> None:
    (none,) = _bar_series([BLUE], [np.empty((0, 4))], 1, (10, 20))
    (lone,) = _bar_series([BLUE], [np.array([[30.0, 25, 40, 60]])], 1, (10, 20))

    assert none.width == 0
    assert none.points.shape == (0, 2)
    assert lone.points.tolist() == [[35, 60]]  # its end further from the x-axis


def test_finds_where_upright_lines_cross_outlines_in_parts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shapes = [np.array([[0.0, 0], [4, 0], [4, 2], [2, 3], [0, 2]])]
    xs = np.array([0.0, 1, 2, 3, 4])
    whole = _crossings(shapes, xs)

    monkeypatch.setattr(pdf_module, "_CROSSINGS", 1)

    for parts, once in zip(_crossings(shapes, xs), whole, strict=True):
        np.testing.assert_array_equal(parts, once)
    np.testing.assert_allclose(whole[0], [2, 2.5, 3, 2.5, 2])
    np.testing.assert_allclose(whole[1], 0)


def test_tells_rectangles_from_other_shapes() -> None:
    shown = (0.0, 0.0, 10.0, 10.0)

    assert _rectangle(np.array([[1.0, 1], [3, 1], [3, 4], [1, 4]]), shown)
    assert _rectangle(np.array([[1.0, 1], [3, 1], [1, 4]]), shown) is None
    assert _rectangle(np.array([[1.0, 1], [3, 1], [2, 4]]), shown) is None


def test_previews_an_area_by_the_bounds_of_its_points() -> None:
    edges = ErrorBars(
        np.array([[1.0, 5], [2, 6]]),
        np.array([[np.nan, 2], [np.nan, 3]]),
        np.array([[np.nan, 5], [np.nan, 6]]),
    )
    line = ErrorBars(
        np.array([[1.0, 1]]), np.full((1, 2), np.nan), np.full((1, 2), np.nan)
    )

    dots, none = _shape_dots([edges, line], (10, 0), 2)

    assert dots.tolist() == [[12, 4], [12, 10], [14, 6], [14, 12]]
    assert none.shape == (0, 2)


def test_reads_bars_from_svg_files(tmp_path: Path) -> None:
    path, _ = drawn(tmp_path, across, "svg")
    drawing = load_svg(path)
    calibration = read_pdf_axes(drawing).calibration

    (found,) = trace_pdf_bars(drawing, [BLUE], calibration.origin)

    np.testing.assert_allclose(
        calibration.to_data(found.points), np.column_stack([HEIGHTS, SITES]), atol=1e-5
    )


@pytest.mark.parametrize("suffix", ["pdf", "svg"])
def test_reads_bars_and_areas_that_start_in_the_corner(
    tmp_path: Path, suffix: str
) -> None:
    def cornered(axes: PlotAxes) -> None:
        axes.bar(SITES, HEIGHTS)
        axes.stackplot(X / 2, 0.2 * Y, color="C1")
        axes.set(xlim=(0.6, 5), ylim=(0, 8))  # the first bar's left edge, and 0

    path, _ = drawn(tmp_path, cornered, suffix)
    output = ["-o", str(tmp_path / "out.csv")]

    assert main([str(path), "-c", "1f77b4:bars", "-c", "ff7f0e:area", *output]) == 0

    shapes, layer = read(tmp_path / "out.csv").values()
    np.testing.assert_allclose(column(shapes, "y"), HEIGHTS, atol=1e-5)
    x = column(layer, "x")
    np.testing.assert_allclose(
        column(layer, "y"), np.interp(x, X / 2, 0.2 * Y), atol=1e-5
    )
