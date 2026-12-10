"""Tests for mapping pixels to data coordinates."""

import numpy as np
import pytest
from matplotlib.scale import SymmetricalLogTransform

from plottracer import Calibration, Point, Tick
from plottracer.calibration import from_symlog, to_symlog


def test_calibration_maps_reference_points_exactly() -> None:
    data = [(0.0, 0.0), (10.0, 0.0), (0.0, 1.0)]
    pixels = [(80.0, 44.0), (576.0, 44.0), (80.0, 147.0)]
    calibration = Calibration.from_points(data, pixels)

    np.testing.assert_allclose(calibration.to_data(pixels), data, atol=1e-12)
    np.testing.assert_allclose(calibration.to_data((328, 95.5)), [[5.0, 0.5]])
    assert calibration.origin == (80.0, 44.0)


def test_calibration_fits_inexact_points_by_least_squares() -> None:
    data = [(0.0, 0.0), (10.0, 0.0), (0.0, 1.0)]
    pixels = [(80.0, 44.0), (576.0, 45.0), (81.0, 147.0)]
    calibration = Calibration.from_points(data, pixels)

    assert calibration.x_scale == pytest.approx(14865 / 736563)
    assert calibration.y_scale == pytest.approx(205 / 21014)
    assert calibration.origin == (80.0, 44.0)


def test_calibration_handles_reversed_axes() -> None:
    calibration = Calibration.from_points(
        [(0, 0), (10, 0), (0, 5)], [(100, 0), (0, 0), (100, 50)]
    )
    np.testing.assert_allclose(calibration.to_data([(50, 25)]), [[5.0, 2.5]])


def test_calibration_needs_matching_point_counts() -> None:
    with pytest.raises(ValueError, match="3 data points but 2 pixel locations"):
        Calibration.from_points([(0, 0), (1, 0), (0, 1)], [(0, 0), (1, 0)])


def test_calibration_needs_three_points() -> None:
    with pytest.raises(ValueError, match="at least 3 points"):
        Calibration.from_points([(0, 0), (1, 1)], [(0, 0), (1, 1)])


@pytest.mark.parametrize(
    ("data", "pixels", "axis"),
    [
        ([(0, 0), (0, 1), (0, 2)], [(0, 0), (1, 1), (2, 2)], "x"),
        ([(0, 0), (1, 1), (2, 2)], [(0, 5), (1, 5), (2, 5)], "y"),
    ],
)
def test_calibration_needs_points_spanning_each_axis(
    data: list[Point], pixels: list[Point], axis: str
) -> None:
    with pytest.raises(ValueError, match=f"span the {axis}-axis"):
        Calibration.from_points(data, pixels)


@pytest.mark.parametrize(
    ("data", "pixels", "message"),
    [
        # A mistyped location: 576,90 for 576,44.
        (
            [(0, 0), (10, 0), (0, 1)],
            [(80, 44), (576, 90), (80, 147)],
            "along the y-axis: the point 10,0 lies 29.6 from",
        ),
        # Points on one line, which cannot calibrate the x-axis.
        (
            [(0, 0), (1, 0), (0, 1)],
            [(100, 100), (200, 200), (300, 300)],
            "along the x-axis: the point 1,0 lies",
        ),
        # A repeated location.
        (
            [(0, 0), (1, 0), (0, 1)],
            [(100, 100), (100, 100), (300, 300)],
            "along the x-axis: the point 0,0 lies 200 from",
        ),
        # A logarithmic axis is fitted in decades.
        (
            [(1, 1), (10, 1), (1, 100)],
            [(0, 0), (100, 40), (0, 150)],
            "along the y-axis: the point 10,1 lies",
        ),
    ],
)
def test_calibration_refuses_points_that_disagree(
    data: list[Point], pixels: list[Point], message: str
) -> None:
    """A mistyped location is refused rather than distorting the curve (#89)."""
    log = data[0] == (1, 1)
    with pytest.raises(ValueError, match=message):
        Calibration.from_points(data, pixels, y_log=log)


def test_calibration_fits_ticks_on_each_axis() -> None:
    x_ticks = [(80.0, 0.0), (179.0, 2.0), (278.0, 4.0)]
    y_ticks = [(44.0, 0.0), (147.0, 1.0)]
    calibration = Calibration.from_ticks(x_ticks, y_ticks, origin=(70, 40))

    np.testing.assert_allclose(
        calibration.to_data([(80, 44), (278, 147)]), [(0, 0), (4, 1)], atol=1e-12
    )
    assert calibration.origin == (70, 40)


def test_calibration_maps_logarithmic_axes() -> None:
    data = [(1.0, 0.01), (1e4, 0.01), (1.0, 100.0)]
    pixels = [(80.0, 44.0), (576.0, 44.0), (80.0, 147.0)]
    calibration = Calibration.from_points(data, pixels, x_log=True, y_log=True)

    np.testing.assert_allclose(calibration.to_data(pixels), data)
    np.testing.assert_allclose(calibration.to_data((328, 95.5)), [[100.0, 1.0]])
    assert calibration.x_scale == pytest.approx(4 / 496)  # decades per pixel
    assert calibration.origin == (80.0, 44.0)


def test_calibration_maps_one_logarithmic_axis() -> None:
    x_ticks = [(80.0, 0.0), (576.0, 10.0)]
    y_ticks = [(44.0, 1.0), (95.5, 10.0), (147.0, 100.0)]
    calibration = Calibration.from_ticks(x_ticks, y_ticks, (80, 44), y_log=True)

    np.testing.assert_allclose(calibration.to_data([(328, 121.25)]), [[5.0, 10**1.5]])
    assert not calibration.x_log
    assert calibration.y_log


@pytest.mark.parametrize("axis", ["x", "y"])
def test_calibration_needs_positive_points_on_logarithmic_axes(axis: str) -> None:
    data = [(0, 0), (10, 0), (0, 1)]
    pixels = [(80, 44), (576, 44), (80, 147)]

    with pytest.raises(ValueError, match=f"on the logarithmic {axis}-axis must be"):
        Calibration.from_points(data, pixels, x_log=axis == "x", y_log=axis == "y")


@pytest.mark.parametrize(
    ("x_ticks", "y_ticks", "axis"),
    [
        ([], [(0, 0), (1, 1)], "x"),
        ([(0, 0), (1, 1)], [(5, 0), (5, 1)], "y"),
    ],
)
def test_calibration_needs_ticks_spanning_each_axis(
    x_ticks: list[Tick], y_ticks: list[Tick], axis: str
) -> None:
    with pytest.raises(ValueError, match=f"the ticks must span the {axis}-axis"):
        Calibration.from_ticks(x_ticks, y_ticks, origin=(0, 0))


@pytest.mark.parametrize("threshold", [1.0, 0.01, 5.0])
def test_symlog_places_values_as_matplotlib_does(threshold: float) -> None:
    """Linear within the threshold of 0, logarithmic beyond it (#104)."""
    values = np.array([-1000, -10, -1, -0.3, 0, 0.3, 1, 10, 1000.0])
    drawn = SymmetricalLogTransform(10, threshold, 1).transform(values)
    np.testing.assert_allclose(to_symlog(values, threshold), drawn)
    np.testing.assert_allclose(from_symlog(drawn, threshold), values)


def test_calibration_maps_points_on_a_symlog_axis() -> None:
    data = [(0.0, -10.0), (10.0, -10.0), (0.0, 10.0), (0.0, 0.0)]
    # Pixels as a symlog y-axis, linear within 1 of 0, places them.
    rows = 100 + 50 * SymmetricalLogTransform(10, 1, 1).transform([-10, -10, 10, 0])
    pixels = [(20 + 30 * x, row) for (x, _), row in zip(data, rows, strict=True)]
    fit = Calibration.from_points(data, pixels, symlog=(None, 1.0))
    np.testing.assert_allclose(fit.to_data(pixels), data, atol=1e-9)
    middle = fit.to_data([(20, 100 + 50 * 0.5 / 0.9)])  # halfway to 1
    np.testing.assert_allclose(middle, [(0, 0.5)], atol=1e-9)
