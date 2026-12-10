"""Map image pixels to data coordinates."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
import numpy.typing as npt

type Point = tuple[float, float]
type Tick = tuple[float, float]
"""A labelled tick: its pixel position along the axis, and its value."""

MIN_POINTS = 3
_LINEAR = 1 / (1 - 1 / 10)  # matplotlib's linscale of 1 in base 10, as a factor
MISFIT = 0.05
"""The largest distance of a reference point from the fitted axis, as a share
of the points' span along it, beyond which the points are refused."""


@dataclass(frozen=True, slots=True)
class Calibration:
    """Maps from pixel to data coordinates along each axis.

    Each axis maps linearly from pixels to data, or, if it is logarithmic, to
    the base-10 logarithm of the data, or, if it is symmetric logarithmic
    (symlog), to the data as ``to_symlog`` scales it. Pixel coordinates are
    measured from the bottom-left corner of the image, with x increasing to
    the right and y increasing upwards, so the centre of the bottom-left
    pixel is at (0.5, 0.5).

    Attributes:
        x_scale: Data units per pixel along the x-axis, or decades per pixel
            if it is logarithmic.
        x_offset: Data x-coordinate of pixel column zero, or its logarithm.
        y_scale: Data units per pixel along the y-axis, or decades per pixel
            if it is logarithmic.
        y_offset: Data y-coordinate of pixel row zero, or its logarithm.
        origin: Pixel position where the axes cross.
        x_log: Whether the x-axis is logarithmic.
        y_log: Whether the y-axis is logarithmic.
        symlog: The linear threshold of the x- and y-axis if it is symmetric
            logarithmic, or None.
    """

    x_scale: float
    x_offset: float
    y_scale: float
    y_offset: float
    origin: Point
    x_log: bool = False
    y_log: bool = False
    symlog: tuple[float | None, float | None] = (None, None)

    @classmethod
    def from_points(
        cls,
        data: Sequence[Point],
        pixels: Sequence[Point],
        *,
        x_log: bool = False,
        y_log: bool = False,
        symlog: tuple[float | None, float | None] = (None, None),
    ) -> Self:
        """Fit a calibration to known points.

        Args:
            data: Data coordinates of at least three reference points, such as
                the origin and a labelled tick on each axis.
            pixels: Pixel coordinates of the same points, in the same order.
            x_log: Whether the x-axis is logarithmic.
            y_log: Whether the y-axis is logarithmic.
            symlog: The linear threshold of each axis that is symmetric
                logarithmic, or None.

        Returns:
            The least-squares calibration through the points, whose origin is
            the leftmost and lowest of them.

        Raises:
            ValueError: If the points do not determine both axes, are not
                positive on a logarithmic axis, or disagree: if one lies
                further from the line fitted along an axis than ``MISFIT``
                of the points' span along it, as a mistyped location does.
        """
        if len(data) != len(pixels):
            msg = f"got {len(data)} data points but {len(pixels)} pixel locations"
            raise ValueError(msg)
        if len(data) < MIN_POINTS:
            msg = f"need at least {MIN_POINTS} points to calibrate, got {len(data)}"
            raise ValueError(msg)

        data_xy = np.asarray(data, dtype=np.float64)
        pixel_xy = np.asarray(pixels, dtype=np.float64)
        scaled = data_xy.copy()
        for axis, threshold in enumerate(symlog):
            if threshold is not None:
                scaled[:, axis] = to_symlog(scaled[:, axis], threshold)
        x_scale, x_offset = _fit_axis(
            pixel_xy[:, 0], scaled[:, 0], "x", "points", log=x_log
        )
        y_scale, y_offset = _fit_axis(
            pixel_xy[:, 1], scaled[:, 1], "y", "points", log=y_log
        )
        for axis, fit, log in (
            (0, (x_scale, x_offset), x_log),
            (1, (y_scale, y_offset), y_log),
        ):
            values = np.log10(data_xy[:, axis]) if log else scaled[:, axis]
            _check_agreement(data_xy, values, pixel_xy, axis, fit)
        origin = (float(pixel_xy[:, 0].min()), float(pixel_xy[:, 1].min()))
        return cls(x_scale, x_offset, y_scale, y_offset, origin, x_log, y_log, symlog)

    @classmethod
    def from_ticks(
        cls,
        x_ticks: Sequence[Tick],
        y_ticks: Sequence[Tick],
        origin: Point,
        *,
        x_log: bool = False,
        y_log: bool = False,
    ) -> Self:
        """Fit a calibration to the labelled ticks on each axis.

        Args:
            x_ticks: The pixel x-coordinate and value of each x-axis tick.
            y_ticks: The pixel y-coordinate and value of each y-axis tick.
            origin: Pixel position where the axes cross.
            x_log: Whether the x-axis is logarithmic.
            y_log: Whether the y-axis is logarithmic.

        Returns:
            The least-squares calibration through the ticks.

        Raises:
            ValueError: If the ticks on an axis do not span it, or are not
                positive on a logarithmic axis.
        """
        x_pixels, x_values = np.asarray(x_ticks, dtype=np.float64).reshape(-1, 2).T
        y_pixels, y_values = np.asarray(y_ticks, dtype=np.float64).reshape(-1, 2).T
        x_scale, x_offset = _fit_axis(x_pixels, x_values, "x", "ticks", log=x_log)
        y_scale, y_offset = _fit_axis(y_pixels, y_values, "y", "ticks", log=y_log)
        return cls(x_scale, x_offset, y_scale, y_offset, origin, x_log, y_log)

    def to_data(self, pixels: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Convert pixel coordinates to data coordinates.

        Args:
            pixels: An ``(n, 2)`` array of pixel ``(x, y)`` coordinates.

        Returns:
            An ``(n, 2)`` array of data ``(x, y)`` coordinates.
        """
        xy = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        scale = np.array([self.x_scale, self.y_scale], dtype=np.float64)
        offset = np.array([self.x_offset, self.y_offset], dtype=np.float64)
        data = xy * scale + offset
        log = np.array([self.x_log, self.y_log])
        data[:, log] = 10.0 ** data[:, log]
        for axis, threshold in enumerate(self.symlog):
            if threshold is not None:
                data[:, axis] = from_symlog(data[:, axis], threshold)
        return data


def to_symlog(values: npt.ArrayLike, threshold: float) -> npt.NDArray[np.float64]:
    """Return values as a symmetric logarithmic (symlog) axis places them.

    That is as matplotlib's ``symlog`` scale places them, in base 10 with a
    ``linscale`` of 1: in proportion within ``threshold`` of 0, and by the
    base-10 logarithm of their size beyond it, a decade a ``threshold`` wide,
    with the same sign.
    """
    values = np.asarray(values, dtype=np.float64)
    size = np.abs(values)
    with np.errstate(divide="ignore"):
        beyond = threshold * (
            _LINEAR + np.log10(np.maximum(size, threshold) / threshold)
        )
    return np.where(size <= threshold, values * _LINEAR, np.sign(values) * beyond)


def from_symlog(scaled: npt.ArrayLike, threshold: float) -> npt.NDArray[np.float64]:
    """Return the values that ``to_symlog`` places as given, its inverse."""
    scaled = np.asarray(scaled, dtype=np.float64)
    size = np.abs(scaled)
    linear = threshold * _LINEAR
    beyond = threshold * 10.0 ** (np.maximum(size, linear) / threshold - _LINEAR)
    return np.where(size <= linear, scaled / _LINEAR, np.sign(scaled) * beyond)


def _fit_axis(
    pixels: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    name: str,
    kind: str,
    *,
    log: bool,
) -> tuple[float, float]:
    """Fit ``values = scale * pixels + offset`` for one axis, from points or ticks.

    On a logarithmic axis, the base-10 logarithms of the values are fitted.
    """
    if log:
        if np.any(values <= 0):
            msg = f"the {kind} on the logarithmic {name}-axis must be positive"
            raise ValueError(msg)
        values = np.log10(values)
    if len(pixels) == 0 or np.ptp(pixels) == 0 or np.ptp(values) == 0:
        msg = f"the {kind} must span the {name}-axis in both data and pixels"
        raise ValueError(msg)
    offset, scale = np.polynomial.polynomial.polyfit(pixels, values, 1)
    return float(scale), float(offset)


def _check_agreement(
    data: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    pixels: npt.NDArray[np.float64],
    axis: int,
    fit: tuple[float, float],
) -> None:
    """Refuse reference points that lie too far from the axis fitted to them.

    ``fit`` is the axis's scale and offset, as ``_fit_axis`` gives them, and
    ``values`` the points' values along it as it fits them, such as their
    logarithms on a logarithmic axis.

    Raises:
        ValueError: Naming the point furthest off, and by how far, in the
            units of the pixel positions.
    """
    scale, offset = fit
    along = pixels[:, axis]
    with np.errstate(divide="ignore", invalid="ignore"):
        misfit = np.nan_to_num(
            np.abs(values - (scale * along + offset)) / abs(scale), nan=np.inf
        )
    worst = int(np.argmax(misfit))
    if misfit[worst] <= MISFIT * np.ptp(along):
        return
    x, y = data[worst]
    msg = (
        f"the reference points disagree along the {'xy'[axis]}-axis: the point "
        f"{x:g},{y:g} lies {misfit[worst]:.3g} from the line fitted through "
        "them; check its location"
    )
    raise ValueError(msg)
