"""Record the inputs, fitted axes and series used for a digitization."""

import hashlib
import json
import math
import platform
import shlex
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__, legends
from .axes import Axes
from .calibration import Calibration, Point, Tick, to_symlog
from .dates import Day
from .digitize import Colour, Image


@dataclass
class AxisRecord:
    """The observed ticks as (value, position) pairs and their largest fit residual.

    ``offset`` is the offset printed beside the axis, such as +1e3, which the
    tick values include, or 0; and ``symlog`` the linear threshold of a
    symmetric logarithmic axis, or None.
    """

    title: str | None
    log: bool
    ticks: list[tuple[float, float]]
    residual_px: float
    offset: float = 0.0
    symlog: float | None = None


@dataclass
class SeriesRecord:
    """The chosen series and the number of rows written for it.

    ``right`` is whether it is plotted against a second y-axis, on the right.
    """

    number: int
    colour: str | None
    style: str | None
    width: float | None
    selector: str | None
    points: int
    right: bool = False


@dataclass
class Region:
    """Crop and painted panel label in levelled image array coordinates."""

    crop: tuple[int, int, int, int] | None = None
    label: tuple[int, int, int, int] | None = None
    fill: tuple[int, int, int] | None = None
    annotations: list[tuple[float, float, float, float]] = field(default_factory=list)
    legend: list[legends.Entry] = field(default_factory=list)

    @classmethod
    def from_image(cls, image: Image, part: Image, offset: Point) -> Region:
        """Keep the crop and any label rectangle painted before tracing."""
        height, width = part.shape[:2]
        left = int(offset[0])
        top = image.shape[0] - int(offset[1]) - height
        crop = (left, top, left + width, top + height)
        region = cls(crop if image.shape != part.shape else None)
        original = image[top : top + height, left : left + width]
        rows, cols = np.nonzero(np.any(original != part, axis=2))
        if len(rows):
            region.label = (
                int(cols.min()),
                int(rows.min()),
                int(cols.max() + 1),
                int(rows.max() + 1),
            )
            r, g, b = part[rows[0], cols[0]]
            region.fill = int(r), int(g), int(b)
        return region

    def apply(self, image: Image) -> Image:
        """Prepare the same image for tracing without running OCR."""
        if self.crop:
            left, top, right, bottom = self.crop
            image = image[top:bottom, left:right]
        if self.label and self.fill:
            left, top, right, bottom = self.label
            image = image.copy()
            image[top:bottom, left:right] = self.fill
        return image


@dataclass
class PlotRecord:
    """Fitted axes and the series selected for one plot."""

    panel: str | None
    origin: Point
    calibration: dict[str, object]
    series: list[SeriesRecord]
    offset: Point


@dataclass
class InputRecord:
    """Decisions and diagnostics for one input, including unsuccessful inputs."""

    path: str
    kind: str
    page: int | None = None
    box: tuple[float, float, float, float] | None = None
    sha256: str | None = None
    level_degrees: float | None = None
    points: list[Point] = field(default_factory=list)
    locations: list[Point] = field(default_factory=list)
    points2: list[Point] = field(default_factory=list)
    locations2: list[Point] = field(default_factory=list)
    markers: list[Point] = field(default_factory=list)
    dates: bool = False
    plot_count: int = 1
    region: Region = field(default_factory=Region)
    plots: list[PlotRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    reproduce: str | None = None


def digest(path: Path) -> str:
    """Return the SHA-256 of the original file."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _axis(
    ticks: Sequence[Tick], title: str | None, log: bool, scale: float, offset: float
) -> AxisRecord:
    residual = max(
        abs((math.log10(value) if log else value) - (pixel * scale + offset))
        for pixel, value in ticks
    )
    return AxisRecord(
        title, log, [(value, pixel) for pixel, value in ticks], residual / abs(scale)
    )


def _fitted_axis(
    ticks: Sequence[Tick], title: str | None, calibration: Calibration, index: int
) -> AxisRecord:
    """Describe the x-axis, ``index`` 0, or the y-axis, 1, of a calibration."""
    log = (calibration.x_log, calibration.y_log)[index]
    fit = (
        (calibration.x_scale, calibration.x_offset),
        (calibration.y_scale, calibration.y_offset),
    )[index]
    if (threshold := calibration.symlog[index]) is not None:
        return _symlog_axis(ticks, title, threshold, fit)
    return _axis(ticks, title, log, *fit)


def _symlog_axis(
    ticks: Sequence[Tick], title: str | None, threshold: float, fit: tuple[float, float]
) -> AxisRecord:
    """Describe a symmetric logarithmic axis, ``fit`` its scale and offset."""
    scaled = _scaled(ticks, threshold)
    record = _axis(scaled, title, log=False, scale=fit[0], offset=fit[1])
    record.ticks = [(value, pixel) for pixel, value in ticks]
    record.symlog = threshold
    return record


def calibration_record(
    calibration: Calibration,
    axes: Axes | None,
    pixels: Sequence[Point],
    points: Sequence[Point],
    source: str,
) -> dict[str, object]:
    """Describe each fitted axis from the measurements used to fit it.

    A second y-axis, on the right, of the axes read is described too, as
    ``y2_record`` describes it, and the colour that marks each y-axis, if
    any, and the names of the categories along x, if any.
    """
    if axes:
        xs, ys = list(axes.x_ticks), list(axes.y_ticks)
        titles = axes.x_title, axes.y_title
        offsets = axes.x_offset, axes.y_offset
    else:
        xs = [(p[0], d[0]) for p, d in zip(pixels, points, strict=True)]
        ys = [(p[1], d[1]) for p, d in zip(pixels, points, strict=True)]
        titles = None, None
        offsets = 0.0, 0.0
    record_x = replace(_fitted_axis(xs, titles[0], calibration, 0), offset=offsets[0])
    record: dict[str, object] = {
        "source": source,
        "x": asdict(record_x),
        "y": _coloured(
            asdict(
                replace(_fitted_axis(ys, titles[1], calibration, 1), offset=offsets[1])
            ),
            axes.y_colour if axes else None,
        ),
    }
    if axes and axes.x_categories:
        record["x"] = {**asdict(record_x), "categories": list(axes.x_categories)}
    if axes and axes.right:
        record["y2"] = y2_record(axes.right)
    return record


def y2_record(axes: Axes) -> dict[str, object]:
    """Describe a second y-axis, on the right, of a plot, from its ticks.

    ``axes`` are its own, whose y-axis it is, and whose origin's x is where
    its line lies, which the record gives as ``line``, with its colour, if
    any.
    """
    fit = axes.calibration
    axis = _axis(axes.y_ticks, axes.y_title, fit.y_log, fit.y_scale, fit.y_offset)
    record = asdict(replace(axis, offset=axes.y_offset)) | {"line": fit.origin[0]}
    return _coloured(record, axes.y_colour)


def _coloured(record: dict[str, object], colour: Colour | None) -> dict[str, object]:
    """Return an axis's record with its colour, if it has one."""
    return record if colour is None else record | {"colour": list(colour)}


def _scaled(ticks: Sequence[Tick], threshold: float | None) -> tuple[Tick, ...]:
    """Return ticks with their values as a symlog axis scales them, if it is one."""
    if threshold is None:
        return tuple(ticks)
    return tuple((pixel, float(to_symlog(value, threshold))) for pixel, value in ticks)


def recorded_dates(path: Path) -> bool:
    """Return whether a record's reference points gave x as dates.

    A record that cannot be read gives False, and ``recorded_axes`` says why.
    """
    try:
        inputs = json.loads(path.read_text())["inputs"]
        return any(entry.get("dates", False) for entry in inputs)
    except OSError, ValueError, KeyError, TypeError, AttributeError:
        return False


def recorded_axes(
    path: Path,
    image: Path,
    page: int | None = None,
    box: Sequence[float] | None = None,
) -> tuple[Axes, Region]:
    """Read the measured ticks for the matching single-plot input.

    The input must have been read from the same ``page`` and ``box`` of a
    document, if any, so that another page or box of the same file is
    refused rather than read with the wrong axes.
    """
    document = json.loads(path.read_text())
    fingerprint = digest(image)
    try:
        entries = [
            entry
            for entry in document["inputs"]
            if entry["sha256"] == fingerprint
            and entry["plot_count"] == 1
            and len(entry["plots"]) == 1
            and entry["plots"][0]["panel"] is None
        ]
        _check_place(path, entries, page, box)
        entry = entries[0]
        plot = entry["plots"][0]
        x, y = (plot["calibration"][axis] for axis in ("x", "y"))
        xs, ys = (
            tuple((float(pixel), float(value)) for value, pixel in axis["ticks"])
            for axis in (x, y)
        )
        ox, oy = plot["origin"]
        thresholds = (x.get("symlog"), y.get("symlog"))
        scaled_x, scaled_y = (
            _scaled(ticks, threshold)
            for ticks, threshold in zip((xs, ys), thresholds, strict=True)
        )
        fit = replace(
            Calibration.from_ticks(
                scaled_x,
                scaled_y,
                (float(ox), float(oy)),
                x_log=x["log"],
                y_log=y["log"],
            ),
            symlog=thresholds,
        )
        region = Region(**entry["region"])
        region.legend = [
            legends.Entry(
                row["name"],
                tuple(row["colour"]),
                tuple(row["key"]),
                tuple(row["box"]),
                row["width"],
                row["height"],
                row.get("broken"),
            )
            for row in entry["region"].get("legend", [])
        ]
        offsets = [float(axis.get("offset", 0.0)) for axis in (x, y)]
        right = None
        if y2 := plot["calibration"].get("y2"):
            ticks = tuple((float(pixel), float(value)) for value, pixel in y2["ticks"])
            line = (float(y2["line"]), float(oy))
            right = Axes(
                Calibration.from_ticks(
                    xs, ticks, line, x_log=x["log"], y_log=y2["log"]
                ),
                xs,
                ticks,
                x["title"],
                y2["title"],
                offsets[0],
                float(y2.get("offset", 0.0)),
                y_colour=_colour(y2),
            )
        axes = Axes(
            fit,
            xs,
            ys,
            x["title"],
            y["title"],
            offsets[0],
            offsets[1],
            right=right,
            y_colour=_colour(y),
            x_categories=tuple(map(str, x.get("categories", ()))),
        )
        return axes, region
    except _PlaceError:
        raise
    except (KeyError, TypeError, IndexError, ValueError) as error:
        msg = f"{path} has no valid single-plot calibration for {image}"
        raise ValueError(msg) from error


class _PlaceError(ValueError):
    """The recorded axes were read from another page or box of the file."""


def _check_place(
    path: Path,
    entries: list[dict[str, Any]],
    page: int | None,
    box: Sequence[float] | None,
) -> None:
    """Keep only the entries read from ``page`` and ``box``, or refuse.

    Raises:
        _PlaceError: If there are entries, but none of them is from that page
            and box. The message names the page or box that differs.
    """
    if not entries:
        return

    def same_box(entry: dict[str, Any]) -> bool:
        recorded = entry.get("box")
        if recorded is None or box is None:
            return recorded is None and box is None
        return len(recorded) == len(box) and all(
            math.isclose(a, b, abs_tol=1e-6) for a, b in zip(recorded, box, strict=True)
        )

    matching = [e for e in entries if e.get("page") == page and same_box(e)]
    if matching:
        entries[:] = matching
        return
    entry = entries[0]
    if entry.get("page") != page:
        msg = f"{path} records page {entry.get('page')}, not page {page}"
    else:
        recorded = ",".join(f"{edge:g}" for edge in entry.get("box") or ())
        given = ",".join(f"{edge:g}" for edge in box or ())
        msg = f"{path} records the box {recorded}, not {given}"
    raise _PlaceError(msg)


def _colour(axis: dict[str, Any]) -> Colour | None:
    """Return the colour recorded for an axis, if any."""
    colour = axis.get("colour")
    if colour is None:
        return None
    red, green, blue = (int(level) for level in colour)
    return red, green, blue


def reproduce(
    record: InputRecord,
    sidecar: Path,
    extra: Sequence[str],
) -> str:
    """Build a shell-quoted command using the original positions and selected series."""
    args = ["plottracer", record.path]
    if record.points and not (record.region.annotations or record.region.legend):
        for flag, pairs in (
            ("-p", record.points),
            ("-l", record.locations),
            ("-p2", record.points2),
            ("-l2", record.locations2),
        ):
            for x, y in pairs:
                across = x.iso() if isinstance(x, Day) else repr(float(x))
                args.extend((flag, f"{across},{float(y)!r}"))
    else:
        args.extend(("--axes-from", str(sidecar)))
        # The recorded axes say which are logarithmic, and --log needs -p, as
        # --symlog does.
        kept = list(extra)
        for option in ("--log", "--symlog"):
            while option in kept:
                index = kept.index(option)
                del kept[index : index + 2]
        extra = [arg for arg in kept if arg != "--log-y2"]
    args.extend(extra)
    if record.level_degrees is not None:
        args.extend(("--level", repr(record.level_degrees)))
    if record.page is not None:
        args.extend(("--page", str(record.page)))
    if record.box is not None:
        args.extend(("--box", ",".join(map(str, record.box))))
    return shlex.join(args + _picks(record))


def _picks(record: InputRecord) -> list[str]:
    """Return the options that pick the series of a plot, and those on the right.

    Each series is picked by its -c option, or its -m key, and one plotted
    against a second y-axis, on the right, by a --y2 option too.
    """
    args: list[str] = []
    right: list[str] = []
    for series in record.plots[0].series:
        if series.selector:
            selector = series.selector
            if series.width is not None and ":" not in selector:
                selector = f"{selector}:{series.style}"
            args.extend(("-c", selector))
            right += ["--y2", selector] * series.right
    # Series found by -m keys are in the keys' order; others have no keys.
    sides = [series.right for series in record.plots[0].series]
    for (x, y), side in zip(record.markers, sides, strict=False):
        args.extend(("-m", f"{float(x)!r},{float(y)!r}"))
        right += ["--y2", f"{x:g},{y:g}"] * side
    return args + right


def save(path: Path, argv: Sequence[str], inputs: Sequence[InputRecord]) -> None:
    """Write a JSON record of the run, including installed optional dependencies."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in ("numpy", "opencv-python", "rapidocr", "pypdfium2"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    entries = [asdict(entry) for entry in inputs]
    for entry in entries:
        if entry["reproduce"] is None:
            del entry["reproduce"]
    result = {
        "plottracer": __version__,
        "created_utc": datetime.now(UTC).isoformat(),
        "argv": list(argv),
        "versions": versions,
        "inputs": entries,
    }
    if len(inputs) == 1 and inputs[0].reproduce:
        result["reproduce"] = inputs[0].reproduce
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
