"""Recover data from images of plots."""

from importlib.metadata import version

from .axes import Axes, read_axes
from .calibration import Calibration, Point, Tick
from .classification import classify
from .digitize import (
    FILLED,
    STYLES,
    Colour,
    Image,
    MarkerSeries,
    Series,
    Style,
    find_area_colours,
    find_colours,
    find_error_bars,
    find_marker_error_bars,
    find_marker_series,
    find_markers,
    find_series,
    load_image,
    remove_grid,
    trace_areas,
    trace_bars,
    trace_curve,
    trace_curves,
    trace_series,
)
from .errorbars import ErrorBars
from .level import Levelling, find_skew, level_image
from .panels import Panel, read_panels
from .pdf import (
    Box,
    Drawing,
    find_pdf_area_colours,
    find_pdf_colours,
    find_pdf_error_bars,
    find_pdf_markers,
    find_pdf_series,
    load_pdf,
    read_pdf_axes,
    remove_pdf_grid,
    render_pdf,
    trace_pdf_areas,
    trace_pdf_bars,
    trace_pdf_curves,
    trace_pdf_series,
)
from .plot_objects import PlotObject
from .postscript import load_postscript
from .svg import load_svg, render_svg

__version__ = version("plottracer")

__all__ = [
    "FILLED",
    "STYLES",
    "Axes",
    "Box",
    "Calibration",
    "Colour",
    "Drawing",
    "ErrorBars",
    "Image",
    "Levelling",
    "MarkerSeries",
    "Panel",
    "PlotObject",
    "Point",
    "Series",
    "Style",
    "Tick",
    "__version__",
    "classify",
    "find_area_colours",
    "find_colours",
    "find_error_bars",
    "find_marker_error_bars",
    "find_marker_series",
    "find_markers",
    "find_pdf_area_colours",
    "find_pdf_colours",
    "find_pdf_error_bars",
    "find_pdf_markers",
    "find_pdf_series",
    "find_series",
    "find_skew",
    "level_image",
    "load_image",
    "load_pdf",
    "load_postscript",
    "load_svg",
    "read_axes",
    "read_panels",
    "read_pdf_axes",
    "remove_grid",
    "remove_pdf_grid",
    "render_pdf",
    "render_svg",
    "trace_areas",
    "trace_bars",
    "trace_curve",
    "trace_curves",
    "trace_pdf_areas",
    "trace_pdf_bars",
    "trace_pdf_curves",
    "trace_pdf_series",
    "trace_series",
]
