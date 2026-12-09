"""A window for clicking on points in an image."""

import os
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager

import cv2
import numpy as np

from .calibration import Point
from .digitize import Image

WINDOW = "plottracer"
_QUIT_KEYS = {ord("q"), 27}  # q and Escape


class NoDisplayError(ValueError):
    """There is no display to open a window on."""


def pick_points(image: Image, labels: Sequence[str]) -> list[Point]:
    """Ask the user to click on one point per label, in order.

    Args:
        image: The image to show.
        labels: A short description of each point, such as ``"0,0"``.

    Returns:
        The pixel coordinates of the centres of the pixels clicked on, measured
        from the bottom-left corner.

    Raises:
        KeyboardInterrupt: If the user presses q or Escape or closes the
            window first.
        NoDisplayError: If there is no display to open the window on. Without
            one, Qt would abort the process.
    """
    if not _has_display():
        msg = "no display to click reference points on"
        raise NoDisplayError(msg)
    height = image.shape[0]
    clicks: list[Point] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and y < height:  # not on the caption
            clicks.append((x + 0.5, height - y - 0.5))

    with _window(on_mouse):
        while len(clicks) < len(labels):
            label = labels[len(clicks)]
            left = len(labels) - len(clicks)
            caption = _caption(image, f"Click on {label} ({left} left)")
            cv2.imshow(WINDOW, cv2.cvtColor(caption, cv2.COLOR_RGB2BGR))
            if not _keep_open():
                raise KeyboardInterrupt
    return clicks


def _has_display() -> bool:
    """Report whether a window can be opened: always, except on X11 or Wayland."""
    if sys.platform in {"darwin", "win32"}:
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


@contextmanager
def _window(on_mouse: Callable[[int, int, int, int, object], None]) -> Iterator[None]:
    """Open the window with a mouse callback, and close it afterwards."""
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)
    try:
        yield
    finally:
        cv2.destroyWindow(WINDOW)


def _keep_open() -> bool:
    """Process window events and report whether the user wants to carry on."""
    key = cv2.waitKey(20) & 0xFF
    visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    return visible and key not in _QUIT_KEYS


def _caption(image: Image, text: str) -> Image:
    """Return the image with a line of text in a black band beneath it."""
    band = np.zeros((30, image.shape[1], 3), dtype=np.uint8)
    white = (255, 255, 255)
    cv2.putText(
        band, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, white, 1, cv2.LINE_AA
    )
    return np.vstack((image, band))
