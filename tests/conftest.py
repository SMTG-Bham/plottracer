"""Fixtures shared by the tests."""

import os
import sys
from collections.abc import Iterator

import cv2
import pytest

from plottracer.axes import _engine
from plottracer.pdf import _pdfium


def pytest_configure() -> None:
    """Give each pytest-xdist worker its own share of the processors.

    OCR and OpenCV each start a thread for every processor the process may
    use, so without this each of n workers runs n times too many threads,
    which fight over the processors and slow the tests down.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER", "")
    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    if not worker.startswith("gw") or not hasattr(os, "sched_setaffinity"):
        return
    processors = sorted(os.sched_getaffinity(0))
    share = processors[int(worker[2:]) % workers :: workers] or processors
    os.sched_setaffinity(0, share)
    cv2.setNumThreads(len(share))


@pytest.fixture
def without_ocr(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Make the OCR engine of the ocr extra impossible to import."""
    monkeypatch.setitem(sys.modules, "rapidocr", None)
    _engine.cache_clear()
    yield
    _engine.cache_clear()


@pytest.fixture
def without_pdf(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Make the PDF library of the pdf extra impossible to import."""
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    _pdfium.cache_clear()
    yield
    _pdfium.cache_clear()
