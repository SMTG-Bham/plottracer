"""Tests for Illustrator compatibility and PostScript conversion failures."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from matplotlib.figure import Figure

from plottracer.postscript import _glyph, _reencoded, _spare_glyphs, load_postscript


def test_illustrator_placeholder(tmp_path: Path) -> None:
    source = tmp_path / "no PDF artwork.ai"
    figure = Figure()
    figure.text(0.1, 0.7, "This is an Adobe Illustrator File that was")
    figure.text(0.1, 0.6, "saved without PDF Content.")
    figure.savefig(source, format="pdf")
    with pytest.raises(ValueError, match="Create PDF Compatible File"):
        load_postscript(source)


@pytest.mark.parametrize(
    ("suffix", "error", "diagnostic"),
    [
        (".eps", subprocess.TimeoutExpired("gs", 60), "timed out"),
        (".ps", subprocess.CalledProcessError(1, "gs"), "could not convert"),
        (".ai", subprocess.CalledProcessError(1, "gs"), "Create PDF Compatible File"),
    ],
)
def test_conversion_failure(
    tmp_path: Path, suffix: str, error: subprocess.SubprocessError, diagnostic: str
) -> None:
    source = tmp_path / f"@file with %d{suffix}"
    contents = b"%!PS-Adobe-3.0\n"
    source.write_bytes(contents)
    with (
        patch("plottracer.postscript.shutil.which", return_value="/usr/bin/gs"),
        patch("plottracer.postscript.subprocess.run", side_effect=error) as run,
        pytest.raises(ValueError, match=diagnostic),
    ):
        load_postscript(source)
    assert not run.call_args.kwargs["cwd"].exists()
    assert source.read_bytes() == contents


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        # The hyphen moves to its ASCII code, the straight quote too, and a
        # glyph without a Latin-1 code goes to a code Latin-1 leaves out.
        (
            b"/one /hyphen /quotesingle /alpha",
            b" dup 45 /hyphen put dup 39 /quotesingle put dup 128 /alpha put",
        ),
        # Not where the minus and the right quote of Latin-1 are needed.
        (
            b"/hyphen /minus /quotesingle /quoteright",
            b" dup 128 /quotesingle put",
        ),
    ],
)
def test_reencodes_matplotlibs_type3_fonts(names: bytes, expected: bytes) -> None:
    font = b"/FontType 3 def\n/Encoding [" + names + b"] def\n"
    assert _reencoded(font) == (
        b"/FontType 3 def\n/Encoding ISOLatin1Encoding 256 array copy"
        + expected
        + b" def\n"
    )


def test_leaves_type3_fonts_with_too_many_glyphs_to_encode() -> None:
    names = b" ".join(b"/uni%04X" % code for code in range(0x391, 0x391 + 50))
    font = b"/FontType 3 def\n/Encoding [" + names + b"] def\n"
    assert _reencoded(font) == font


@pytest.mark.parametrize(
    ("name", "char"),
    [
        ("uni0394", "\u0394"),
        ("u1D6FC", "\U0001d6fc"),
        ("endash", "\u2013"),
        ("Omega", "\u03a9"),
        ("alpha", "\u03b1"),
        ("circleplus", None),
        ("", None),
    ],
)
def test_names_the_characters_of_glyphs(name: str, char: str | None) -> None:
    """By code point, by the Adobe Glyph List, or as Greek letters."""
    assert _glyph(name) == char


def test_maps_spare_codes_to_the_glyphs_put_there() -> None:
    """Only where every font puts one known glyph there, and not at usual codes."""
    fonts = (
        b"/Encoding ISOLatin1Encoding 256 array copy dup 128 /endash put"
        b" dup 129 /bullet put dup 45 /hyphen put dup 130 /circleplus put def\n"
        b"/Encoding ISOLatin1Encoding 256 array copy dup 128 /emdash put"
        b" dup 129 /bullet put def"
    )
    assert _spare_glyphs(fonts) == {"\x81": "\u2022"}
