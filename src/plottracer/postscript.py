"""Read vector plots from PostScript, EPS and Adobe Illustrator artwork."""

import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
import warnings
from pathlib import Path

from .pdf import Box, Drawing, _load_pdf, load_pdf

_DOS_EPS = b"\xc5\xd0\xd3\xc6"
_AI_HINT = 'save the artwork in Illustrator with "Create PDF Compatible File" enabled'
_TIMEOUT = 60  # seconds per conversion
# A Type 3 font's encoding as matplotlib writes it, its glyphs numbered from 0
_TYPE3_ENCODING = re.compile(rb"(/FontType 3 def\s*)/Encoding \[([^\]]*)\] def")
# The glyph names of PostScript's ISOLatin1Encoding
_LATIN1 = frozenset(
    """space exclam quotedbl numbersign dollar percent ampersand quoteright
    parenleft parenright asterisk plus comma minus period slash zero one
    two three four five six seven eight nine colon semicolon less equal
    greater question at A B C D E F G H I J K L M N O P Q R S T U V W X Y
    Z bracketleft backslash bracketright asciicircum underscore quoteleft
    a b c d e f g h i j k l m n o p q r s t u v w x y z braceleft bar
    braceright asciitilde dotlessi grave acute circumflex tilde macron
    breve dotaccent dieresis ring cedilla hungarumlaut ogonek caron
    exclamdown cent sterling currency yen brokenbar section copyright
    ordfeminine guillemotleft logicalnot hyphen registered degree
    plusminus twosuperior threesuperior mu paragraph periodcentered
    onesuperior ordmasculine guillemotright onequarter onehalf
    threequarters questiondown Agrave Aacute Acircumflex Atilde Adieresis
    Aring AE Ccedilla Egrave Eacute Ecircumflex Edieresis Igrave Iacute
    Icircumflex Idieresis Eth Ntilde Ograve Oacute Ocircumflex Otilde
    Odieresis multiply Oslash Ugrave Uacute Ucircumflex Udieresis Yacute
    Thorn germandbls agrave aacute acircumflex atilde adieresis aring ae
    ccedilla egrave eacute ecircumflex edieresis igrave iacute icircumflex
    idieresis eth ntilde ograve oacute ocircumflex otilde odieresis divide
    oslash ugrave uacute ucircumflex udieresis yacute thorn ydieresis""".split()  # noqa: SIM905
)
_SPARE = (*range(128, 144), *range(32), 127)  # codes ISOLatin1Encoding leaves out
# Glyphs matplotlib names for ASCII characters, their codes, and the glyphs
# that ISOLatin1Encoding has at those codes
_ASCII = {"hyphen": (0x2D, "minus"), "quotesingle": (0x27, "quoteright")}


def load_postscript(
    path: str | os.PathLike[str],
    page: int = 1,
    box: Box | None = None,
    *,
    figure: str | None = None,
) -> Drawing:
    """Read a PostScript, EPS or Illustrator drawing, in points like a PDF.

    PDF-compatible Illustrator files need only the pdf extra. For PostScript,
    including self-contained legacy Illustrator artwork, Ghostscript must be
    on PATH. It writes a vector PDF for the same page and figure selection
    as ``load_pdf``. EPS coordinates start at the cropped bounding box.
    """
    source = Path(path)
    if source.suffix.lower() == ".ai":
        with source.open("rb") as stream:
            header = stream.read(1024).lstrip(b" \t\r\n\x04")
        if not header.startswith((b"%!", _DOS_EPS)):
            if b"%PDF-" not in header:
                raise ValueError(
                    f"cannot read Illustrator artwork {source!s}: {_AI_HINT}"
                )
            drawing = load_pdf(path, page, box, figure=figure)
            text = "".join(line.plain.casefold() for line in drawing.texts)
            if "illustrator" in text and "savedwithoutpdfcontent" in text:
                raise ValueError(
                    f"Illustrator file contains no PDF artwork: {_AI_HINT}"
                )
            return drawing

    pdf = _convert(source)
    drawing = _load_pdf(os.fspath(path), page, box, figure, pdf)
    unread = [text.text for text in drawing.texts if not _readable(text.text)]
    if unread:
        shown = ", ".join(
            repr("".join(c if _readable(c) else "?" for c in text)) for text in unread
        )
        warnings.warn(
            f"some text in {source!s} is in a font whose characters cannot all "
            f"be read, as the ? in {shown}; save it with matplotlib's "
            "ps.fonttype = 42, or as a PDF",
            stacklevel=2,
        )
    return drawing


def _readable(text: str) -> bool:
    """Return whether text has no control characters, as unreadable glyphs give."""
    return all(unicodedata.category(c) != "Cc" for c in text)


def _reencoded(postscript: bytes) -> bytes:
    """Return PostScript with matplotlib's Type 3 fonts encoded as Latin-1.

    matplotlib numbers the glyphs of a Type 3 font from 0 in the order it
    uses them, but Ghostscript writes a ToUnicode map for their usual codes,
    so the text read from its PDF has control characters for digits. Each
    such font is encoded as ISOLatin1Encoding instead, with the hyphen and
    the straight quote at their ASCII codes, ``_ASCII``, unless the minus
    or the right quote that ISOLatin1Encoding has there are in the font
    too, and with its glyphs that have no code at codes that it leaves out.
    matplotlib draws each glyph by name, so the drawing is the same. A font
    with more glyphs without codes than free codes is left as it is.
    """

    def latin1(match: re.Match[bytes]) -> bytes:
        found = re.findall(rb"/([^\s/\[\]]+)", match[2])
        names = list(dict.fromkeys(name.decode("latin-1") for name in found))
        spare = iter(_SPARE)
        puts = []
        for name in names:
            code, usual = _ASCII.get(name, (None, ""))
            if code is None or usual in names:
                if name in _LATIN1:
                    continue
                code = next(spare, None)
                if code is None:
                    return match[0]
            puts.append(f" dup {code} /{name} put")
        encoding = "/Encoding ISOLatin1Encoding 256 array copy" + "".join(puts)
        return match[1] + encoding.encode("latin-1") + b" def"

    return _TYPE3_ENCODING.sub(latin1, postscript)


def _convert(source: Path) -> bytes:
    """Convert with pdfwrite and keep the source name out of the interpreter."""
    gs = shutil.which("gs") or shutil.which("gswin64c") or shutil.which("gswin32c")
    if gs is None:
        msg = "reading PostScript artwork needs Ghostscript; install gs on PATH"
        raise ValueError(msg)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        # Ghostscript has its own filename and option syntax. Give it fixed
        # names in a private directory, even for inputs named like options.
        (root / "input.ps").write_bytes(_reencoded(source.read_bytes()))
        try:
            subprocess.run(  # noqa: S603
                [
                    gs,
                    "-q",
                    "-dSAFER",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-sDEVICE=pdfwrite",
                    "-dAutoRotatePages=/None",
                    "-dEPSCrop",
                    "-sOutputFile=output.pdf",
                    "-f",
                    "input.ps",
                ],
                cwd=root,
                # -dSAFER lets PostScript use the temporary directory, which
                # is all of /tmp unless TMPDIR says otherwise: keep it here.
                env={
                    **os.environ,
                    "TMPDIR": directory,
                    "TEMP": directory,
                    "TMP": directory,
                },
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=_TIMEOUT,
                check=True,
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"Ghostscript timed out reading {source!s}") from error
        except subprocess.CalledProcessError as error:
            msg = f"Ghostscript could not convert {source!s} (exit {error.returncode})"
            if source.suffix.lower() == ".ai":
                msg += f"; {_AI_HINT}"
            raise ValueError(msg) from error
        return (root / "output.pdf").read_bytes()
