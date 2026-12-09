"""Read vector plots from PostScript, EPS and Adobe Illustrator artwork."""

import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
import warnings
from dataclasses import replace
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
# A glyph put at a code in a Type 3 font's encoding, as _reencoded puts them
_PUT = re.compile(rb" dup (\d+) /([^\s/\[\]]+) put")
# Characters of glyphs outside Latin-1 by their names in the Adobe Glyph List,
# besides Greek letters and uniXXXX names
_GLYPHS = {
    "endash": "\u2013",
    "emdash": "\u2014",
    "quoteleft": "\u2018",
    "quotesinglbase": "\u201a",
    "quotedblleft": "\u201c",
    "quotedblright": "\u201d",
    "quotedblbase": "\u201e",
    "dagger": "\u2020",
    "daggerdbl": "\u2021",
    "bullet": "\u2022",
    "ellipsis": "\u2026",
    "perthousand": "\u2030",
    "Euro": "\u20ac",
    "trademark": "\u2122",
    "arrowleft": "\u2190",
    "arrowright": "\u2192",
    "partialdiff": "\u2202",
    "summation": "\u2211",
    "radical": "\u221a",
    "infinity": "\u221e",
    "integral": "\u222b",
    "approxequal": "\u2248",
    "notequal": "\u2260",
    "lessequal": "\u2264",
    "greaterequal": "\u2265",
}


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

    postscript = _reencoded(source.read_bytes())
    drawing = _load_pdf(
        os.fspath(path), page, box, figure, _convert(source, postscript)
    )
    table = str.maketrans(_spare_glyphs(postscript))
    texts = tuple(
        replace(text, text=text.text.translate(table)) for text in drawing.texts
    )
    drawing = replace(drawing, texts=texts)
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


def _spare_glyphs(postscript: bytes) -> dict[str, str]:
    """Return the characters of glyphs that ``_reencoded`` put at spare codes.

    Ghostscript's PDF maps those codes to no character, so the text read
    from it has the code's control character for each such glyph. Each is
    mapped to its glyph's character, as ``_glyph`` names it, if every font
    puts the same glyph at its code.
    """
    glyphs: dict[str, set[str | None]] = {}
    for code, name in _PUT.findall(postscript):
        if int(code) in _SPARE:
            glyphs.setdefault(chr(int(code)), set()).add(_glyph(name.decode("latin-1")))
    return {
        code: char
        for code, chars in glyphs.items()
        if len(chars) == 1
        for char in chars
        if char is not None
    }


def _glyph(name: str) -> str | None:
    """Return the character of a glyph by its name, or None if not known.

    Names are those of the Adobe Glyph List, such as endash, the Greek
    letters, such as Delta, and uniXXXX or uXXXX[XX], by code point.
    """
    if found := re.fullmatch(r"uni([0-9A-F]{4})|u([0-9A-F]{4,6})", name):
        return chr(int(found[1] or found[2], 16))
    if name in _GLYPHS:
        return _GLYPHS[name]
    case = "CAPITAL" if name[:1].isupper() else "SMALL"
    try:
        return unicodedata.lookup(f"GREEK {case} LETTER {name.upper()}")
    except KeyError:
        return None


def _convert(source: Path, postscript: bytes) -> bytes:
    """Convert with pdfwrite and keep the source name out of the interpreter.

    ``postscript`` is the source's content, as ``_reencoded`` encodes it.
    """
    gs = shutil.which("gs") or shutil.which("gswin64c") or shutil.which("gswin32c")
    if gs is None:
        msg = "reading PostScript artwork needs Ghostscript; install gs on PATH"
        raise ValueError(msg)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        # Ghostscript has its own filename and option syntax. Give it fixed
        # names in a private directory, even for inputs named like options.
        (root / "input.ps").write_bytes(postscript)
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
