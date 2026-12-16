"""Arabic / mixed-script normalization that keeps a map back to the original text.

Every function here returns a :class:`Normalized` value: the cleaned string plus, for each
character of it, the index of the original character it came from. Labels predicted on the
clean text can therefore be projected back onto exactly what the customer typed.

Two strengths are provided:

* :func:`normalize` - safe, meaning-preserving cleanup used before parsing.
* :func:`match_key` - aggressive folding used only to compare names (gazetteer lookup).
"""

from __future__ import annotations

import re
import sys
import unicodedata
from dataclasses import dataclass
from functools import cache

# --- character classes -----------------------------------------------------------------

# Harakat, Quranic marks, superscript alef.
_DIACRITICS = set(range(0x064B, 0x0660)) | {0x0670} | set(range(0x06D6, 0x06EE))
_TATWEEL = 0x0640
# Zero-width and bidi control characters that are invisible but break matching.
_INVISIBLE = (
    {0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x061C, 0xFEFF, 0x00AD}
    | set(range(0x202A, 0x202F))
    | set(range(0x2066, 0x206A))
)

_CHAR_MAP: dict[str, str] = {
    # Alef variants -> bare alef
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    # Alef maqsura -> ya (Saudi writing mixes them freely)
    "ى": "ي",
    # Persian / Urdu look-alikes that appear when people type on non-Arabic keyboards
    "ی": "ي",
    "ک": "ك",
    "ہ": "ه",
    "ۀ": "ه",
    # Arabic punctuation -> ASCII
    "،": ",",
    "؛": ";",
    "؟": "?",
    "٫": ".",
    "٬": ",",
    "ـ": "",
    # A line break separates address parts (WhatsApp style), so keep it as a comma.
    "\n": ",",
    "\r": "",
}
# Eastern Arabic (٠-٩) and Persian (۰-۹) digits -> ASCII
for _i in range(10):
    _CHAR_MAP[chr(0x0660 + _i)] = str(_i)
    _CHAR_MAP[chr(0x06F0 + _i)] = str(_i)

# Only applied by match_key (these change meaning slightly, fine for fuzzy lookup)
_MATCH_MAP = str.maketrans({"ة": "ه", "ؤ": "و", "ئ": "ي", "ء": ""})

_ARABIC_RE = re.compile(r"[؀-ۿ]")


@dataclass(frozen=True)
class Normalized:
    """A normalized string and, for each of its characters, the source index."""

    text: str
    offsets: tuple[int, ...]
    original: str

    def __post_init__(self) -> None:
        if len(self.offsets) != len(self.text):
            raise ValueError("offsets must have one entry per character")

    def to_original_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a ``[start, end)`` span in ``text`` back to a span in ``original``."""
        if start >= end:
            pos = self.offsets[start] if start < len(self.offsets) else len(self.original)
            return pos, pos
        return self.offsets[start], self.offsets[end - 1] + 1


class _Builder:
    def __init__(self, original: str) -> None:
        self.original = original
        self.chars: list[str] = []
        self.offs: list[int] = []

    def add(self, s: str, src: int) -> None:
        for ch in s:
            self.chars.append(ch)
            self.offs.append(src)

    def build(self) -> Normalized:
        return Normalized("".join(self.chars), tuple(self.offs), self.original)


def _compose(first: Normalized, second: Normalized) -> Normalized:
    """``second`` was computed from ``first.text``; chain the offset maps."""
    return Normalized(second.text, tuple(first.offsets[i] for i in second.offsets), first.original)


@cache
def _fold(ch: str) -> str:
    """What one character becomes: depends on nothing else, so it is cached."""
    cp = ord(ch)
    if cp in _DIACRITICS or cp == _TATWEEL or cp in _INVISIBLE:
        return ""
    # NFKC handles Arabic presentation forms (e.g. U+FEFB lam-alef ligature) and
    # full-width Latin; it may expand one character into several.
    out = []
    for c in unicodedata.normalize("NFKC", ch):
        if ord(c) in _DIACRITICS or ord(c) == _TATWEEL:
            continue
        out.append(_CHAR_MAP.get(c, c).lower())
    return "".join(out)


def _char_pass(text: str) -> Normalized:
    b = _Builder(text)
    for i, ch in enumerate(text):
        b.add(_fold(ch), i)
    return b.build()


def _collapse_spaces(n: Normalized) -> Normalized:
    b = _Builder(n.text)
    prev_space = True  # also strips leading spaces
    for i, ch in enumerate(n.text):
        if ch.isspace():
            if not prev_space:
                b.add(" ", i)
            prev_space = True
        else:
            b.add(ch, i)
            prev_space = False
    out = b.build()
    if out.text.endswith(" "):
        out = Normalized(out.text[:-1], out.offsets[:-1], out.original)
    return _compose(n, out)


def normalize(text: str) -> Normalized:
    """Meaning-preserving cleanup used before parsing.

    * removes diacritics, tatweel and invisible bidi/zero-width characters
    * unifies alef variants and alef maqsura, maps Persian look-alikes
    * converts Eastern Arabic / Persian digits and Arabic punctuation to ASCII
    * applies Unicode NFKC, lower-cases Latin, collapses whitespace
    * separates digits glued to Arabic letters ("فيلا12" -> "فيلا 12")
    """
    n = _char_pass(text)
    n = _compose(n, _split_script_boundaries(n.text))
    n = _collapse_spaces(n)
    return n


# str.isdigit() also accepts some non-decimal digits (circled, Ethiopic...); \d plus those
# is the same set, and far faster in a regex than listing all of them.
_DIGITS = r"\d" + "".join(
    re.escape(chr(c))
    for c in range(sys.maxunicode + 1)
    if chr(c).isdigit() and not re.match(r"\d", chr(c))
)
_SCRIPT_BOUNDARY = re.compile(rf"[؀-ۿ](?=[{_DIGITS}])|[{_DIGITS}](?=[؀-ۿ])")


def _split_script_boundaries(text: str) -> Normalized:
    b = _Builder(text)
    for i, ch in enumerate(text):
        if i > 0:
            prev = text[i - 1]
            if (_ARABIC_RE.match(prev) and ch.isdigit()) or (
                prev.isdigit() and _ARABIC_RE.match(ch)
            ):
                b.add(" ", i)
        b.add(ch, i)
    return b.build()


_AL_PREFIX = re.compile(r"(^| )(?:ال|وال|بال|لل)(?=\S{2,})")
_MATCH_NOISE = re.compile(r"[^\w ]+")


def match_key(text: str) -> str:
    """Aggressive folding for comparing place names (not reversible, no offsets).

    On top of :func:`normalize`: folds ta marbuta, hamza carriers, drops the definite
    article "ال", punctuation, and repeated spaces. ``"مسجد الراجحي"`` and
    ``"مسجد راجحى"`` map to the same key. Same steps as :func:`normalize`, without the
    offset bookkeeping: it runs on every gazetteer name at start-up.
    """
    s = _SCRIPT_BOUNDARY.sub(r"\g<0> ", "".join(map(_fold, text)))
    s = _MATCH_NOISE.sub(" ", s.translate(_MATCH_MAP))
    return " ".join(_AL_PREFIX.sub(r"\1", s).split())


def is_arabic(text: str) -> bool:
    return bool(_ARABIC_RE.search(text))
