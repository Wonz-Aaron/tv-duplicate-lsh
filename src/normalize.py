"""Deterministic title normalization (Step 3).

``normalize_title(title) -> str`` is the ONE canonical cleaning routine used by
every representation (words, char3/4/5) and by the verifier.

Design principles
-----------------
* Uses only the title text: no gold labels, no url, no shop field. Each rule is
  a generic text pattern (never a rule for a specific model), and all
  shop-specific boilerplate is recognised from the text itself.
* Keeps everything that tells products apart: brand, screen-size class,
  resolution (720p/1080p/4k), refresh rate, panel type, model number.
* Removes what tells *shops* apart (boilerplate, condition, layout).
* Idempotent: normalize_title(normalize_title(x)) == normalize_title(x).

Rules, in order (each step's reason is in the comment next to it):
 1. encoding repair + Unicode NFKC + lowercase
 2. shop boilerplate removal
 3. condition / model-year tags removal
 4. diagonal-size fragments removal
 5. unit canonicalization (inch, class, Hz)
 6. joining model-number separators (hyphen, some slashes)
 7. punctuation -> space, whitespace collapse

Run ``python -m src.normalize`` for a before/after table.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

# ---------------------------------------------------------------------------
# 1. Encoding repair
# ---------------------------------------------------------------------------
# U+0099 is a mis-decoded trademark sign ("Insignia\x99"). ™/®/© carry no
# product identity. NFKC would turn ™ into the letters "TM", so these go first.
_CHAR_MAP = str.maketrans({
    "\x99": "", "™": "", "®": "", "©": "",
    "–": "-", "—": "-",            # en/em dash -> hyphen
    "”": '"', "“": '"', "″": '"',  # curly / prime inch marks -> straight quote
    "’": "'", "‘": "'",
})

# ---------------------------------------------------------------------------
# 2. Shop boilerplate (identifies the shop, never the product)
# ---------------------------------------------------------------------------
_BOILERPLATE = [
    # TheNerds tail: " - LCD TVs - VIZIO, INC. LCD TVs - TheNerds.net"
    re.compile(r"\s*-\s*lcd tvs\s*-.*?thenerds\.net\s*$"),
    re.compile(r"\s*-\s*best buy\s*$"),          # Best Buy suffix
    re.compile(r"^\s*newegg\.com\s*-\s*"),        # Newegg prefix
    re.compile(r"\s*-\s*newegg\.com\s*$"),        # Newegg suffix
    re.compile(r"\b(?:newegg\.com|thenerds\.net|best buy)\b"),  # any leftover shop name
]

# ---------------------------------------------------------------------------
# 3. Condition and model-year tags (listing metadata, not model identity)
# ---------------------------------------------------------------------------
_CONDITION = [
    # "Refurbished:", "Open Box:", "[REFURBISHED MODEL]": the item's condition,
    # not which model it is.
    re.compile(r"\[\s*refurbished(?:\s+model)?\s*\]"),
    re.compile(r"\b(?:refurbished|refurb|open box)\b\s*:?"),
    # "(2012 Model)", "[2011 MODEL]": Amazon-only; other shops never state it.
    re.compile(r"[\[(]\s*(?:19|20)\d\d\s+model\s*[\])]"),
    # "Roku(R)": the registered sign written as text.
    re.compile(r"\((?:r|tm)\)"),
]

# ---------------------------------------------------------------------------
# 4. Diagonal-size fragments
# ---------------------------------------------------------------------------
# Newegg "(45.9" Diag.)", "(54.6" Diagonal size)", "(41.9" Actual size)",
# "(31.5" Measured Diagonally)", Amazon "(64.5-Inch diag)", Best Buy
# '46910" Diag.' (glued fraction = 46 9/10). These are shop-specific and,
# for Best Buy, corrupted, so they are removed; the "Class" size stays.
# Trade-off: a pair where one shop writes '31.5" Class' and the other
# '32" Class (31.5" Diag.)' loses the shared 31.5; accepted for consistency.
_INCH_MARK = r"(?:\"|''|'|-?\s*inch(?:es)?)"
_DIAG = re.compile(
    r"\(?\s*\d+(?:\.\d+)?\s*" + _INCH_MARK + r"?\s*"
    r"(?:measured(?:\s+diagonal(?:ly)?)?|diag(?:onal(?:ly)?)?\.?|actual\s+size|viewable(?:\s+size)?)"
    r"(?:\s+(?:size|widescreen|screen))?"
    r"\s*\)?"
)
_BARE_SIZE_PAREN = re.compile(r"\(\s*\d+(?:\.\d+)?\s*(?:\"|'')\s*\)")  # '(49.6")'

# ---------------------------------------------------------------------------
# 5. Units
# ---------------------------------------------------------------------------
# 46" / 46'' / 46-Inch / 46 inch / 46 In. -> "46inch"
_INCH = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\"|''|-?\s*inch(?:es)?\b|in\.(?=\s|$))")
# Newegg "50 Class" (no inch mark) -> "50inch class"
_CLASS_NO_MARK = re.compile(r"\b(\d+(?:\.\d+)?)\s+class\b")
# 120 Hz / 120-Hz / 120HZ -> "120hz"
_HZ = re.compile(r"(\d+)\s*-?\s*hz\b")

# ---------------------------------------------------------------------------
# 6. Model-number separators
# ---------------------------------------------------------------------------
# A hyphen between two alphanumerics is dropped: LC-80LE650U -> lc80le650u,
# E470I-A0 -> e470ia0, LED-LCD -> ledlcd (Best Buy writes "LEDLCD"), Wi-Fi ->
# wifi, 3-D -> 3d. Can wrongly merge genuine word pairs (led-backlit ->
# ledbacklit, hx729-series -> hx729series); these are rare and are merged the
# same way in every shop. A hyphen between spaces is just a separator.
_HYPHEN_JOIN = re.compile(r"(?<=[a-z0-9])-(?=[a-z0-9])")
# A slash is dropped only when the part before it contains a digit, i.e. looks
# like a model number (Philips 40PFL7705DV/F7 -> 40pfl7705dvf7, matching Best
# Buy's 40PFL7705DVF7); otherwise it separates words (LED/DVD, AC/DC, TV/DVD).
_SLASH_JOIN = re.compile(r"\b([a-z0-9]*[0-9][a-z0-9]*)/(?=[a-z0-9])")

# ---------------------------------------------------------------------------
# 7. Punctuation and whitespace
# ---------------------------------------------------------------------------
_NON_ALNUM = re.compile(r"[^a-z0-9.]+")  # keep '.' for now (decimal sizes)
_STRAY_DOT = re.compile(r"(?<![0-9])\.|\.(?![0-9])")  # '.' not inside a number
_SPACES = re.compile(r"\s+")


def normalize_title(title: str) -> str:
    """Return the canonical normalized form of a product title."""
    t = unicodedata.normalize("NFKC", title.translate(_CHAR_MAP)).lower()

    for pattern in _BOILERPLATE + _CONDITION:
        t = pattern.sub(" ", t)

    t = _DIAG.sub(" ", t)
    t = _BARE_SIZE_PAREN.sub(" ", t)

    t = _INCH.sub(r"\1inch ", t)
    t = _CLASS_NO_MARK.sub(r"\1inch class", t)
    t = _HZ.sub(r"\1hz", t)

    t = _HYPHEN_JOIN.sub("", t)
    t = _SLASH_JOIN.sub(r"\1", t)

    t = _NON_ALNUM.sub(" ", t)
    t = _STRAY_DOT.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


def normalize_titles(titles: Iterable[str]) -> tuple[str, ...]:
    """Normalize many titles (in order)."""
    return tuple(normalize_title(t) for t in titles)


# ---------------------------------------------------------------------------
# Before/after table for manual review
# ---------------------------------------------------------------------------
def _main() -> None:
    import numpy as np

    from src import config
    from src.data_loader import load_dataset

    records, _ = load_dataset()  # gold labels deliberately ignored

    def row(r) -> None:
        # non-ASCII shown as escapes (e.g. \x99), so damaged characters are
        # visible and printing works on any console encoding
        raw = r.title.encode("ascii", "backslashreplace").decode("ascii")
        print(f"[{r.record_id:4d}] {r.shop}\n   IN : {raw}\n   OUT: {normalize_title(r.title)}")

    rng = np.random.default_rng(config.DIAG_SEED)
    print("=== 25 random titles ===")
    for i in sorted(rng.choice(len(records), size=25, replace=False)):
        row(records[int(i)])
    print("\n=== every title containing a non-ASCII character ===")
    for r in records:
        if any(ord(ch) > 127 for ch in r.title):
            row(r)


if __name__ == "__main__":
    _main()
