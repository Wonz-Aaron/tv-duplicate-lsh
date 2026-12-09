"""Brands for MSM's diffBrand rule (MSM Sect. 3.2; MSMP Sect. 6; MSMP+ Sect. 3.4).

D8: the papers use a list of TV brands from Wikipedia. We use a hand-written
list (no labels involved): the brands appearing in the titles of this data
set plus a few other common TV brands. Wikipedia's list misses several brands
in this data (e.g. Insignia, Coby, Dynex), so a hand-written list is closer to
MSM's intent of "a list of the most common brand names".
Product lines are not brands: "Elite" (Sharp) and "Hello Kitty" are left out,
so they never block a match.

brand(record): the first word of the cleaned title that is a listed brand;
if there is none, the first listed brand in the Brand / Brand Name field.
diff_brand: only when both brands are known and differ.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from src import config
from src.msmpp.cleaning import clean

TV_BRANDS: frozenset[str] = frozenset({
    # in this data set
    "affinity", "avue", "azend", "coby", "compaq", "contex", "craig", "curtisyoung",
    "dynex", "elo", "epson", "gpx", "haier", "hannspree", "hisense", "hiteker", "hp",
    "insignia", "jvc", "lg", "magnavox", "mitsubishi", "naxa", "nec", "optoma",
    "panasonic", "philips", "proscan", "pyle", "rca", "samsung", "sansui", "sanyo",
    "sceptre", "seiki", "sharp", "sigmac", "sony", "sunbritetv", "supersonic", "tcl",
    "toshiba", "upstar", "venturer", "viewsonic", "viore", "vizio", "westinghouse",
    # other common TV brands
    "akai", "apex", "element", "emerson", "funai", "hitachi", "polaroid", "sylvania", "zenith",
})

_WORD = re.compile(r"[a-z0-9]+")


def _first_brand(text: str) -> str | None:
    return next((w for w in _WORD.findall(clean(text)) if w in TV_BRANDS), None)


def brand(record) -> str | None:
    """Brand of a record (title first, then its brand field), or None if unknown."""
    found = _first_brand(record.title)
    if found is None:
        for key in config.BRAND_FIELD_KEYS:
            if key in record.features and (found := _first_brand(record.features[key])):
                break
    return found


def diff_brand(brand_i: str | None, brand_j: str | None) -> bool:
    """True only if both brands are known and different."""
    return brand_i is not None and brand_j is not None and brand_i != brand_j


def eligible(pairs: np.ndarray, shops: Sequence[str], brands: Sequence[str | None]) -> np.ndarray:
    """Boolean mask over pairs (k x 2 record ids): different shop and not diff_brand.

    These are the pairs MSM actually compares; all others get distance infinity.
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    shop_code = {s: k for k, s in enumerate(sorted(set(shops)))}
    brand_code = {b: k for k, b in enumerate(sorted({b for b in brands if b is not None}))}
    sc = np.array([shop_code[s] for s in shops])
    bc = np.array([-1 if b is None else brand_code[b] for b in brands])
    i, j = pairs[:, 0], pairs[:, 1]
    known = (bc[i] >= 0) & (bc[j] >= 0)
    return (sc[i] != sc[j]) & ~(known & (bc[i] != bc[j]))
