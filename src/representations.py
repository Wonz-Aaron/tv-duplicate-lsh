"""Product representations as feature sets (Step 4).

Each representation maps a NORMALIZED title (src.normalize) to a frozenset of
string features. Sets, not bags: MinHash estimates set Jaccard, so a feature
that occurs twice in a title counts once.

* "char3", "char4", "char5": contiguous character k-grams over the whole
  normalized title, INCLUDING the single spaces between words. Grams that span
  a space ("0 se", "c 55") encode which words are next to each other, so they
  carry some word-order information.
* "words": the set of whitespace-separated tokens (word unigrams). This is a
  simple baseline; it is not the model-word representation of MSMP/MSMP+,
  which keeps only tokens mixing digits and letters.

Short-text rule: if a text is shorter than k, its only feature is the whole
text ({text}), so a non-empty title never gets an empty feature set. Empty
input raises ValueError: an empty set means a bug upstream, and MinHash is
undefined for it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import partial

from src import config
from src.normalize import normalize_title

FeatureSet = frozenset[str]


def char_ngrams(text: str, k: int) -> FeatureSet:
    """Set of contiguous character k-grams of ``text`` (spaces included)."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not text:
        raise ValueError("cannot build features for an empty text")
    if len(text) < k:
        return frozenset({text})
    return frozenset(text[i : i + k] for i in range(len(text) - k + 1))


def word_unigrams(text: str) -> FeatureSet:
    """Set of whitespace-separated tokens of ``text``."""
    words = frozenset(text.split())
    if not words:
        raise ValueError("cannot build features for an empty text")
    return words


REGISTRY: dict[str, Callable[[str], FeatureSet]] = {
    "words": word_unigrams,
    **{f"char{k}": partial(char_ngrams, k=k) for k in config.CHAR_K_VALUES},
}


def get_representation(name: str) -> Callable[[str], FeatureSet]:
    """Feature function for ``name`` ("words", "char3", "char4", "char5")."""
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown representation {name!r}; choose from {sorted(REGISTRY)}") from None


def feature_sets(normalized_titles: Iterable[str], name: str) -> tuple[FeatureSet, ...]:
    """Apply representation ``name`` to already-normalized titles (order kept)."""
    rep = get_representation(name)
    return tuple(rep(t) for t in normalized_titles)


def record_feature_sets(records: Sequence, name: str) -> tuple[FeatureSet, ...]:
    """Normalize each record's title, then apply ``name``. Index i = record i.

    Reads only ``record.title``, a predictor-visible field.
    """
    return feature_sets((normalize_title(r.title) for r in records), name)


def jaccard(a: FeatureSet, b: FeatureSet) -> float:
    """Exact Jaccard similarity |A ∩ B| / |A ∪ B| of two non-empty sets."""
    if not a or not b:
        raise ValueError("Jaccard is only defined here for non-empty sets")
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)
