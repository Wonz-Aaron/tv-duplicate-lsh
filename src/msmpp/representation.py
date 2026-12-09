"""MSMP+ model words and binary product vectors (Hartveld et al. 2018, Sect. 3.2, Alg. 1).

Title model words: the MSMP+ title regex on the cleaned title.
Value model words: the MSMP+ value regex on each whitespace token of a cleaned
    value (D3: the regex is anchored), keeping only the numeric part
    ('20.8lbs' -> '20.8').
Binary vector of product p (Algorithm 1): bit mw is 1 if
    mw is a title model word of p, or
    mw is a title model word of ANY product in the set and occurs in p's values
        (D4: equal to a whitespace token of one of p's cleaned values), or
    mw is a value model word of p.
We store each vector as the set of its 1-bits (a frozenset of model words);
src/minhash.py takes sets, so the 0/1 matrix is never built.

No prefixes: Algorithm 1 builds ONE set MW of model words, so a string that is
both a title and a value model word (e.g. '20.8') is one feature, as in the paper.

D5: MW is the union over exactly the records passed in, and the signature
length is n = ceil(|MW| / 2) ("50% of the binary vector length", Sect. 3.3).

Reads only record.title and record.features (records carry no modelID or url).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NamedTuple

from src.msmpp.cleaning import clean

TITLE_MW_REGEX = re.compile(r"([a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*)")
VALUE_MW_REGEX = re.compile(r"^\d+(\.\d+)?[a-zA-Z]+$|^\d+(\.\d+)?$")
_NUMBER = re.compile(r"\d+(\.\d+)?")


def title_model_words(clean_title: str) -> set[str]:
    """All matches of the MSMP+ title regex in a (cleaned) title."""
    return {m.group(0) for m in TITLE_MW_REGEX.finditer(clean_title)}


def value_model_words(clean_value: str) -> set[str]:
    """Numeric parts of the whitespace tokens that match the MSMP+ value regex (D3)."""
    return {_NUMBER.match(tok).group(0)
            for tok in clean_value.split() if VALUE_MW_REGEX.match(tok)}


class MsmppFeatures(NamedTuple):
    feature_sets: list[frozenset[str]]  # one per record, in input order
    n_title_mw: int                     # |MW_title|
    n_value_mw: int                     # |MW_value|
    n_mw: int                           # |MW| = |MW_title ∪ MW_value|
    n_sig: int                          # signature length n = ceil(|MW| / 2)


def msmpp_feature_sets(records: Sequence) -> MsmppFeatures:
    """MSMP+ Algorithm 1 over exactly ``records`` (anything with .title and .features)."""
    titles = [clean(r.title) for r in records]
    values = [[clean(v) for v in r.features.values()] for r in records]

    title_mw = [title_model_words(t) for t in titles]
    value_mw = [set().union(*(value_model_words(v) for v in vals)) for vals in values]
    value_tokens = [set().union(*(v.split() for v in vals)) for vals in values]

    mw_title_all = set().union(*title_mw)
    mw_value_all = set().union(*value_mw)
    mw_all = mw_title_all | mw_value_all

    sets = [frozenset(tm | (toks & mw_title_all) | vm)
            for tm, toks, vm in zip(title_mw, value_tokens, value_mw)]
    return MsmppFeatures(sets, len(mw_title_all), len(mw_value_all), len(mw_all),
                         (len(mw_all) + 1) // 2)


# ---------------------------------------------------------------------------
# Full-data summary:  python -m src.msmpp.representation
# ---------------------------------------------------------------------------
def _main(n_examples: int = 5, n_top: int = 15) -> None:
    from collections import Counter
    from statistics import mean, median

    from src.data_loader import load_dataset

    records, _ = load_dataset()  # the gold labels are not used here
    f = msmpp_feature_sets(records)
    sizes = [len(s) for s in f.feature_sets]
    print(f"records: {len(records)}")
    print(f"|MW| title {f.n_title_mw}, value {f.n_value_mw}, total {f.n_mw}; n = {f.n_sig}")
    print(f"features per product: mean {mean(sizes):.1f}, median {median(sizes)}, "
          f"min {min(sizes)}, max {max(sizes)}")
    print(f"products with an empty feature set: {sum(s == 0 for s in sizes)}")
    print(f"\n{n_top} most frequent features (number of products):")
    counts = Counter(w for s in f.feature_sets for w in s)
    for w, c in counts.most_common(n_top):
        print(f"  {w:<14}{c}")
    print("\nexamples (raw title -> cleaned title -> feature set):")
    step = len(records) // n_examples
    for i in range(0, step * n_examples, step):
        r = records[i]
        print(f"\n  [{i}] {r.shop}\n  raw:     {r.title}\n  cleaned: {clean(r.title)}"
              f"\n  features ({len(f.feature_sets[i])}): {sorted(f.feature_sets[i])}")


if __name__ == "__main__":
    _main()
