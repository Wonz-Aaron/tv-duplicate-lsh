"""Evaluation metrics (Step 7), following the assignment brief.

All pair sets contain (i, j) with i < j over the records being evaluated (in
the bootstrap: the out-of-bag test records).

Candidate stage (LSH output C, gold duplicates G):
  pair quality      PQ  = |C ∩ G| / |C|        duplicates found / comparisons made
  pair completeness PC  = |C ∩ G| / |G|        duplicates found / all duplicates
  F1*                   = 2 PQ PC / (PQ + PC)
  fraction of comparisons = |C| / (number of pairs in the universe)

Final stage (predicted duplicates P after the verifier):
  TP = |P ∩ G|, FP = |P \\ G|, FN = |G \\ P|  (pairs never proposed by LSH are
  predicted non-duplicates, so missed duplicates count as FN)
  precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = harmonic mean

F1* uses PQ and PC; F1 uses precision and recall. They are different metrics.

Pair universe
  "all"        : every unordered pair of the evaluated records, C(n, 2)
  "cross_shop" : only pairs from different shops; C, G and P are restricted the
                 same way, and the denominator is C(n, 2) minus same-shop pairs.

Zero-denominator conventions
  |C| = 0                 -> PQ = 0     (no comparisons, nothing found)
  |P| = 0                 -> precision = 0
  |G| = 0                 -> PC = recall = NaN (nothing to find: undefined; NaN
                             stays visible instead of a misleading 0 or 1)
  PQ + PC = 0             -> F1* = 0   (same for precision + recall -> F1)
  a NaN input             -> F1* / F1 = NaN
  fewer than 2 records    -> fraction = NaN
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

from src import config

Pair = tuple[int, int]
NAN = float("nan")


@dataclass(frozen=True)
class CandidateMetrics:
    pq: float
    pc: float
    f1_star: float
    fraction: float
    n_candidates: int
    n_found: int  # |C ∩ G|
    n_gold: int  # |G|
    n_universe: int  # number of comparable pairs

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ClassificationMetrics:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def harmonic_mean(a: float, b: float) -> float:
    """2ab / (a + b); 0 if a + b == 0; NaN if either is NaN."""
    if math.isnan(a) or math.isnan(b):
        return NAN
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def _as_pair_set(pairs: Iterable, members: set[int], name: str) -> set[Pair]:
    """Validate pairs (i < j, both among ``members``) and return them as a set of int tuples."""
    out = set()
    for p in pairs:
        i, j = int(p[0]), int(p[1])
        if i >= j:
            raise ValueError(f"{name}: pair {(i, j)} is not ordered as i < j")
        if i not in members or j not in members:
            raise ValueError(f"{name}: pair {(i, j)} involves a record outside the evaluated set")
        out.add((i, j))
    return out


def _shop_of(shops: Mapping[int, str] | Sequence[str] | None, universe: str):
    if universe not in config.PAIR_UNIVERSES:
        raise ValueError(f"unknown universe {universe!r}; expected one of {config.PAIR_UNIVERSES}")
    if universe == "cross_shop" and shops is None:
        raise ValueError('universe="cross_shop" needs the shop of every record')
    return shops


def universe_size(record_ids: Iterable[int], universe: str = "all",
                  shops: Mapping[int, str] | Sequence[str] | None = None) -> int:
    """Number of comparable pairs among ``record_ids`` in the given universe."""
    ids = set(record_ids)
    total = len(ids) * (len(ids) - 1) // 2
    if _shop_of(shops, universe) is None or universe == "all":
        return total
    same_shop = sum(c * (c - 1) // 2 for c in Counter(shops[i] for i in ids).values())
    return total - same_shop


def restrict(pairs: set[Pair], universe: str = "all",
             shops: Mapping[int, str] | Sequence[str] | None = None) -> set[Pair]:
    """Keep only the pairs that belong to the universe (all, or different shops)."""
    if _shop_of(shops, universe) is None or universe == "all":
        return set(pairs)
    return {(i, j) for i, j in pairs if shops[i] != shops[j]}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def candidate_metrics(C: Iterable, G: Iterable, record_ids: Iterable[int], universe: str = "all",
                      shops: Mapping[int, str] | Sequence[str] | None = None) -> CandidateMetrics:
    """PQ, PC, F1* and fraction of comparisons for candidate set C against gold G."""
    members = set(record_ids)
    C_set = restrict(_as_pair_set(C, members, "C"), universe, shops)
    G_set = restrict(_as_pair_set(G, members, "G"), universe, shops)
    n_universe = universe_size(members, universe, shops)

    found = len(C_set & G_set)
    pq = found / len(C_set) if C_set else 0.0
    pc = found / len(G_set) if G_set else NAN
    fraction = len(C_set) / n_universe if n_universe > 0 else NAN
    return CandidateMetrics(pq, pc, harmonic_mean(pq, pc), fraction,
                            len(C_set), found, len(G_set), n_universe)


def classification_metrics(P: Iterable, G: Iterable, record_ids: Iterable[int], universe: str = "all",
                           shops: Mapping[int, str] | Sequence[str] | None = None) -> ClassificationMetrics:
    """Precision, recall and F1 of the predicted duplicates P against gold G."""
    members = set(record_ids)
    P_set = restrict(_as_pair_set(P, members, "P"), universe, shops)
    G_set = restrict(_as_pair_set(G, members, "G"), universe, shops)

    tp = len(P_set & G_set)
    fp = len(P_set) - tp
    fn = len(G_set) - tp
    precision = tp / (tp + fp) if P_set else 0.0
    recall = tp / (tp + fn) if G_set else NAN
    return ClassificationMetrics(precision, recall, harmonic_mean(precision, recall), tp, fp, fn)
