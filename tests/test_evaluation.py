"""Step 7: evaluation metric tests on hand-checkable toy examples.

Toy world: 6 records with shops
    record: 0  1  2  3  4  5
    shop:   A  B  A  C  B  C
Gold duplicates   G = {(0,1), (1,4), (2,3)}           (1,4) is a SAME-shop duplicate
LSH candidates    C = {(0,1), (0,2), (1,4), (3,5)}
Predictions       P = {(0,1), (0,2)}
"""

import math

import numpy as np
import pytest

from src.evaluation import (
    candidate_metrics,
    classification_metrics,
    harmonic_mean,
    restrict,
    universe_size,
)

IDS = range(6)
SHOPS = ["A", "B", "A", "C", "B", "C"]
G = {(0, 1), (1, 4), (2, 3)}
C = {(0, 1), (0, 2), (1, 4), (3, 5)}
P = {(0, 1), (0, 2)}


# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
def test_universe_sizes_by_hand():
    assert universe_size(IDS) == 15  # C(6,2)
    # same-shop pairs: (0,2) in A, (1,4) in B, (3,5) in C -> 15 - 3 = 12
    assert universe_size(IDS, "cross_shop", SHOPS) == 12
    assert restrict(C, "cross_shop", SHOPS) == {(0, 1)}
    assert restrict(C, "all") == C


# ---------------------------------------------------------------------------
# Candidate metrics
# ---------------------------------------------------------------------------
def test_candidate_metrics_all_pairs_by_hand():
    m = candidate_metrics(C, G, IDS)
    # C ∩ G = {(0,1), (1,4)} -> 2 found
    assert (m.n_candidates, m.n_found, m.n_gold, m.n_universe) == (4, 2, 3, 15)
    assert m.pq == pytest.approx(2 / 4)       # duplicates found / comparisons made
    assert m.pc == pytest.approx(2 / 3)       # duplicates found / all duplicates
    assert m.f1_star == pytest.approx(4 / 7)  # 2 * 0.5 * (2/3) / (0.5 + 2/3)
    assert m.fraction == pytest.approx(4 / 15)


def test_candidate_metrics_cross_shop_restricts_everything_consistently():
    m = candidate_metrics(C, G, IDS, universe="cross_shop", shops=SHOPS)
    # C -> {(0,1)};  G -> {(0,1), (2,3)} (same-shop (1,4) dropped);  denominator 12
    assert (m.n_candidates, m.n_found, m.n_gold, m.n_universe) == (1, 1, 2, 12)
    assert m.pq == 1.0
    assert m.pc == pytest.approx(1 / 2)
    assert m.f1_star == pytest.approx(2 / 3)
    assert m.fraction == pytest.approx(1 / 12)


def test_all_pairs_as_candidates():
    every_pair = {(i, j) for i in IDS for j in IDS if i < j}
    m = candidate_metrics(every_pair, G, IDS)
    assert m.fraction == 1.0 and m.pc == 1.0
    assert m.pq == pytest.approx(3 / 15)


def test_no_candidates():
    m = candidate_metrics(set(), G, IDS)
    assert (m.pq, m.pc, m.f1_star, m.fraction) == (0.0, 0.0, 0.0, 0.0)


def test_no_gold_pairs():
    m = candidate_metrics(C, set(), IDS)
    assert m.pq == 0.0
    assert math.isnan(m.pc) and math.isnan(m.f1_star)


def test_fewer_than_two_records():
    m = candidate_metrics(set(), set(), [7])
    assert math.isnan(m.fraction)


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------
def test_classification_metrics_by_hand():
    m = classification_metrics(P, G, IDS)
    # TP = {(0,1)}; FP = {(0,2)}; FN = {(1,4), (2,3)}
    assert (m.tp, m.fp, m.fn) == (1, 1, 2)
    assert m.precision == pytest.approx(1 / 2)
    assert m.recall == pytest.approx(1 / 3)
    assert m.f1 == pytest.approx(2 / 5)  # 2 * 0.5 * (1/3) / (0.5 + 1/3)


def test_duplicates_never_proposed_by_lsh_count_as_false_negatives():
    # (2,3) was never a candidate, so it can never be predicted: it is an FN
    assert (2, 3) not in C
    assert classification_metrics(P, G, IDS).fn == 2


def test_no_predictions_and_no_gold():
    m = classification_metrics(set(), G, IDS)
    assert (m.precision, m.recall, m.f1) == (0.0, 0.0, 0.0)
    m = classification_metrics(P, set(), IDS)
    assert m.precision == 0.0 and math.isnan(m.recall) and math.isnan(m.f1)


def test_f1_star_and_f1_are_different_metrics():
    # same toy world: F1* (from PQ, PC) = 4/7, F1 (from precision, recall) = 2/5
    f1_star = candidate_metrics(C, G, IDS).f1_star
    f1 = classification_metrics(P, G, IDS).f1
    assert f1_star == pytest.approx(4 / 7) and f1 == pytest.approx(2 / 5)
    assert f1_star != pytest.approx(f1)


# ---------------------------------------------------------------------------
# Input handling and guards
# ---------------------------------------------------------------------------
def test_accepts_numpy_pair_arrays_like_lsh_output():
    arr = np.array(sorted(C), dtype=np.int64)
    assert candidate_metrics(arr, G, IDS) == candidate_metrics(C, G, IDS)


def test_rejects_unordered_pairs():
    with pytest.raises(ValueError, match="i < j"):
        candidate_metrics({(1, 0)}, G, IDS)


def test_rejects_pairs_outside_the_evaluated_records():
    # e.g. a training pair leaking into a test evaluation
    with pytest.raises(ValueError, match="outside"):
        candidate_metrics({(0, 9)}, G, IDS)
    with pytest.raises(ValueError, match="outside"):
        classification_metrics(P, {(0, 9)}, IDS)


def test_cross_shop_requires_shops_and_valid_universe():
    with pytest.raises(ValueError):
        candidate_metrics(C, G, IDS, universe="cross_shop")
    with pytest.raises(ValueError):
        candidate_metrics(C, G, IDS, universe="nonsense")


def test_harmonic_mean():
    assert harmonic_mean(0.5, 0.5) == 0.5
    assert harmonic_mean(0.0, 0.0) == 0.0
    assert math.isnan(harmonic_mean(float("nan"), 0.5))


def test_as_dict_for_csv_rows():
    row = candidate_metrics(C, G, IDS).as_dict() | classification_metrics(P, G, IDS).as_dict()
    assert {"pq", "pc", "f1_star", "fraction", "precision", "recall", "f1", "tp"} <= row.keys()
