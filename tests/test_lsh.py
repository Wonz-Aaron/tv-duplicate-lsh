"""Step 6: LSH banding tests (no data needed)."""

import itertools
import logging

import numpy as np
import pytest

from src.lsh import candidate_pair_array, candidate_pairs, candidate_probability


def sig_from_columns(*columns):
    """Signature matrix (n x N) from per-product signature lists."""
    return np.array(columns, dtype=np.uint64).T


def brute_force(sig, b, r):
    """Pair is a candidate iff some band is identical: the definition, checked directly."""
    n, N = sig.shape
    return {(i, j) for i, j in itertools.combinations(range(N), 2)
            if any(np.array_equal(sig[k * r:(k + 1) * r, i], sig[k * r:(k + 1) * r, j]) for k in range(b))}


def test_handoff_three_document_example():
    #            band 1   band 2   band 3
    A = [1, 4,   2, 7,    3, 5]
    B = [1, 4,   8, 9,    3, 5]
    C = [6, 2,   8, 9,    7, 1]
    # (A,B) share bands 1 and 3, (B,C) share band 2, (A,C) share nothing
    assert candidate_pairs(sig_from_columns(A, B, C), b=3, r=2) == {(0, 1), (1, 2)}


def test_no_ambiguous_concatenation():
    # "1"+"23" and "12"+"3" are both "123" as joined digits, but different vectors
    assert candidate_pairs(sig_from_columns([1, 23], [12, 3]), b=1, r=2) == set()


def test_bands_are_namespaced():
    # the same vector (1, 2) appears in band 1 of A and band 2 of B: not a match
    A, B = [1, 2, 3, 4], [3, 4, 1, 2]
    assert candidate_pairs(sig_from_columns(A, B), b=2, r=2) == set()


def test_matches_brute_force_on_random_signatures():
    rng = np.random.default_rng(0)
    # values in {0,1,2} so that band collisions actually happen
    sig = rng.integers(0, 3, size=(12, 200), dtype=np.uint64)
    for b, r in [(12, 1), (6, 2), (4, 3), (3, 4), (2, 6), (1, 12)]:
        assert candidate_pairs(sig, b, r) == brute_force(sig, b, r), (b, r)


def test_identical_signatures_always_candidates():
    rng = np.random.default_rng(1)
    col = rng.integers(0, 2**61, size=120, dtype=np.uint64)
    other = rng.integers(0, 2**61, size=120, dtype=np.uint64)
    sig = np.stack([col, other, col], axis=1)
    for b, r in [(120, 1), (24, 5), (1, 120)]:
        assert (0, 2) in candidate_pairs(sig, b, r)


def test_global_record_ids_and_ordering():
    A, B, C = [1, 1], [1, 1], [2, 2]
    # columns belong to records 10, 3, 7 (as in a bootstrap subset)
    pairs, _ = candidate_pair_array(sig_from_columns(A, B, C), 1, 2, record_ids=[10, 3, 7])
    assert pairs.tolist() == [[3, 10]]  # global ids, smaller first
    with pytest.raises(ValueError):
        candidate_pair_array(sig_from_columns(A, B, C), 1, 2, record_ids=[1, 1, 2])


def test_output_sorted_unique_and_i_less_than_j():
    rng = np.random.default_rng(2)
    sig = rng.integers(0, 2, size=(8, 60), dtype=np.uint64)
    pairs, _ = candidate_pair_array(sig, 8, 1)
    assert (pairs[:, 0] < pairs[:, 1]).all()
    assert len({tuple(p) for p in pairs.tolist()}) == len(pairs)
    assert pairs.tolist() == sorted(pairs.tolist())


def test_requires_b_times_r_equals_n():
    sig = np.zeros((6, 3), dtype=np.uint64)
    with pytest.raises(ValueError):
        candidate_pairs(sig, 4, 2)


def test_tiny_inputs():
    assert candidate_pairs(np.zeros((4, 0), dtype=np.uint64), 2, 2) == set()
    assert candidate_pairs(np.zeros((4, 1), dtype=np.uint64), 2, 2) == set()


def test_bucket_stats():
    # band 1: {A,B,C} in one bucket (3 pairs); band 2: {A,B} (1 pair, already found)
    A, B, C = [5, 1], [5, 1], [5, 2]
    pairs, stats = candidate_pair_array(sig_from_columns(A, B, C), 2, 1)
    assert len(pairs) == 3
    assert stats.max_bucket_size == 3
    assert stats.size_counts == {2: 1, 3: 1}
    assert stats.pairs_emitted == 4  # 3 + 1 before de-duplication


def test_giant_bucket_warning(caplog):
    sig = np.zeros((4, 10), dtype=np.uint64)  # every product identical
    with caplog.at_level(logging.WARNING, logger="src.lsh"):
        candidate_pairs(sig, 2, 2)
    assert "bucket holds 10 of 10" in caplog.text


def test_candidate_probability_formula():
    assert candidate_probability(0.0, 20, 5) == 0.0
    assert candidate_probability(1.0, 20, 5) == 1.0
    s = np.linspace(0, 1, 11)
    p = candidate_probability(s, 20, 5)
    assert np.all(np.diff(p) >= 0)
    assert candidate_probability(0.5, 20, 5) == pytest.approx(1 - (1 - 0.5**5) ** 20)
    # threshold (1/b)^(1/r) sits on the steep part of the S-curve
    t = (1 / 20) ** (1 / 5)
    assert 0.3 < candidate_probability(t, 20, 5) < 0.8
