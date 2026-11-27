"""Step 5: MinHash tests.

The fast uint64 implementation is checked against exact Python-integer
arithmetic, because NumPy wraps uint64 overflow silently.
"""

import numpy as np
import pytest

from src import config
from src.minhash import (
    P,
    _mulmod,
    estimate_jaccard,
    feature_id,
    hash_coefficients,
    signatures,
    signatures_reference,
)
from src.representations import jaccard


# ---------------------------------------------------------------------------
# Hand-worked example (lecture / MMDS style), modulus 5 so you can do it on paper
# ---------------------------------------------------------------------------
def test_hand_worked_example_mod5():
    # rows (features) 0..4; columns S1..S4 of the characteristic matrix
    sets = [{0, 3}, {2}, {1, 3, 4}, {0, 2, 3}]
    a, b = [1, 3, 2], [1, 1, 4]          # h1 = x+1, h2 = 3x+1, h3 = 2x+4   (mod 5)
    # h1 values per row 0..4: 1 2 3 4 0 -> S1 min(1,4)=1, S2 3, S3 min(2,4,0)=0, S4 min(1,3,4)=1
    # h2 values per row 0..4: 1 4 2 0 3 -> S1 min(1,0)=0, S2 2, S3 min(4,0,3)=0, S4 min(1,2,0)=0
    # h3 values per row 0..4: 4 1 3 0 2 -> S1 min(4,0)=0, S2 3, S3 min(1,0,2)=0, S4 min(4,3,0)=0
    assert signatures_reference(sets, a, b, p=5) == [[1, 3, 0, 1], [0, 2, 0, 0], [0, 3, 0, 0]]


# ---------------------------------------------------------------------------
# Arithmetic correctness
# ---------------------------------------------------------------------------
EDGE = [0, 1, 2, 2**29 - 1, 2**29, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 2**60, P - 2, P - 1]


def test_mulmod_matches_python_integers_on_edge_values():
    a = np.array([v for v in EDGE for _ in EDGE], dtype=np.uint64)
    x = np.array([v for _ in EDGE for v in EDGE], dtype=np.uint64)
    expected = [(int(u) * int(v)) % P for u, v in zip(a, x)]
    assert _mulmod(a, x).tolist() == expected


def test_mulmod_matches_python_integers_on_random_values():
    rng = np.random.default_rng(123)
    a = rng.integers(0, P, size=20_000, dtype=np.uint64)
    x = rng.integers(0, P, size=20_000, dtype=np.uint64)
    expected = [(int(u) * int(v)) % P for u, v in zip(a, x)]
    assert _mulmod(a, x).tolist() == expected


def test_fast_signatures_equal_exact_reference():
    rng = np.random.default_rng(7)
    sets = [{f"f{int(v)}" for v in rng.integers(0, 300, size=rng.integers(1, 40))} for _ in range(50)]
    n, seed = 64, 11
    a, b = hash_coefficients(n, seed)
    ids = [[feature_id(f) for f in s] for s in sets]
    assert signatures(sets, n, seed).tolist() == signatures_reference(ids, a.tolist(), b.tolist())


# ---------------------------------------------------------------------------
# Stability and seeds
# ---------------------------------------------------------------------------
def test_feature_ids_are_stable_across_machines_and_runs():
    # Fixed values: these would change if someone switched to Python's hash().
    assert feature_id("qn90") == 1091020930638131269
    assert feature_id("lg ") == 1836216505829668419
    assert 0 <= feature_id("anything") < P


def test_coefficients_in_range_and_prefix_consistent():
    a, b = hash_coefficients(400, seed=5)
    assert a.dtype == b.dtype == np.uint64
    assert int(a.min()) >= 1 and int(a.max()) < P and int(b.max()) < P
    a50, b50 = hash_coefficients(50, seed=5)
    assert np.array_equal(a[:50], a50) and np.array_equal(b[:50], b50)


def test_shape_dtype_range_and_seeds():
    sets = [{"ab", "bc"}, {"bc", "cd", "de"}, {"x"}]
    sig = signatures(sets, 120, seed=1)
    assert sig.shape == (120, 3) and sig.dtype == np.uint64
    assert int(sig.max()) < P
    assert np.array_equal(sig, signatures(sets, 120, seed=1))       # same seed -> same
    assert not np.array_equal(sig, signatures(sets, 120, seed=2))   # other seed -> different
    assert np.array_equal(signatures(sets, 400, 1)[:120], sig)      # prefix property


def test_signature_of_a_product_does_not_depend_on_other_products():
    # Needed so train/test subsets reuse the full-data columns.
    sets = [{"ab", "bc"}, {"bc", "cd"}, {"zz", "yy"}]
    full = signatures(sets, 50, seed=3)
    assert np.array_equal(signatures([sets[1]], 50, seed=3)[:, 0], full[:, 1])


def test_identical_and_disjoint_sets():
    sig = signatures([{"a", "b", "c"}, {"c", "b", "a"}, {"x", "y"}], 200, seed=0)
    assert np.array_equal(sig[:, 0], sig[:, 1])
    assert estimate_jaccard(sig[:, 0], sig[:, 1]) == 1.0
    # each h_j is a bijection mod p, so different features never tie
    assert estimate_jaccard(sig[:, 0], sig[:, 2]) == 0.0


def test_empty_set_rejected_and_estimate_shape_checked():
    with pytest.raises(ValueError):
        signatures([{"a"}, set()], 10, seed=0)
    with pytest.raises(ValueError):
        estimate_jaccard(np.zeros(3), np.zeros(4))


# ---------------------------------------------------------------------------
# Statistical behaviour
# ---------------------------------------------------------------------------
def test_estimator_is_unbiased_with_binomial_spread():
    # |A| = |B| = 50 with 25 shared -> J = 25/75 = 1/3
    A = {f"f{i}" for i in range(0, 50)}
    B = {f"f{i}" for i in range(25, 75)}
    n = 100
    est = np.array([estimate_jaccard(*signatures([A, B], n, seed=s).T) for s in range(300)])
    assert est.mean() == pytest.approx(1 / 3, abs=0.01)
    assert est.std() == pytest.approx(np.sqrt((1 / 3) * (2 / 3) / n), rel=0.15)


@pytest.fixture(scope="module")
def char4_sets():
    if not (config.DATA_ZIP.exists() or config.DATA_JSON.exists()):
        pytest.skip(f"dataset not found; download {config.DATA_URL} into {config.DATA_DIR}")
    from src.data_loader import load_dataset
    from src.representations import record_feature_sets

    records, _ = load_dataset()
    return record_feature_sets(records, "char4")


def test_error_shrinks_like_one_over_sqrt_n(char4_sets):
    # 200 random record pairs; error averaged over 5 seeds (with one seed all
    # pairs share the same hash functions, so the average is noisy).
    rng = np.random.default_rng(0)
    pairs = [tuple(rng.choice(len(char4_sets), size=2, replace=False)) for _ in range(200)]
    exact = np.array([jaccard(char4_sets[i], char4_sets[j]) for i, j in pairs])
    I, J = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    ns = (50, 100, 200, 400)
    abs_err = {n: [] for n in ns}
    signed_err = []
    for seed in range(5):
        sig = signatures(char4_sets, 400, seed=seed)
        for n in ns:  # prefix property: the first n functions of the same draw
            est = (sig[:n, I] == sig[:n, J]).mean(axis=0)
            abs_err[n].append(np.mean(np.abs(est - exact)))
        signed_err.append(np.mean(est - exact))  # n = 400
    errors = {n: float(np.mean(v)) for n, v in abs_err.items()}
    assert errors[50] > errors[100] > errors[200] > errors[400]
    # Ideal MinHash: est ~ Binomial(n, J)/n, so E|est - J| ~ sqrt(2/pi) * sqrt(J(1-J)/n).
    for n in ns:
        theory = np.mean(np.sqrt(exact * (1 - exact) / n)) * np.sqrt(2 / np.pi)
        assert errors[n] == pytest.approx(theory, rel=0.2)
    assert abs(np.mean(signed_err)) < 0.01  # no systematic bias
