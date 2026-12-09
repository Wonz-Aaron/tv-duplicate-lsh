"""Tests for MSM's adapted single linkage and the tuning engine (src/msmpp/clustering.py)."""

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from src.evaluation import classification_metrics
from src.msmpp.clustering import (Params, cluster, clusters_from_merges, f1_per_eps, merge_sequence,
                                  predict, predicted_pairs, tune)
from src.msmpp.msm_similarity import EPSILONS, precompute

INF = math.inf
SRC = Path(__file__).parent.parent / "src" / "msmpp"


# ---------------------------------------------------------------------------
# Reference: the paper's loop, literally (MSM Sect. 3.1, eq. 1)
# ---------------------------------------------------------------------------
def naive_cluster(D: np.ndarray, eps: float) -> list[list[int]]:
    """Merge the closest clusters; d(Cn,Ck) = min(d(Ci,Ck), d(Cj,Ck)), inf if either is inf.

    Distances carry the (d, i, j) of the edge that attains them, so ties are broken
    the same way as in the fast version.
    """
    n = len(D)
    clusters = {k: [k] for k in range(n)}
    dist = {}
    for a in range(n):
        for b in range(a + 1, n):
            dist[(a, b)] = (D[a, b], a, b) if D[a, b] < INF else None   # None = infinity
    while True:
        finite = [(v, key) for key, v in dist.items() if v is not None]
        if not finite:
            break
        v, (ci, cj) = min(finite)
        if v[0] > eps:
            break
        clusters[ci] += clusters.pop(cj)                     # Cn keeps the id ci
        new = {}
        for (a, b), val in dist.items():
            if cj in (a, b) or ci in (a, b):
                continue
            new[(a, b)] = val
        for ck in clusters:
            if ck == ci:
                continue
            d1 = dist[(min(ci, ck), max(ci, ck))]
            d2 = dist[(min(cj, ck), max(cj, ck))]
            new[(min(ci, ck), max(ci, ck))] = None if d1 is None or d2 is None else min(d1, d2)
        dist = new
    return sorted(sorted(c) for c in clusters.values())


def random_matrix(rng, n):
    D = np.full((n, n), INF)
    p_inf = rng.uniform(0.1, 0.8)
    for a in range(n):
        for b in range(a + 1, n):
            if rng.random() > p_inf:
                D[a, b] = D[b, a] = round(rng.uniform(0, 1), 1)   # rounded: ties do occur
    return D


def edges_of(D):
    n = len(D)
    return [(a, b, D[a, b]) for a in range(n) for b in range(a + 1, n) if D[a, b] < INF]


def test_fast_equals_paper_loop_on_200_random_matrices():
    rng = np.random.default_rng(2026)
    for _ in range(200):
        n = int(rng.integers(2, 10))
        D = random_matrix(rng, n)
        eps = float(rng.choice(EPSILONS))
        assert cluster(n, edges_of(D), eps) == naive_cluster(D, eps)


def test_one_pass_gives_every_eps():
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(2, 10))
        D = random_matrix(rng, n)
        merges = merge_sequence(n, edges_of(D))
        for eps in EPSILONS:
            assert clusters_from_merges(n, merges, eps) == naive_cluster(D, eps)


# ---------------------------------------------------------------------------
# Hand cases
# ---------------------------------------------------------------------------
def test_chain_with_infinite_end_pair_is_not_merged():
    # A-B close, B-C close, A-C infinite: {A, B, C} must never form
    edges = [(0, 1, 0.1), (1, 2, 0.2)]
    assert cluster(3, edges, eps=0.5) == [[0, 1], [2]]
    # with A-C finite (even if far), single linkage chains all three
    assert cluster(3, edges + [(0, 2, 0.9)], eps=0.5) == [[0, 1, 2]]


def test_veto_is_permanent():
    # 1-2 is vetoed by the infinite 0-2 once {0,1} exists; 2 joins 3 instead
    edges = [(0, 1, 0.1), (1, 2, 0.2), (2, 3, 0.3)]
    assert cluster(4, edges, eps=0.5) == [[0, 1], [2, 3]]


def test_eps_is_inclusive_and_prefix():
    edges = [(0, 1, 0.3), (2, 3, 0.5)]
    assert cluster(4, edges, eps=0.3) == [[0, 1], [2], [3]]
    assert cluster(4, edges, eps=0.5) == [[0, 1], [2, 3]]
    assert cluster(4, edges, eps=0.2) == [[0], [1], [2], [3]]
    small = predicted_pairs(cluster(4, edges, 0.3))
    assert small <= predicted_pairs(cluster(4, edges, 0.5))


def test_predicted_pairs():
    assert predicted_pairs([[0, 1, 2], [3]]) == {(0, 1), (0, 2), (1, 2)}


def test_f1_per_eps_equals_classification_metrics():
    rng = np.random.default_rng(3)
    for _ in range(30):
        n = int(rng.integers(3, 10))
        D = random_matrix(rng, n)
        gold = {(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.2}
        merges = merge_sequence(n, edges_of(D))
        for eps, n_pred, tp, f1 in f1_per_eps(merges, gold):
            P = predicted_pairs(clusters_from_merges(n, merges, eps))
            ref = classification_metrics(P, gold, range(n))
            assert n_pred == len(P) and tp == ref.tp
            assert math.isclose(f1, ref.f1) or (not gold and f1 == 0.0)


# ---------------------------------------------------------------------------
# Tuning on toy records
# ---------------------------------------------------------------------------
from tests.test_msmpp_msm_similarity import TOY  # noqa: E402  (5 toy products, 3 shops)


@pytest.fixture(scope="module")
def toy_cache():
    c = precompute(TOY, verbose=False)
    c["n_records"] = np.array(len(TOY))
    return c


def test_tune_finds_the_duplicate(toy_cache):
    ids = [0, 1, 2, 3, 4]
    candidates = np.array([[0, 1], [0, 2], [1, 2], [0, 4], [1, 4], [2, 4], [3, 4], [2, 3]])
    res = tune(ids, candidates, toy_cache, gold={(0, 1)})
    assert res.f1 == 1.0
    assert predict(ids, candidates, toy_cache, res.best) == {(0, 1)}
    assert len(res.table) == 3 * 4 * 7 * 9
    assert tune(ids, candidates, toy_cache, gold={(0, 1)}) == res      # deterministic


def test_tune_tie_break_prefers_msm_means(toy_cache):
    # no candidates -> F1 = 0 everywhere -> closest to (0.602, 0.756, 0.650, 0.522):
    # alpha 0.6, gamma 0.8, mu 0.6 or 0.7 (equally close -> smaller), eps 0.5
    res = tune([0, 1, 2, 3, 4], np.empty((0, 2), dtype=int), toy_cache, gold={(0, 1)})
    assert res.best == Params(0.6, 0.8, 0.6, 0.5) and res.f1 == 0.0


def test_non_candidates_and_ineligible_pairs_stay_infinite(toy_cache):
    ids = [0, 1, 2, 3, 4]
    # (2, 3) is the same shop: never a predicted pair even as a candidate
    p = Params(0.6, 0.6, 0.5, 0.9)
    assert (2, 3) not in predict(ids, np.array([[2, 3]]), toy_cache, p)
    # a pair that is not a candidate is never predicted
    assert predict(ids, np.empty((0, 2), dtype=int), toy_cache, p) == set()


# ---------------------------------------------------------------------------
# Leakage: gold only feeds f1_per_eps (and the tune() argument that passes it on)
# ---------------------------------------------------------------------------
def test_gold_only_used_for_training_f1():
    tree = ast.parse((SRC / "clustering.py").read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not {"modelID", "url", "true_pairs", "load_dataset"} & names
    fn = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    users = {name for name, f in fn.items()
             if any(isinstance(n, ast.Name) and n.id in ("gold", "gold_local") for n in ast.walk(f))}
    assert users == {"f1_per_eps", "tune"}
