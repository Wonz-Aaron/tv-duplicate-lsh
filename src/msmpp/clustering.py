"""MSM's adapted single-linkage clustering and the MSM parameter tuning (MSM Sect. 3.1, 4).

The paper's loop (MSM eq. 1): start with one cluster per product; repeatedly merge
the two closest clusters, where after merging Ci and Cj into Cn
    d(Cn, Ck) = min(d(Ci, Ck), d(Cj, Ck)),  but infinity if either is infinity;
stop when the smallest cluster distance exceeds eps.

By induction, d(A, B) is the smallest product distance between A and B if ALL
cross pairs are finite, and infinity otherwise. We compute the same result in
Kruskal form:
  sort the finite pairs ("edges") by (d, i, j); for each edge with d <= eps whose
  ends are in different clusters A and B, merge A and B if every cross pair is
  an edge; otherwise skip it.
Why this is the same:
  * A skipped edge never becomes mergeable later: the infinite cross pair stays
    a cross pair as long as the two products are in different clusters, and they
    can never end up together (that merge would itself be vetoed).
  * So when an edge is merged, no smaller edge between the same two clusters is
    still open, i.e. it attains d(A, B); and it is the smallest such distance
    over all mergeable cluster pairs - exactly the pair the paper's loop merges.
    Ties are broken by (d, i, j) in both forms.
  * eps only decides where the merging stops, so the clusters at a smaller eps
    are a prefix of the merge sequence at a larger eps. One pass gives every eps.

Tuning (MSM Sect. 4.4, per t in MSMP/MSMP+): for every (alpha, gamma, mu) of the
D13 grid, distances 1 - hSim on the candidate pairs that MSM compares (LSH
candidates that are eligible: other shop, not diffBrand); all other pairs are
infinite. One clustering pass gives training F1 for every eps. Best = highest
training F1; ties -> closest (L1) to MSM's published means (Table 3:
alpha 0.602, gamma 0.756, mu 0.650, eps 0.522), then the smallest
(alpha, gamma, mu, eps). beta = 0 (D13).

Gold labels enter only through `gold` in f1_per_eps / tune (TRAINING pairs).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import NamedTuple

import numpy as np

from src.msmpp.msm_similarity import ALPHAS, EPSILONS, GAMMAS, MUS, hsim

MSM_MEANS: dict[str, float] = {"alpha": 0.602, "gamma": 0.756, "mu": 0.650, "eps": 0.522}


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
class Merge(NamedTuple):
    d: float
    a: tuple[int, ...]   # members of the two clusters that are merged
    b: tuple[int, ...]


def merge_sequence(n_records: int, edges: Iterable[tuple[int, int, float]],
                   max_eps: float = float("inf")) -> list[Merge]:
    """All merges of the adapted single linkage, in order, up to distance max_eps.

    edges: finite pairs (i, j, d) on local ids 0..n_records-1; any pair not given is infinite.
    """
    edge_list = sorted((float(d), min(i, j), max(i, j)) for i, j, d in edges)
    finite = {(i, j) for _, i, j in edge_list}
    root = list(range(n_records))
    members = {k: [k] for k in range(n_records)}

    def find(x: int) -> int:
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    merges = []
    for d, i, j in edge_list:
        if d > max_eps:
            break
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        A, B = members[ri], members[rj]
        if all((min(a, b), max(a, b)) in finite for a in A for b in B):   # no infinite cross pair
            merges.append(Merge(d, tuple(A), tuple(B)))
            root[rj] = ri
            members[ri] = A + B
            del members[rj]
    return merges


def clusters_from_merges(n_records: int, merges: Sequence[Merge], eps: float) -> list[list[int]]:
    """Clusters after the merges with d <= eps (each sorted; singletons included)."""
    root = list(range(n_records))

    def find(x: int) -> int:
        while root[x] != x:
            x = root[x]
        return x

    for mg in merges:
        if mg.d > eps:
            break
        root[find(mg.b[0])] = find(mg.a[0])
    groups: dict[int, list[int]] = {}
    for k in range(n_records):
        groups.setdefault(find(k), []).append(k)
    return sorted(groups.values())


def cluster(n_records: int, edges: Iterable[tuple[int, int, float]], eps: float) -> list[list[int]]:
    """MSM's adapted single-linkage clustering at threshold eps."""
    return clusters_from_merges(n_records, merge_sequence(n_records, edges, eps), eps)


def predicted_pairs(clusters: Iterable[Sequence[int]]) -> set[tuple[int, int]]:
    """All pairs inside each cluster: the predicted duplicates."""
    return {(min(a, b), max(a, b)) for c in clusters for k, a in enumerate(c) for b in c[k + 1:]}


def f1_per_eps(merges: Sequence[Merge], gold: set[tuple[int, int]],
               eps_grid: Sequence[float] = EPSILONS) -> list[tuple[float, int, int, float]]:
    """(eps, predicted pairs, true positives, F1) for every eps, from one merge sequence.

    A merge of A and B adds |A|*|B| predicted pairs; the true positives among them
    are the gold pairs between A and B. F1 = 2 tp / (predicted + gold).
    """
    out, k, n_pred, tp = [], 0, 0, 0
    for eps in sorted(eps_grid):
        while k < len(merges) and merges[k].d <= eps:
            A, B = merges[k].a, merges[k].b
            n_pred += len(A) * len(B)
            tp += sum((min(a, b), max(a, b)) in gold for a in A for b in B)
            k += 1
        denom = n_pred + len(gold)
        out.append((eps, n_pred, tp, 2 * tp / denom if denom else 0.0))
    return out


# ---------------------------------------------------------------------------
# Distances from the component cache
# ---------------------------------------------------------------------------
def cache_index(cache: dict, pairs: np.ndarray) -> np.ndarray:
    """Positions of the given (i < j) record-id pairs in the cache; -1 if not eligible."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    n = int(cache["n_records"])
    codes = cache["pairs"][:, 0].astype(np.int64) * n + cache["pairs"][:, 1]   # sorted (triu order)
    q = pairs[:, 0] * n + pairs[:, 1]
    pos = np.searchsorted(codes, q)
    pos[pos >= len(codes)] = 0
    return np.where(codes[pos] == q, pos, -1)


def distances(cache: dict, idx: np.ndarray, alpha: float, gamma: float, mu: float) -> np.ndarray:
    """1 - hSim for the cached pairs at positions idx."""
    g = GAMMAS.index(gamma)
    a = ALPHAS.index(alpha)
    return 1.0 - hsim(cache["avg_sim"][g, idx], cache["m"][g, idx], cache["mw_perc"][g, idx],
                      cache["min_features"][idx], cache["title_sim"][a, idx], mu)


class Params(NamedTuple):
    alpha: float
    gamma: float
    mu: float
    eps: float


class TuneResult(NamedTuple):
    best: Params
    f1: float
    table: list[tuple[Params, float]]   # training F1 of every grid point


def _local_edges(record_ids: Sequence[int], candidates: np.ndarray, cache: dict):
    """Eligible candidate pairs in local ids, and their cache positions."""
    local = {r: k for k, r in enumerate(record_ids)}
    cand = np.asarray(candidates, dtype=np.int64).reshape(-1, 2)
    cand = np.sort(cand, axis=1)
    idx = cache_index(cache, cand)
    keep = idx >= 0                                  # non-eligible candidates stay infinite
    li = np.array([local[r] for r in cand[keep, 0]], dtype=np.int64)
    lj = np.array([local[r] for r in cand[keep, 1]], dtype=np.int64)
    return li, lj, idx[keep]


def _tie_key(p: Params) -> tuple:
    dist = sum(abs(getattr(p, k) - v) for k, v in MSM_MEANS.items())
    return (round(dist, 9), p)


def tune(record_ids: Sequence[int], candidates: np.ndarray, cache: dict, gold: set[tuple[int, int]],
         alphas: Sequence[float] = ALPHAS, gammas: Sequence[float] = GAMMAS,
         mus: Sequence[float] = MUS, epsilons: Sequence[float] = EPSILONS) -> TuneResult:
    """Best (alpha, gamma, mu, eps) by F1 on these (training) records.

    gold: the gold pairs among record_ids (global ids, i < j) - TRAINING data only.
    """
    record_ids = list(record_ids)
    local = {r: k for k, r in enumerate(record_ids)}
    gold_local = {(min(local[i], local[j]), max(local[i], local[j])) for i, j in gold}
    li, lj, idx = _local_edges(record_ids, candidates, cache)
    table = []
    for alpha in alphas:
        for gamma in gammas:
            for mu in mus:
                d = distances(cache, idx, alpha, gamma, mu)
                merges = merge_sequence(len(record_ids), zip(li.tolist(), lj.tolist(), d.tolist()),
                                        max_eps=max(epsilons))
                for eps, _, _, f1 in f1_per_eps(merges, gold_local, epsilons):
                    table.append((Params(alpha, gamma, mu, eps), f1))
    best_f1 = max(f1 for _, f1 in table)
    best = min((p for p, f1 in table if f1 == best_f1), key=_tie_key)
    return TuneResult(best, best_f1, table)


def predict(record_ids: Sequence[int], candidates: np.ndarray, cache: dict,
            params: Params) -> set[tuple[int, int]]:
    """Predicted duplicate pairs (global record ids) with fixed parameters."""
    record_ids = list(record_ids)
    li, lj, idx = _local_edges(record_ids, candidates, cache)
    d = distances(cache, idx, params.alpha, params.gamma, params.mu)
    clusters = cluster(len(record_ids), zip(li.tolist(), lj.tolist(), d.tolist()), params.eps)
    return {(min(record_ids[a], record_ids[b]), max(record_ids[a], record_ids[b]))
            for a, b in predicted_pairs(clusters)}
