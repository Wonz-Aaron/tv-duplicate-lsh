"""MSM similarity components (van Bezu et al. 2015, Sect. 2, 3.2 and Algorithm 1).

Per eligible pair (different shop, not diffBrand), Algorithm 1 computes
  lines 9-31  : KVP key matching -> sim, m, w, avgSim = sim / w
  line 32     : mwPerc = mw(exMW(nmk_i), exMW(nmk_j)) on the non-matching KVPs
  line 33     : titleSim = TMWMSim(p_i, p_j, alpha, beta)
  lines 34-42 : hSim from these, with weight mu for the title
The distance is 1 - hSim (line 43); infinity for same shop / diffBrand /
non-candidates is handled by the clustering step.

Inputs are MSMP+-cleaned (MSMP+ Fig. 1: cleaning comes first).
  D9  KVP keys and values: clean(), then commas, slashes and whitespace removed
      (MSM Sect. 3.2 pre-processing).
  D10 mw(C, D) = |C & D| / |C | D| (0 if both empty); exMW = title-regex model
      words plus value-regex numbers of the values (MSMP+ Sect. 2 on HSM).
      exMW is taken from the cleaned values before the D9 pre-processing,
      because removing whitespace would glue separate numbers together.
  D11 TMWM, adapted to return a similarity (MSM Sect. 3.2); its internal
      weights W1, W2 are not given -> 0.5. "Approximately the same" = normalized
      Levenshtein distance < 0.5 (MSM Sect. 2), i.e. similarity > 0.5.
  D12 Lines 15-28 count every key pair above gamma, so m can exceed
      minFeatures. m / minFeatures is clamped to 1 in hsim (so theta1 <= 1 - mu
      and theta2 >= 0); precompute() reports how often this happens.
  D13 beta = 0 (MSM's optimum on every training set).

Nothing here reads labels: records carry no modelID or url.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from math import sqrt
from pathlib import Path
from typing import NamedTuple

import numpy as np

from src import config
from src.msmpp.brands import brand, eligible
from src.msmpp.cleaning import clean
from src.msmpp.representation import title_model_words, value_model_words

# Parameter grid (D13) and TMWM weights (D11)
ALPHAS: tuple[float, ...] = (0.5, 0.6, 0.7)
BETA: float = 0.0
GAMMAS: tuple[float, ...] = (0.6, 0.7, 0.8, 0.9)
MUS: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
EPSILONS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
TMWM_W1: float = 0.5        # weight of the cosine in the initial name similarity
TMWM_W2: float = 0.5        # weight of the model-word Levenshtein similarity in the update
APPROX_SAME: float = 0.5    # Levenshtein similarity above which two strings are "approximately the same"
Q: int = 3

CACHE_PATH: Path = config.RESULTS_DIR / "cache" / "msm_components.npz"

_PAD_START, _PAD_END = "\x02", "\x03"   # dummy characters; never occur in the data
_KVP_DROP = re.compile(r"[,/\s]+")


# ---------------------------------------------------------------------------
# q-gram similarity (MSM Sect. 3.2)
# ---------------------------------------------------------------------------
def preprocess_kvp(text: str) -> str:
    """D9: MSMP+ cleaning, then remove commas, slashes and whitespace."""
    return _KVP_DROP.sub("", clean(text))


def qgrams(s: str, q: int = Q) -> Counter:
    """Overlapping q-grams of s, padded with q-1 dummy characters at both ends."""
    p = _PAD_START * (q - 1) + s + _PAD_END * (q - 1)
    return Counter(p[k:k + q] for k in range(len(p) - q + 1))


def qgram_sim_counts(c1: Counter, c2: Counter) -> float:
    n1, n2 = sum(c1.values()), sum(c2.values())
    distance = sum(abs(c1[g] - c2[g]) for g in c1.keys() | c2.keys())
    return (n1 + n2 - distance) / (n1 + n2)


def qgram_sim(s1: str, s2: str) -> float:
    """(n1 + n2 - qGramDistance) / (n1 + n2); qGramDistance = sum of |count differences|."""
    return qgram_sim_counts(qgrams(s1), qgrams(s2))


# ---------------------------------------------------------------------------
# TMWM (MSM Sect. 2 and 3.2)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def lv_sim(a: str, b: str) -> float:
    """Normalized Levenshtein similarity 1 - lev(a, b) / max(|a|, |b|)."""
    if a == b:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return 1.0 - prev[-1] / max(len(a), len(b))


def avg_lv_sim(pairs: Sequence[tuple[str, str]]) -> float:
    """Length-weighted mean Levenshtein similarity over string pairs."""
    num = sum((len(a) + len(b)) * lv_sim(a, b) for a, b in pairs)
    den = sum(len(a) + len(b) for a, b in pairs)
    return num / den if den else 0.0


def _split_mw(mw: str) -> tuple[str, str]:
    """(non-numeric part, numeric part) of a model word."""
    return re.sub(r"\d", "", mw), re.sub(r"\D", "", mw)


class TitleInfo(NamedTuple):
    tokens: tuple[str, ...]           # words of the cleaned title (tokens with a letter or digit)
    counts: Counter                   # word-count vector
    norm: float
    model_words: tuple[tuple[str, str, str], ...]   # (model word, non-numeric, numeric)


def title_info(title: str) -> TitleInfo:
    t = clean(title)
    tokens = tuple(w for w in t.split() if re.search(r"[a-z0-9]", w))
    counts = Counter(tokens)
    mws = tuple((mw, *_split_mw(mw)) for mw in sorted(title_model_words(t)))
    return TitleInfo(tokens, counts, sqrt(sum(c * c for c in counts.values())), mws)


def title_cosine(a: TitleInfo, b: TitleInfo) -> float:
    if not a.norm or not b.norm:
        return 0.0
    return sum(c * b.counts[w] for w, c in a.counts.items()) / (a.norm * b.norm)


def tmwm_below_alpha(a: TitleInfo, b: TitleInfo, cos: float, beta: float = BETA) -> float:
    """TMWM steps 2-5, used when the cosine does not exceed alpha."""
    matching = []
    for x, x_non, x_num in a.model_words:
        for y, y_non, y_num in b.model_words:
            if lv_sim(x_non, y_non) > APPROX_SAME:
                if x_num != y_num:
                    return -1.0                                   # step 2: same kind, other number
                matching.append((x, y))
    name_sim = TMWM_W1 * cos + (1 - TMWM_W1) * avg_lv_sim(
        [(u, v) for u in a.tokens for v in b.tokens])            # step 3
    if matching:                                                  # step 4
        name_sim = TMWM_W2 * avg_lv_sim(matching) + (1 - TMWM_W2) * name_sim
    return name_sim if name_sim > beta else -1.0                  # step 5


def tmwm(title_i: str, title_j: str, alpha: float, beta: float = BETA) -> float:
    """Adapted TMWM similarity: 1, a similarity in (beta, 1], or -1 (not used)."""
    a, b = title_info(title_i), title_info(title_j)
    cos = title_cosine(a, b)
    if cos > alpha:
        return 1.0                                                # step 1
    return tmwm_below_alpha(a, b, cos, beta)


# ---------------------------------------------------------------------------
# KVP part (Algorithm 1, lines 9-32)
# ---------------------------------------------------------------------------
def ex_mw(value: str) -> frozenset[str]:
    """D10: model words of one (cleaned) value: title-regex words and value-regex numbers."""
    return frozenset(title_model_words(value) | value_model_words(value))


class Components(NamedTuple):
    avg_sim: float
    m: int
    w: float
    mw_perc: float
    min_features: int


def jaccard(c: set, d: set) -> float:
    return len(c & d) / len(c | d) if (c or d) else 0.0


def msm_components(features_i: dict, features_j: dict, gamma: float) -> Components:
    """Algorithm 1 lines 9-32 for one pair of featuresMaps (raw strings)."""
    kvp_i = [(preprocess_kvp(k), preprocess_kvp(v), ex_mw(clean(v))) for k, v in features_i.items()]
    kvp_j = [(preprocess_kvp(k), preprocess_kvp(v), ex_mw(clean(v))) for k, v in features_j.items()]
    sim = m = w = 0
    nmk_i, nmk_j = set(range(len(kvp_i))), set(range(len(kvp_j)))
    for qi, (key_q, val_q, _) in enumerate(kvp_i):               # line 15
        for ri, (key_r, val_r, _) in enumerate(kvp_j):           # line 16
            key_sim = qgram_sim(key_q, key_r)                    # line 17
            if key_sim > gamma:                                  # line 18
                sim += key_sim * qgram_sim(val_q, val_r)         # lines 19-21
                m += 1                                           # line 22
                w += key_sim                                     # line 23
                nmk_i.discard(qi)                                # line 24
                nmk_j.discard(ri)                                # line 25
    avg_sim = sim / w if w > 0 else 0.0                          # lines 29-31
    mw_i = set().union(*(kvp_i[k][2] for k in nmk_i))
    mw_j = set().union(*(kvp_j[k][2] for k in nmk_j))
    return Components(avg_sim, m, w, jaccard(mw_i, mw_j),       # line 32
                      min(len(kvp_i), len(kvp_j)))


def hsim(avg_sim, m, mw_perc, min_features, title_sim, mu):
    """Algorithm 1 lines 34-42. Works on scalars and on numpy arrays.

    D12: m / minFeatures is clamped to 1.
    """
    ratio = np.minimum(np.asarray(m, dtype=float) / np.asarray(min_features, dtype=float), 1.0)
    title_sim = np.asarray(title_sim, dtype=float)
    no_title = title_sim == -1.0
    theta1 = np.where(no_title, ratio, (1 - mu) * ratio)                 # lines 35 / 39
    theta2 = np.where(no_title, 1 - theta1, 1 - mu - theta1)             # lines 36 / 40
    h = theta1 * avg_sim + theta2 * mw_perc + np.where(no_title, 0.0, mu * title_sim)
    return h if h.ndim else float(h)


# ---------------------------------------------------------------------------
# Precompute all components for the eligible pairs of the full data set
# ---------------------------------------------------------------------------
class _Kvps(NamedTuple):
    key_ids: np.ndarray       # per KVP: id of the pre-processed key
    val_ids: np.ndarray       # per KVP: id of the pre-processed value
    mws: list                 # per KVP: exMW of the value


def precompute(records: Sequence, verbose: bool = True) -> dict[str, np.ndarray]:
    """Components and titleSim for every eligible pair, every gamma and every alpha.

    Uses only titles, featuresMaps, shops and brands (no labels).
    """
    t_start = time.perf_counter()
    shops = [r.shop for r in records]
    brands = [brand(r) for r in records]
    n = len(records)
    iu, ju = np.triu_indices(n, k=1)
    pairs = np.stack([iu, ju], axis=1)
    pairs = pairs[eligible(pairs, shops, brands)].astype(np.int32)

    # distinct keys and values, with their q-gram profiles
    key_index: dict[str, int] = {}
    val_index: dict[str, int] = {}
    kvps = []
    for r in records:
        k_ids, v_ids, mws = [], [], []
        for k, v in r.features.items():
            k_ids.append(key_index.setdefault(preprocess_kvp(k), len(key_index)))
            v_ids.append(val_index.setdefault(preprocess_kvp(v), len(val_index)))
            mws.append(ex_mw(clean(v)))
        kvps.append(_Kvps(np.array(k_ids), np.array(v_ids), mws))
    key_grams = [qgrams(k) for k in key_index]
    val_grams = [qgrams(v) for v in val_index]
    n_keys = len(key_grams)
    key_sim = np.array([[qgram_sim_counts(key_grams[a], key_grams[b]) for b in range(n_keys)]
                        for a in range(n_keys)])
    val_cache: dict[tuple[int, int], float] = {}

    def value_sim(a: int, b: int) -> float:
        k = (a, b) if a < b else (b, a)
        if k not in val_cache:
            val_cache[k] = qgram_sim_counts(val_grams[a], val_grams[b])
        return val_cache[k]

    infos = [title_info(r.title) for r in records]
    P, G = len(pairs), len(GAMMAS)
    out = {
        "pairs": pairs,
        "min_features": np.empty(P, dtype=np.int32),
        "avg_sim": np.empty((G, P)), "m": np.empty((G, P), dtype=np.int32),
        "w": np.empty((G, P)), "mw_perc": np.empty((G, P)),
        "title_sim": np.empty((len(ALPHAS), P)),
        "gammas": np.array(GAMMAS), "alphas": np.array(ALPHAS), "beta": np.array(BETA),
        "n_records": np.array(n),
    }
    for p, (i, j) in enumerate(pairs):
        a, b = kvps[i], kvps[j]
        K = key_sim[np.ix_(a.key_ids, b.key_ids)]
        out["min_features"][p] = min(len(a.key_ids), len(b.key_ids))
        # key pairs above the smallest gamma; value similarities computed once for all gammas
        qi0, ri0 = np.nonzero(K > GAMMAS[0])
        ks0 = K[qi0, ri0]
        vs0 = np.array([value_sim(a.val_ids[x], b.val_ids[y]) for x, y in zip(qi0, ri0)])
        for g, gamma in enumerate(GAMMAS):
            sel = ks0 > gamma
            ks, vs = ks0[sel], vs0[sel]
            w = ks.sum()
            matched_i, matched_j = set(qi0[sel].tolist()), set(ri0[sel].tolist())
            out["avg_sim"][g, p] = (ks @ vs) / w if w > 0 else 0.0
            out["m"][g, p] = len(ks)
            out["w"][g, p] = w
            out["mw_perc"][g, p] = jaccard(
                set().union(*(mw for k, mw in enumerate(a.mws) if k not in matched_i)),
                set().union(*(mw for k, mw in enumerate(b.mws) if k not in matched_j)))
        cos = title_cosine(infos[i], infos[j])
        rest = tmwm_below_alpha(infos[i], infos[j], cos) if cos <= max(ALPHAS) else 1.0
        for k, alpha in enumerate(ALPHAS):
            out["title_sim"][k, p] = 1.0 if cos > alpha else rest
        if verbose and p and p % 20_000 == 0:
            print(f"  {p:,} / {P:,} pairs ({time.perf_counter() - t_start:.0f}s)")
    out["seconds"] = np.array(time.perf_counter() - t_start)
    return out


def load_or_precompute(records: Sequence, path: Path = CACHE_PATH, verbose: bool = True) -> dict:
    """Load the cache if it matches the grid and data size; otherwise compute and save it."""
    if path.exists():
        c = dict(np.load(path))
        if (int(c["n_records"]) == len(records) and tuple(c["gammas"]) == GAMMAS
                and tuple(c["alphas"]) == ALPHAS and float(c["beta"]) == BETA):
            return c
        if verbose:
            print(f"{path} was built with another grid or data set: recomputing")
    c = precompute(records, verbose)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **c)
    return c


# ---------------------------------------------------------------------------
# Report:  python -m src.msmpp.msm_similarity
# ---------------------------------------------------------------------------
def _main() -> None:
    from src.data_loader import load_dataset

    records, _ = load_dataset()   # labels not used
    unknown = [r for r in records if brand(r) is None]
    print(f"products without a listed brand: {len(unknown)}")
    for r in unknown:
        print(f"  {r.shop:<13} {r.title[:80]}")
    if CACHE_PATH.exists():
        CACHE_PATH.unlink()      # always recompute when run as a report
    c = load_or_precompute(records)
    P = len(c["pairs"])
    total = len(records) * (len(records) - 1) // 2
    print(f"\neligible pairs: {P:,} of {total:,} ({P / total:.2%})")
    print(f"precompute: {float(c['seconds']):.0f}s; cache {CACHE_PATH} "
          f"({CACHE_PATH.stat().st_size / 1e6:.1f} MB)")
    print("\nm > minFeatures (theta1 would exceed 1 without the D12 clamp):")
    for g, gamma in enumerate(GAMMAS):
        over = c["m"][g] > c["min_features"]
        print(f"  gamma {gamma}: {over.mean():.2%} of pairs; mean m / minFeatures {np.mean(c['m'][g] / c['min_features']):.2f}")
    print("\ntitleSim per alpha: share 1 / share -1 / mean of the others")
    for k, alpha in enumerate(ALPHAS):
        ts = c["title_sim"][k]
        mid = ts[(ts != 1) & (ts != -1)]
        print(f"  alpha {alpha}: {np.mean(ts == 1):.2%} / {np.mean(ts == -1):.2%} / {mid.mean():.3f}")


if __name__ == "__main__":
    _main()
