"""Candidate verifier (Step 8): decides which LSH candidate pairs are duplicates.

Pipeline per bootstrap
----------------------
1. ``record_attributes(records)``: per-record, predictor-visible attributes
   (feature sets of all four representations, brand, screen size, model-like
   tokens, shop). Uses titles, the shop and the shop's brand field only.
2. ``Verifier().fit(attrs, train_ids, gold)``: logistic regression on pair
   features of TRAINING pairs. These pairs are chosen independently of LSH, so
   ONE fitted verifier serves every representation. ``fit`` is the only place
   that receives gold labels.
3. ``tune_tau(train_candidates, train_scores, G_train)``: per LSH setting, the
   score threshold that maximises F1 on the training data. Training duplicates
   that LSH missed count as false negatives, exactly as at test time.
4. At test time: ``score`` the test candidates, ``predict`` with the frozen tau.

Pair features (see config.VERIFIER_FEATURES)
--------------------------------------------
jaccard_words / char3 / char4 / char5: exact Jaccard of the normalized titles.
model_match: the titles share a model-like token (letters + digits, >= 5 chars,
    not a unit such as 1080p/120hz/46inch), or one token is a prefix of the
    other (pn64f5300af / pn64f5300afxza). Model-like tokens are used ONLY here,
    in the final decision, never in LSH.
model_conflict: both titles have model-like tokens but none match.
brand_conflict: both brands known and different. Brand = first title token if
    it has no digit, else the first word of the shop's brand field.
size_conflict: both screen sizes known and more than SIZE_TOLERANCE_INCH apart.
same_shop: both listings come from the same shop. A learned weight, not a
    rule: 12 true duplicates are same-shop pairs, so they stay possible.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from src import config
from src.data_loader import true_pairs
from src.normalize import normalize_title
from src.representations import feature_sets

Pair = tuple[int, int]

_UNIT_TOKEN = re.compile(r"^\d+(?:\.\d+)?(?:inch|hz|p|i|k)$")
_SIZE = re.compile(r"\b(\d+(?:\.\d+)?)inch\b")
_HAS_LETTER, _HAS_DIGIT = re.compile(r"[a-z]"), re.compile(r"\d")


# ---------------------------------------------------------------------------
# Per-record attributes (predictor-visible only)
# ---------------------------------------------------------------------------
def parse_brand(normalized_title: str, features: Mapping[str, str]) -> str | None:
    first = normalized_title.split()[0] if normalized_title else ""
    if first and not _HAS_DIGIT.search(first):
        return first
    for key in config.BRAND_FIELD_KEYS:
        value = normalize_title(features.get(key, "")) if features.get(key) else ""
        if value:
            return value.split()[0]
    return None


def parse_size(normalized_title: str) -> float | None:
    m = _SIZE.search(normalized_title)
    return float(m.group(1)) if m else None


def model_tokens(normalized_title: str) -> frozenset[str]:
    return frozenset(
        w for w in normalized_title.split()
        if len(w) >= config.MODEL_TOKEN_MIN_LEN and _HAS_LETTER.search(w) and _HAS_DIGIT.search(w)
        and not _UNIT_TOKEN.match(w)
    )


def models_match(a: frozenset[str], b: frozenset[str]) -> bool:
    if a & b:
        return True
    return any(
        min(len(x), len(y)) >= config.MODEL_PREFIX_MIN_LEN and (x.startswith(y) or y.startswith(x))
        for x in a for y in b
    )


@dataclass(frozen=True)
class RecordAttributes:
    sets: dict[str, tuple[frozenset[str], ...]]  # representation -> feature set per record_id
    brand: tuple[str | None, ...]
    size: tuple[float | None, ...]
    models: tuple[frozenset[str], ...]
    shop: tuple[str, ...]


def record_attributes(records: Sequence) -> RecordAttributes:
    """Attributes indexed by record_id. Reads title, shop and the brand field only."""
    if [r.record_id for r in records] != list(range(len(records))):
        raise ValueError("records must be ordered by record_id 0..N-1")
    titles = [normalize_title(r.title) for r in records]
    return RecordAttributes(
        sets={name: feature_sets(titles, name) for name in config.REPRESENTATIONS},
        brand=tuple(parse_brand(t, r.features) for t, r in zip(titles, records)),
        size=tuple(parse_size(t) for t in titles),
        models=tuple(model_tokens(t) for t in titles),
        shop=tuple(r.shop for r in records),
    )


# ---------------------------------------------------------------------------
# Pair features
# ---------------------------------------------------------------------------
def active_features() -> tuple[str, ...]:
    if config.USE_CONFLICT_FEATURES:
        return config.VERIFIER_FEATURES
    return tuple(f for f in config.VERIFIER_FEATURES if f not in config.CONFLICT_FEATURES)


def _jaccard_column(sets: Sequence[frozenset], I: np.ndarray, J: np.ndarray) -> np.ndarray:
    out = np.empty(len(I))
    for k, (i, j) in enumerate(zip(I.tolist(), J.tolist())):
        a, b = sets[i], sets[j]
        inter = len(a & b)
        out[k] = inter / (len(a) + len(b) - inter)
    return out


def pair_features(attrs: RecordAttributes, pairs, names: Sequence[str] | None = None) -> np.ndarray:
    """Feature matrix (len(pairs) x len(names)) for pairs of record_ids."""
    names = tuple(names or active_features())
    P = np.asarray(list(pairs) if not isinstance(pairs, np.ndarray) else pairs, dtype=np.int64).reshape(-1, 2)
    if len(P) == 0:  # e.g. a strict LSH setting that proposed no candidates
        return np.empty((0, len(names)))
    I, J = P[:, 0], P[:, 1]
    cols = {}
    for name in names:
        if name.startswith("jaccard_"):
            cols[name] = _jaccard_column(attrs.sets[name.removeprefix("jaccard_")], I, J)
        elif name in ("model_match", "model_conflict"):
            if "model_match" not in cols:
                both = np.array([bool(attrs.models[i]) and bool(attrs.models[j])
                                 for i, j in zip(I.tolist(), J.tolist())], dtype=bool)
                match = np.array([models_match(attrs.models[i], attrs.models[j])
                                  for i, j in zip(I.tolist(), J.tolist())], dtype=bool)
                cols["model_match"], cols["_model_conflict"] = match.astype(float), (both & ~match).astype(float)
            if name == "model_conflict":
                cols[name] = cols["_model_conflict"]
        elif name == "brand_conflict":
            bi, bj = [attrs.brand[i] for i in I.tolist()], [attrs.brand[j] for j in J.tolist()]
            cols[name] = np.array([x is not None and y is not None and x != y for x, y in zip(bi, bj)], dtype=float)
        elif name == "size_conflict":
            si = np.array([np.nan if attrs.size[i] is None else attrs.size[i] for i in I.tolist()])
            sj = np.array([np.nan if attrs.size[j] is None else attrs.size[j] for j in J.tolist()])
            with np.errstate(invalid="ignore"):
                cols[name] = (np.abs(si - sj) > config.SIZE_TOLERANCE_INCH).astype(float)  # NaN -> False
        elif name == "same_shop":
            cols[name] = np.array([attrs.shop[i] == attrs.shop[j] for i, j in zip(I.tolist(), J.tolist())], dtype=float)
        else:
            raise ValueError(f"unknown feature {name!r}")
    return np.column_stack([cols[n] for n in names])


def all_pairs(record_ids: Iterable[int]) -> np.ndarray:
    """Every pair (i, j), i < j, among the given records, as an (k, 2) array."""
    ids = np.array(sorted(set(record_ids)), dtype=np.int64)
    iu, ju = np.triu_indices(len(ids), k=1)
    return np.stack([ids[iu], ids[ju]], axis=1)


# ---------------------------------------------------------------------------
# The verifier
# ---------------------------------------------------------------------------
class Verifier:
    """Logistic regression on pair features; fitted on training pairs only."""

    def __init__(self, features: Sequence[str] | None = None, C: float = config.VERIFIER_C):
        self.features = tuple(features or active_features())
        self.C = C
        self.model: LogisticRegression | None = None

    def fit(self, attrs: RecordAttributes, train_ids: Iterable[int], gold: Sequence[str],
            policy: str = config.LABEL_POLICY, training_pairs: str = config.VERIFIER_TRAINING_PAIRS,
            seed: int = 0) -> "Verifier":
        """Fit on pairs of TRAINING records. The only method that sees gold labels."""
        ids = sorted(set(train_ids))
        positives = true_pairs(ids, gold, policy)
        if not positives:
            raise ValueError("no duplicate pairs among the training records")
        pairs = all_pairs(ids)
        if training_pairs == "sampled":
            pos = np.array(sorted(positives), dtype=np.int64)
            is_pos = _membership(pairs, positives)
            rng = np.random.default_rng(seed)
            neg_idx = rng.choice(np.flatnonzero(~is_pos), size=min(int((~is_pos).sum()),
                                 config.VERIFIER_NEGATIVES_PER_POSITIVE * len(pos)), replace=False)
            pairs = np.concatenate([pos, pairs[np.sort(neg_idx)]])
        elif training_pairs != "all":
            raise ValueError(f"unknown training_pairs {training_pairs!r}")
        y = _membership(pairs, positives)
        X = pair_features(attrs, pairs, self.features)
        self.model = LogisticRegression(C=self.C, max_iter=2000).fit(X, y)
        # In-sample scores of the fitting pairs: lets the harness look up the
        # scores of TRAINING candidates instead of recomputing their features.
        self.train_pairs_, self.train_scores_ = pairs, self.model.predict_proba(X)[:, 1]
        return self

    def score(self, attrs: RecordAttributes, pairs) -> np.ndarray:
        """Duplicate probability for each pair (uses no gold labels)."""
        if self.model is None:
            raise RuntimeError("fit the verifier first")
        X = pair_features(attrs, pairs, self.features)
        return self.model.predict_proba(X)[:, 1] if len(X) else np.empty(0)

    def coefficients(self) -> dict[str, float]:
        if self.model is None:
            raise RuntimeError("fit the verifier first")
        return {"intercept": float(self.model.intercept_[0])} | dict(zip(self.features, self.model.coef_[0].tolist()))


def _membership(pairs: np.ndarray, pair_set: set[Pair]) -> np.ndarray:
    return np.array([(int(i), int(j)) in pair_set for i, j in pairs], dtype=bool)


# ---------------------------------------------------------------------------
# Threshold tuning and prediction
# ---------------------------------------------------------------------------
def tune_tau(candidates, scores: np.ndarray, gold_train: set[Pair]) -> tuple[float, float]:
    """Threshold maximising TRAINING F1 = 2TP / (2TP + FP + FN).

    Every distinct candidate score is tried as threshold (predict score >= tau).
    FN includes training duplicates that LSH never proposed. Ties -> the higher
    threshold. If no threshold gives F1 > 0, tau = +inf (predict nothing).
    Returns (tau, training F1 at tau).
    """
    cands = np.asarray(list(candidates) if not isinstance(candidates, np.ndarray) else candidates,
                       dtype=np.int64).reshape(-1, 2)
    scores = np.asarray(scores, dtype=float)
    if len(cands) != len(scores):
        raise ValueError("one score per candidate pair is needed")
    if len(cands) == 0 or not gold_train:
        return float("inf"), 0.0
    is_dup = _membership(cands, gold_train)
    order = np.argsort(-scores, kind="stable")
    s_sorted, dup_sorted = scores[order], is_dup[order]
    tp = np.cumsum(dup_sorted)
    k = np.arange(1, len(s_sorted) + 1)                    # predictions if tau = s_sorted[k-1]
    last_of_value = np.r_[s_sorted[1:] != s_sorted[:-1], True]  # tau must include all tied scores
    f1 = np.where(last_of_value, 2 * tp / (k + len(gold_train)), -1.0)
    best = f1.max()
    if best <= 0:
        return float("inf"), 0.0
    idx = int(np.flatnonzero(f1 == best)[0])               # first = highest threshold among ties
    return float(s_sorted[idx]), float(best)


def predict(candidates, scores: np.ndarray, tau: float) -> set[Pair]:
    """Predicted duplicates: candidate pairs with score >= tau."""
    cands = np.asarray(list(candidates) if not isinstance(candidates, np.ndarray) else candidates,
                       dtype=np.int64).reshape(-1, 2)
    keep = np.asarray(scores, dtype=float) >= tau
    return {(int(i), int(j)) for i, j in cands[keep]}
