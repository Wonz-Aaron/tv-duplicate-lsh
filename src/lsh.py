"""LSH banding and candidate-pair generation, implemented from scratch (Step 6).

The (n x N) MinHash signature matrix is cut into b bands of r consecutive rows
(b * r == n is required). In each band, products whose r band values are ALL
equal fall in the same bucket. A pair of products is a candidate if it shares
a bucket in AT LEAST ONE band; pairs found in several bands count once.

Bucketing compares the full r-value band vector exactly (``np.unique`` over
rows of the band). This is what the lecture calls "enough buckets that a
bucket match means identical band entries": there are no accidental bucket
collisions, and no ambiguous encodings such as joining digits ("1","23" vs
"12","3"). Each band is bucketed separately, so equal vectors in DIFFERENT
bands never meet (the band index acts as a namespace).

For an ideal MinHash, P(candidate | Jaccard s) = 1 - (1 - s^r)^b.

Pairs are returned as (i, j) with i < j in terms of global record_ids, so the
same code works for the full data and for bootstrap train/test subsets.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from src import config

log = logging.getLogger(__name__)

Pair = tuple[int, int]

_DEDUP_CHUNK = 8_000_000  # buffered pair codes (64 MB) before de-duplicating


@dataclass(frozen=True)
class BucketStats:
    """What happened inside the buckets (all bands together)."""

    n_bands: int
    max_bucket_size: int
    size_counts: dict[int, int] = field(default_factory=dict)  # size (>= 2) -> number of buckets
    pairs_emitted: int = 0  # sum of C(size, 2) over buckets, before de-duplication across bands


def _bucket_groups(block: np.ndarray) -> list[np.ndarray]:
    """Column indices per bucket (only buckets with >= 2 members) for one band (r x N)."""
    rows = np.ascontiguousarray(block.T)  # one row per product: its r band values
    _, labels = np.unique(rows, axis=0, return_inverse=True)  # exact equality of whole vectors
    labels = labels.ravel()
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    starts = np.flatnonzero(np.r_[True, sorted_labels[1:] != sorted_labels[:-1]])
    ends = np.r_[starts[1:], len(order)]
    return [order[s:e] for s, e in zip(starts, ends) if e - s >= 2]


def candidate_pair_array(
    signatures: np.ndarray, b: int, r: int, record_ids: Sequence[int] | None = None
) -> tuple[np.ndarray, BucketStats]:
    """Candidate pairs as an (k, 2) int64 array, rows (i, j) with i < j, sorted, unique.

    Column c of ``signatures`` belongs to record ``record_ids[c]`` (default: c).
    """
    n, n_products = signatures.shape
    if b < 1 or r < 1 or b * r != n:
        raise ValueError(f"need b * r == n; got b={b}, r={r}, n={n}")
    ids = np.arange(n_products) if record_ids is None else np.asarray(record_ids, dtype=np.int64)
    if ids.shape != (n_products,) or len(np.unique(ids)) != n_products:
        raise ValueError("record_ids must be unique, one per signature column")
    if n_products < 2:
        return np.empty((0, 2), dtype=np.int64), BucketStats(b, n_products)

    # Local pair (i, j), i < j, is encoded as the integer i * N + j. Within one band
    # each pair occurs at most once (buckets partition the products); across bands
    # duplicates are removed with np.unique once the buffer is large (cheaper than
    # de-duplicating after every band when buckets are huge, e.g. r = 1).
    codes = np.empty(0, dtype=np.int64)
    buffer: list[np.ndarray] = []
    buffered = 0
    size_counts: Counter[int] = Counter()
    max_size, emitted = 1 if n_products else 0, 0
    for band in range(b):
        for members in _bucket_groups(signatures[band * r : (band + 1) * r]):
            m = len(members)
            size_counts[m] += 1
            max_size = max(max_size, m)
            emitted += m * (m - 1) // 2
            iu, ju = np.triu_indices(m, k=1)
            buffer.append(members[iu].astype(np.int64) * n_products + members[ju])
            buffered += len(iu)
        if buffered > _DEDUP_CHUNK or band == b - 1:
            codes = np.unique(np.concatenate([codes, *buffer]))
            buffer, buffered = [], 0

    stats = BucketStats(b, max_size, dict(sorted(size_counts.items())), emitted)
    if n_products and max_size > config.LARGE_BUCKET_WARN_FRACTION * n_products:
        log.warning("LSH b=%d r=%d: a bucket holds %d of %d products (%.0f%%)",
                    b, r, max_size, n_products, 100 * max_size / n_products)

    gi, gj = ids[codes // n_products], ids[codes % n_products]
    pairs = np.stack([np.minimum(gi, gj), np.maximum(gi, gj)], axis=1)
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return pairs, stats


def candidate_pairs(signatures: np.ndarray, b: int, r: int,
                    record_ids: Sequence[int] | None = None) -> set[Pair]:
    """Candidate pairs as a set of (i, j) record_id tuples with i < j."""
    pairs, _ = candidate_pair_array(signatures, b, r, record_ids)
    return {(int(i), int(j)) for i, j in pairs}


def candidate_probability(s: float | np.ndarray, b: int, r: int) -> float | np.ndarray:
    """Theoretical P(candidate) = 1 - (1 - s^r)^b for Jaccard s."""
    return 1.0 - (1.0 - np.asarray(s, dtype=float) ** r) ** b
