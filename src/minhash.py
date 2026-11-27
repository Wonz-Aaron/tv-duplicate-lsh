"""MinHash signatures, implemented from scratch (Step 5).

For product i with feature set S_i and hash functions h_1..h_n,

    M[j, i] = min_{x in S_i} h_j(x),     h_j(x) = (a_j * x + b_j) mod p,

with p = 2^61 - 1 (a Mersenne prime). Columns are products, as in the lecture.
Two columns agree in row j with probability ~ Jaccard(S_A, S_B), so the share
of agreeing rows estimates Jaccard. No permutations are stored: the hash
functions play the role of random row orders.

Design choices
--------------
1. Feature -> integer: a stable hash (blake2b, 8-byte digest, reduced mod p),
   NOT a sorted vocabulary and NEVER Python's hash() (salted per process).
   With a stable hash a product's signature depends only on its own features
   and the seed, not on which other products are loaded. So the signatures of
   the train and test subsets of a bootstrap are the same columns as for the
   full data, and new products can be hashed without re-indexing. 64-bit
   digests make collisions negligible (~1e-12 for a few thousand features).
2. No overflow: a_j * x can reach 2^122, far beyond 64 bits. ``_mulmod`` splits
   both operands into 32-bit halves and uses 2^61 = 1 (mod p), so every
   intermediate stays below 2^64 in uint64. NumPy wraps uint64 arrays SILENTLY
   on overflow, so correctness is tested against exact Python integers
   (``signatures_reference``).
3. Because a_j != 0 and p is prime, each h_j is a bijection on [0, p): two
   DIFFERENT feature ids never get the same hash value. Disjoint sets therefore
   never agree in any row (barring a 64-bit id collision).
4. Seeds: the a's and b's come from two child streams of SeedSequence(seed),
   so the first n functions are identical whatever the signature length.
   (n = 50 is a prefix of n = 400.)
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import numpy as np

from src import config

P = config.MERSENNE_PRIME  # 2^61 - 1
_P64 = np.uint64(P)
_MASK32 = np.uint64(0xFFFFFFFF)
_MASK29 = np.uint64((1 << 29) - 1)
_U = np.uint64


# ---------------------------------------------------------------------------
# Stable feature ids
# ---------------------------------------------------------------------------
def feature_id(feature: str) -> int:
    """Stable integer id in [0, p) for a feature string (same on every machine/run)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % P


# ---------------------------------------------------------------------------
# Hash-function coefficients
# ---------------------------------------------------------------------------
def hash_coefficients(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (a, b) of n hash functions: a_j in [1, p), b_j in [0, p)."""
    if n < 1:
        raise ValueError("need at least one hash function")
    rng_a, rng_b = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    a = rng_a.integers(1, P, size=n, dtype=np.uint64)
    b = rng_b.integers(0, P, size=n, dtype=np.uint64)
    return a, b


# ---------------------------------------------------------------------------
# Arithmetic mod p = 2^61 - 1 in uint64
# ---------------------------------------------------------------------------
def _fold(v: np.ndarray) -> np.ndarray:
    """Reduce v < 2^64 to [0, p): uses 2^61 = 1 (mod p)."""
    v = (v & _P64) + (v >> _U(61))  # now < 2^61 + 8
    return np.where(v >= _P64, v - _P64, v)


def _mulmod(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(a * x) mod p for uint64 arrays with a, x < p (broadcasting allowed).

    a = a1*2^32 + a0, x = x1*2^32 + x0 with a1, x1 < 2^29 and a0, x0 < 2^32:
      a*x = a1*x1*2^64 + (a1*x0 + a0*x1)*2^32 + a0*x0
    and mod p: 2^64 = 8, and mid*2^32 = mid_hi*2^61 + mid_lo*2^32 = mid_hi + mid_lo*2^32
    where mid = mid_hi*2^29 + mid_lo. Every term below is < 2^61 (or 2^64 for a0*x0,
    which is folded first), so the sum stays < 2^63.
    """
    a1, a0 = a >> _U(32), a & _MASK32
    x1, x0 = x >> _U(32), x & _MASK32
    high = (a1 * x1) << _U(3)                 # a1*x1*2^64 = 8*a1*x1  (< 2^61)
    mid = a1 * x0 + a0 * x1                   # < 2^62
    mid_part = (mid >> _U(29)) + ((mid & _MASK29) << _U(32))  # < 2^33 + 2^61
    low = _fold(a0 * x0)                      # a0*x0 < 2^64, folded to < p
    return _fold(high + mid_part + low)       # sum < 2^63


def _hash_values(a: np.ndarray, b: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """h_j(x) = (a_j * x + b_j) mod p for all j and all ids: shape (n, len(ids))."""
    ax = _mulmod(a[:, None], ids[None, :])
    return _fold(ax + b[:, None])  # ax, b < p, so the sum < 2^62


# ---------------------------------------------------------------------------
# Signatures
# ---------------------------------------------------------------------------
def signatures(feature_sets: Sequence[Iterable[str]], n: int, seed: int) -> np.ndarray:
    """MinHash signature matrix of shape (n, num_products), dtype uint64.

    Column i is the signature of feature_sets[i]. Raises ValueError for an
    empty feature set (MinHash is undefined for it; titles are never empty).
    """
    a, b = hash_coefficients(n, seed)

    # Hash each DISTINCT feature once, then gather per product.
    vocab: dict[str, int] = {}
    flat_cols: list[int] = []
    offsets: list[int] = []
    for i, fs in enumerate(feature_sets):
        offsets.append(len(flat_cols))
        before = len(flat_cols)
        for f in fs:
            flat_cols.append(vocab.setdefault(f, len(vocab)))
        if len(flat_cols) == before:
            raise ValueError(f"feature set {i} is empty; MinHash is undefined for it")
    if not offsets:
        return np.empty((n, 0), dtype=np.uint64)

    ids = np.fromiter((feature_id(f) for f in vocab), dtype=np.uint64, count=len(vocab))
    vocab_hashes = _hash_values(a, b, ids)          # (n, |vocab|)
    cols = np.asarray(flat_cols, dtype=np.intp)
    starts = np.asarray(offsets, dtype=np.intp)

    sig = np.empty((n, len(offsets)), dtype=np.uint64)
    for j in range(n):  # one row at a time keeps memory at O(total features)
        sig[j] = np.minimum.reduceat(vocab_hashes[j, cols], starts)
    return sig


def estimate_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Share of signature rows on which two products agree (estimates Jaccard)."""
    sig_a, sig_b = np.asarray(sig_a), np.asarray(sig_b)
    if sig_a.shape != sig_b.shape or sig_a.ndim != 1:
        raise ValueError("expected two 1-D signatures of equal length")
    return float(np.mean(sig_a == sig_b))


# ---------------------------------------------------------------------------
# Exact reference implementation (pure Python integers) -- for tests only
# ---------------------------------------------------------------------------
def signatures_reference(id_sets: Sequence[Iterable[int]], a: Sequence[int], b: Sequence[int],
                         p: int = P) -> list[list[int]]:
    """Slow, obviously-correct version on integer ids: result[j][i] = min_x (a_j x + b_j) mod p.

    Python integers never overflow, so this is the ground truth for ``signatures``.
    Any modulus p can be used (e.g. p = 5 for a hand-worked example).
    """
    return [[min((int(aj) * int(x) + int(bj)) % p for x in s) for s in id_sets]
            for aj, bj in zip(a, b)]
