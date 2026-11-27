"""Central configuration: every tunable constant of the project lives here.

Other modules import from this file instead of hard-coding numbers, so an
experiment is fully described by (this file, the code version, the data).

Design decisions, fixed before any test-set result was seen:
  * Gold labels: exact modelIDs as given in the data (comparable with
    MSMP / MSMP+). The policies "casefold" and "alnum" are implemented for
    optional sensitivity checks only.
  * Pair universe: all unordered pairs of listings, same-shop pairs included
    (the data contain 12 same-shop duplicate pairs).
  * MinHash signature length n = 120; LSH grid = every (b, r) with b * r = n.
  * 20 bootstraps.
  * Verifier: one logistic regression per bootstrap, fitted on pairs of
    training records chosen independently of LSH, identical for every
    representation; only the threshold tau is re-tuned per (representation, b, r).
  * No frequent-shingle filtering.
  * Headline operating point: within each bootstrap and representation, the
    (b, r) with the highest TRAINING F1 among settings whose TRAINING fraction
    of comparisons is <= 5%; ties -> lower training fraction; if no setting
    qualifies -> the strictest setting (largest r).
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_ZIP: Path = DATA_DIR / "TVs-all-merged.zip"  # place the downloaded zip here
DATA_JSON_NAME: str = "TVs-all-merged.json"  # file name inside the zip
DATA_JSON: Path = DATA_DIR / DATA_JSON_NAME  # used instead if already extracted
DATA_URL: str = "https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip"

# Record IDs are a seeded shuffle of file order. The JSON file is grouped by
# modelID (duplicates are adjacent), so file-order IDs would encode the gold
# groups in ID adjacency.
RECORD_ID_SEED: int = 20_261_124

# featuresMap keys that are the modelID under another name (TheNerds only).
# They are dropped at load time and never reach the predictor side.
LEAKY_FEATURE_KEYS: frozenset[str] = frozenset({"Product Model:", "Manufacturer Part Number:"})

# record_id assignment: a seeded permutation of the listings. The JSON file is
# grouped by modelID, so file order would give duplicates consecutive ids.
RECORD_ID_SEED: int = 2026

# featuresMap keys that ARE the modelID under another name (TheNerds: 20/20
# records). The loader drops them so they can never reach a predictor. Free-text
# fields that merely mention the model number (e.g. Best Buy "Meta Title") are
# kept, like titles; review them before using specification values as features.
LEAKY_FEATURE_KEYS: frozenset[str] = frozenset({"Product Model:", "Manufacturer Part Number:"})

RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
METRICS_CSV: Path = RESULTS_DIR / "metrics.csv"

# ---------------------------------------------------------------------------
# Gold labels and pair universe (evaluation only -- never prediction input)
# ---------------------------------------------------------------------------
LABEL_POLICIES: tuple[str, ...] = ("exact", "casefold", "alnum")
LABEL_POLICY: str = "exact"  # main results

PAIR_UNIVERSES: tuple[str, ...] = ("all", "cross_shop")
PAIR_UNIVERSE: str = "all"  # cross_shop is supported by the code but not reported

# ---------------------------------------------------------------------------
# Representations
# ---------------------------------------------------------------------------
CHAR_K_VALUES: tuple[int, ...] = (3, 4, 5)
REPRESENTATIONS: tuple[str, ...] = ("words",) + tuple(f"char{k}" for k in CHAR_K_VALUES)

# ---------------------------------------------------------------------------
# MinHash
# ---------------------------------------------------------------------------
SIGNATURE_LENGTH: int = 120  # n; 120 has 16 divisors -> 16 (b, r) settings
MERSENNE_PRIME: int = 2**61 - 1  # modulus p of h_j(x) = (a_j * x + b_j) mod p

# The MinHash hash-function seed is derived from the bootstrap seed, so the
# spread across bootstraps includes hashing randomness. All representations in
# one bootstrap share the same seed (common random numbers -> paired
# comparisons). The offset keeps these seeds disjoint from the bootstrap seeds.
MINHASH_SEED_OFFSET: int = 1_000_000


def minhash_seed(bootstrap_seed: int) -> int:
    """MinHash seed used within the bootstrap with seed ``bootstrap_seed``."""
    return MINHASH_SEED_OFFSET + bootstrap_seed


# ---------------------------------------------------------------------------
# LSH banding
# ---------------------------------------------------------------------------
def band_grid(n: int = SIGNATURE_LENGTH) -> tuple[tuple[int, int], ...]:
    """All (b, r) with b * r == n, ordered from loosest (r=1) to strictest (r=n)."""
    return tuple((n // r, r) for r in range(1, n + 1) if n % r == 0)


BAND_GRID: tuple[tuple[int, int], ...] = band_grid(SIGNATURE_LENGTH)


def lsh_threshold(b: int, r: int) -> float:
    """Approximate S-curve midpoint (1/b)^(1/r); NOT a hard cut-off."""
    return (1.0 / b) ** (1.0 / r)


# Warn when one LSH bucket holds more than this share of the products. Such a
# setting is close to brute force (its cost grows with bucket_size^2). It
# happens legitimately for r <= 2: almost every title contains common shingles
# such as "inch" or "hdtv", which then often hold the minimum hash value.
LARGE_BUCKET_WARN_FRACTION: float = 0.5

# ---------------------------------------------------------------------------
# Bootstrap evaluation
# ---------------------------------------------------------------------------
N_BOOTSTRAPS: int = 20
BOOTSTRAP_SEEDS: tuple[int, ...] = tuple(range(N_BOOTSTRAPS))

# Headline operating point (rule fixed before any test result was seen)
HEADLINE_MAX_TRAIN_FRACTION: float = 0.05

# Fractions of comparisons at which representations are compared in the summary
# table (interpolated in log-fraction between grid points).
REPORT_FRACTIONS: tuple[float, ...] = (0.05, 0.10)

# ---------------------------------------------------------------------------
# Verifier (logistic regression on pair features)
# ---------------------------------------------------------------------------
# All features are computed from predictor-visible data (normalized title,
# shop, the shop's brand field). The same fitted verifier scores the candidates
# of EVERY representation, so differences between representations come from
# LSH alone.
VERIFIER_FEATURES: tuple[str, ...] = (
    "jaccard_words",
    "jaccard_char3",
    "jaccard_char4",
    "jaccard_char5",
    "model_match",      # shared model-like token (or one is a prefix of the other)
    "model_conflict",   # both have model-like tokens, none match
    "brand_conflict",   # both brands known and different
    "size_conflict",    # both screen sizes known and > SIZE_TOLERANCE_INCH apart
    "same_shop",        # both listings from the same shop (learned weight, not a rule)
)
CONFLICT_FEATURES: tuple[str, ...] = ("model_conflict", "brand_conflict", "size_conflict")
USE_CONFLICT_FEATURES: bool = True  # False -> ablation without the three conflict features

# Which training pairs the logistic regression is fitted on:
#   "all"     : every pair of training records (~528k pairs, ~159 duplicates)
#   "sampled" : all training duplicates + VERIFIER_NEGATIVES_PER_POSITIVE random non-duplicates
VERIFIER_TRAINING_PAIRS: str = "all"
VERIFIER_NEGATIVES_PER_POSITIVE: int = 20
VERIFIER_C: float = 1.0  # inverse L2 regularisation strength of the logistic regression

# Parsing rules used by the features
SIZE_TOLERANCE_INCH: float = 0.6   # 31.5" vs 32" (same TV, two shops) is not a conflict
MODEL_TOKEN_MIN_LEN: int = 5       # model-like token: letters AND digits, at least this long
MODEL_PREFIX_MIN_LEN: int = 6      # prefix match only if the shorter token is at least this long
BRAND_FIELD_KEYS: tuple[str, ...] = ("Brand", "Brand Name", "Brand Name:")

# The threshold tau is not on a grid: every distinct training-candidate score
# is tried (exact maximisation of training F1); ties -> the higher threshold.

# ---------------------------------------------------------------------------
# Diagnostics (exploratory scripts only, never used for tuning)
# ---------------------------------------------------------------------------
DIAG_SEED: int = 0
DIAG_NEGATIVE_SAMPLE: int = 20_000

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
FIG_WIDTH_CM: float = 12.0  # one LNCS text column


def validate() -> None:
    """Raise ValueError if the configuration is internally inconsistent."""
    if LABEL_POLICY not in LABEL_POLICIES:
        raise ValueError("unknown label policy")
    if PAIR_UNIVERSE not in PAIR_UNIVERSES:
        raise ValueError("unknown pair universe")
    if any(b * r != SIGNATURE_LENGTH for b, r in BAND_GRID):
        raise ValueError("every (b, r) in BAND_GRID must satisfy b * r == SIGNATURE_LENGTH")
    if N_BOOTSTRAPS < 5 or len(set(BOOTSTRAP_SEEDS)) != N_BOOTSTRAPS:
        raise ValueError("need at least 5 bootstraps with distinct seeds")
    if set(BOOTSTRAP_SEEDS) & {minhash_seed(s) for s in BOOTSTRAP_SEEDS}:
        raise ValueError("MinHash seeds must not collide with bootstrap seeds")
    if not 0.0 < HEADLINE_MAX_TRAIN_FRACTION <= 1.0:
        raise ValueError("HEADLINE_MAX_TRAIN_FRACTION must be in (0, 1]")
    if any(k < 1 for k in CHAR_K_VALUES):
        raise ValueError("invalid k values")
    if MERSENNE_PRIME != 2**61 - 1:
        raise ValueError("MinHash modulus must be the Mersenne prime 2^61 - 1")
