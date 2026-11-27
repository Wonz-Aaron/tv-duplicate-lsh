"""EXPLORATORY diagnostic (Step 6): LSH banding on the full dataset.

1. For every (b, r) with b * r = 120 (char4): S-curve threshold, number of
   candidate pairs and fraction of comparisons (mean and min-max over 5
   MinHash seeds), duplicates found (of 399), largest bucket, runtime.
2. S-curve check: for four settings, the share of pairs that become candidates,
   per bin of EXACT Jaccard, against the theory 1 - (1 - s^r)^b, averaged over
   20 MinHash seeds, plus measured vs expected total candidates.

Why many seeds: each pair individually follows the S-curve, but pairs are NOT
independent. Common shingles ("inch", "hdtv") sometimes take the minimum in
all r rows of a band at once, which puts hundreds of products in one bucket.
Candidate counts therefore vary by a factor of ~3 between seeds; only the
average over many seeds matches the theory.

Full data, gold labels used for description only; NOT used to choose anything.
Run: python -m scripts.diag_lsh
"""

from __future__ import annotations

import logging
import time
from math import comb

import numpy as np

from src import config
from src.data_loader import load_dataset, true_pairs
from src.lsh import candidate_pair_array, candidate_probability
from src.minhash import signatures
from src.representations import record_feature_sets

REPR = "char4"
CURVE_SETTINGS = [(40, 3), (24, 5), (15, 8), (10, 12)]
TABLE_SEEDS = tuple(range(5))
CURVE_SEEDS = tuple(range(20))
COLOR_THEORY, COLOR_EMP = "#257de0", "#f47230"  # validated palette slots 1 / 2
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def exact_jaccard_upper(sets) -> np.ndarray:
    """Exact Jaccard of all pairs i < j (row-major upper triangle), via one matrix product."""
    vocab = {f: k for k, f in enumerate(sorted({f for s in sets for f in s}))}
    X = np.zeros((len(sets), len(vocab)), dtype=np.float32)
    for i, s in enumerate(sets):
        X[i, [vocab[f] for f in s]] = 1.0
    inter = X @ X.T  # integer counts, exact in float32 (< 2^24)
    size = X.sum(axis=1)
    iu, ju = np.triu_indices(len(sets), k=1)
    return inter[iu, ju] / (size[iu] + size[ju] - inter[iu, ju])


def main() -> None:
    logging.basicConfig(level=logging.ERROR)  # giant-bucket warnings are expected for r <= 2 here
    records, gold = load_dataset()
    N = len(records)
    sets = record_feature_sets(records, REPR)
    positives = true_pairs(range(N), gold)
    pos_codes = np.array([i * N + j for i, j in positives])
    print(f"EXPLORATORY - full data ({N} records, {comb(N, 2):,} pairs), {REPR}, n = {config.SIGNATURE_LENGTH}\n")

    sigs = [signatures(sets, config.SIGNATURE_LENGTH, seed) for seed in TABLE_SEEDS]
    print(f"Mean over {len(TABLE_SEEDS)} MinHash seeds (min-max in brackets)")
    print(f"{'b':>4} {'r':>4} {'threshold':>9} {'candidates':>28} {'fraction':>9} {'dups found':>10} "
          f"{'max bucket':>10} {'time/run':>9}")
    for b, r in config.BAND_GRID:
        counts, found, buckets, secs = [], [], [], []
        for sig in sigs:
            t0 = time.perf_counter()
            pairs, stats = candidate_pair_array(sig, b, r)
            secs.append(time.perf_counter() - t0)
            counts.append(len(pairs))
            found.append(np.isin(pos_codes, pairs[:, 0] * N + pairs[:, 1]).sum())
            buckets.append(stats.max_bucket_size)
        print(f"{b:4d} {r:4d} {config.lsh_threshold(b, r):9.3f} {np.mean(counts):11,.0f} "
              f"[{min(counts):,}-{max(counts):,}]".ljust(48) + f" {np.mean(counts) / comb(N, 2):9.4f} "
              f"{np.mean(found):6.0f}/{len(positives)} {np.mean(buckets):10.0f} {np.mean(secs):8.2f}s")

    # --- S-curve check -------------------------------------------------------
    print("\nComputing exact Jaccard for all pairs ...")
    J = exact_jaccard_upper(sets)
    iu, ju = np.triu_indices(N, k=1)
    all_codes = iu.astype(np.int64) * N + ju
    bins = np.linspace(0, 1, 21)
    which_bin = np.clip(np.digitize(J, bins) - 1, 0, len(bins) - 2)
    counts = np.bincount(which_bin, minlength=len(bins) - 1)
    centers = (bins[:-1] + bins[1:]) / 2

    mean_j = np.bincount(which_bin, weights=J, minlength=len(centers)) / np.maximum(counts, 1)
    curves = {setting: np.zeros(len(centers)) for setting in CURVE_SETTINGS}
    totals = {setting: [] for setting in CURVE_SETTINGS}
    for seed in CURVE_SEEDS:
        sig = signatures(sets, config.SIGNATURE_LENGTH, seed)
        for b, r in CURVE_SETTINGS:
            pairs, _ = candidate_pair_array(sig, b, r)
            is_cand = np.isin(all_codes, pairs[:, 0] * N + pairs[:, 1])
            curves[(b, r)] += np.bincount(which_bin, weights=is_cand, minlength=len(centers)) / np.maximum(counts, 1)
            totals[(b, r)].append(len(pairs))
    curves = {k: v / len(CURVE_SEEDS) for k, v in curves.items()}

    print(f"\nTotal candidates, measured (mean of {len(CURVE_SEEDS)} seeds +- standard error) vs expected sum_pairs P(s):")
    for b, r in CURVE_SETTINGS:
        t = np.array(totals[(b, r)])
        expected = candidate_probability(J.astype(float), b, r).sum()
        print(f"  b={b:2d} r={r:2d}: {t.mean():10,.0f} +- {t.std(ddof=1) / np.sqrt(len(t)):7,.0f}   expected {expected:10,.0f}"
              f"   (single seed range {t.min():,}-{t.max():,})")

    print(f"\nP(candidate) per Jaccard bin: measured (mean of {len(CURVE_SEEDS)} seeds) vs theory averaged over the bin's pairs")
    print(f"{'J bin':>11} {'pairs':>8} " + " ".join(f"{f'b={b},r={r}':>17}" for b, r in CURVE_SETTINGS))
    for k in range(len(centers)):
        if counts[k] >= 20:
            in_bin = which_bin == k
            cells = " ".join(f"{curves[st][k]:7.3f} vs {candidate_probability(J[in_bin].astype(float), *st).mean():5.3f}"
                             for st in CURVE_SETTINGS)
            print(f"{bins[k]:.2f}-{bins[k + 1]:.2f} {counts[k]:8,d} {cells}")
    _plot(mean_j, counts, curves)


def _plot(mean_j, counts, curves) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = 1 / 2.54
    fig, axes = plt.subplots(2, 2, figsize=(config.FIG_WIDTH_CM * cm, 9.5 * cm), sharex=True, sharey=True)
    s = np.linspace(0, 1, 201)
    keep = counts >= 20
    for ax, (b, r) in zip(axes.flat, CURVE_SETTINGS):
        ax.plot(s, candidate_probability(s, b, r), color=COLOR_THEORY, linewidth=2, label="theory 1-(1-s^r)^b")
        ax.plot(mean_j[keep], curves[(b, r)][keep], "o", color=COLOR_EMP, markersize=4,
                markeredgecolor="white", markeredgewidth=0.8, label=f"measured ({len(CURVE_SEEDS)} seeds)")
        ax.set_title(f"b={b}, r={r}  (threshold {config.lsh_threshold(b, r):.2f})", fontsize=8, color=TEXT, loc="left")
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TEXT_2)
        ax.tick_params(labelsize=7, colors=TEXT_2)
    for ax in axes[1]:
        ax.set_xlabel("exact Jaccard similarity (char4)", fontsize=8, color=TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel("P(candidate)", fontsize=8, color=TEXT)
    axes[0, 0].legend(fontsize=7, frameon=False, labelcolor=TEXT, loc="lower right")
    fig.suptitle("Exploratory, full data, not used for tuning", fontsize=7, color=TEXT_2, x=0.99, ha="right")
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(config.FIGURES_DIR / f"diag_lsh_scurve.{ext}", dpi=200)
    print(f"\nSaved {config.FIGURES_DIR / 'diag_lsh_scurve.png'} (+ .pdf)")


if __name__ == "__main__":
    main()
