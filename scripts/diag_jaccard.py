"""EXPLORATORY diagnostic (Step 4): exact Jaccard per representation.

Full dataset, gold labels used for description only. NOT part of the
pipeline and NOT used to tune or choose anything (the bootstrap harness does
that on training data only).

For each representation it reports set sizes and the Jaccard distribution of
* the 399 exact-label duplicate pairs (positives),
* the 59 "label-noise" pairs that are duplicates only under the alnum policy
  (e.g. LC70LE550U vs LC-70LE550U), and
* 20,000 random non-duplicate pairs (seed config.DIAG_SEED; pairs that are
  duplicates under ANY label policy are excluded, so negatives are clean),
plus AUC = P(J_positive > J_negative), ties counted half.

Output: a table on stdout and results/figures/diag_jaccard.{png,pdf}.
Run: python -m scripts.diag_jaccard
"""

from __future__ import annotations

import numpy as np

from src import config
from src.data_loader import load_dataset, true_pairs
from src.normalize import normalize_title
from src.representations import feature_sets, jaccard

# Validated categorical palette (dataviz reference, light mode): slot 1 / slot 2.
COLOR_NEG, COLOR_POS = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    neg_sorted = np.sort(neg)
    below = np.searchsorted(neg_sorted, pos, side="left")
    equal = np.searchsorted(neg_sorted, pos, side="right") - below
    return float(np.mean((below + 0.5 * equal) / len(neg)))


def _sample_negatives(n_records: int, exclude: set, n: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    chosen: set[tuple[int, int]] = set()
    while len(chosen) < n:
        i, j = sorted(int(x) for x in rng.choice(n_records, size=2, replace=False))
        if (i, j) not in exclude:
            chosen.add((i, j))
    return sorted(chosen)


def main() -> None:
    records, gold = load_dataset()
    titles = [normalize_title(r.title) for r in records]
    ids = range(len(records))

    positives = sorted(true_pairs(ids, gold, "exact"))
    alnum = true_pairs(ids, gold, "alnum")
    noise = sorted(alnum - set(positives))
    negatives = _sample_negatives(len(records), alnum, config.DIAG_NEGATIVE_SAMPLE, config.DIAG_SEED)
    print("EXPLORATORY - full data, not used for tuning")
    print(f"{len(positives)} positive pairs, {len(noise)} label-noise pairs, {len(negatives)} random negatives\n")

    header = (f"{'repr':6} {'|set| mean':>10} {'min':>4} | {'POS p10':>7} {'p25':>5} {'med':>5} "
              f"| {'NOISE med':>9} | {'NEG p95':>7} {'p99':>5} {'max':>5} | {'AUC':>6} {'pos>neg p99':>11}")
    print(header + "\n" + "-" * len(header))

    results = {}
    for name in config.REPRESENTATIONS:
        sets = feature_sets(titles, name)
        sizes = np.array([len(s) for s in sets])
        jp = np.array([jaccard(sets[i], sets[j]) for i, j in positives])
        jn = np.array([jaccard(sets[i], sets[j]) for i, j in negatives])
        jz = np.array([jaccard(sets[i], sets[j]) for i, j in noise])
        n99 = np.quantile(jn, 0.99)
        results[name] = (sets, sizes, jp, jn)
        print(f"{name:6} {sizes.mean():10.1f} {sizes.min():4d} | {np.quantile(jp, .1):7.2f} "
              f"{np.quantile(jp, .25):5.2f} {np.median(jp):5.2f} | {np.median(jz):9.2f} | "
              f"{np.quantile(jn, .95):7.2f} {n99:5.2f} {jn.max():5.2f} | {_auc(jp, jn):6.3f} "
              f"{np.mean(jp > n99):11.1%}")

    # --- named motivating pairs (found by their normalized text) -------------
    def find(shop: str, text: str) -> int:
        return next(i for i, r in enumerate(records) if r.shop == shop and titles[i] == text)

    named = {
        "Sharp, model text only in short title": (
            find("newegg.com", "sharp lc80le650u"),
            find("bestbuy.com", "sharp aquos 80inch class led 1080p 120hz smart hdtv lc80le650u")),
        "Samsung, model suffix variant": (
            find("bestbuy.com", "samsung pn64f5300af"),
            find("newegg.com", "samsung 5300 64inch 1080p 600hz plasma hdtv pn64f5300afxza")),
    }
    print("\nNamed pairs (exact Jaccard):")
    for label, (i, j) in named.items():
        is_pos = tuple(sorted((i, j))) in set(positives)
        sims = "  ".join(f"{n}={jaccard(results[n][0][i], results[n][0][j]):.2f}" for n in config.REPRESENTATIONS)
        print(f"  {label} [{'exact positive' if is_pos else 'NOT an exact positive'}]")
        print(f"    '{titles[i]}'  vs  '{titles[j]}'\n    {sims}")

    # --- where char4 beats / loses to words, among positives ------------------
    diff = results["char4"][2] - results["words"][2]
    for heading, order in (("char4 >> words", np.argsort(-diff)[:5]), ("words >> char4", np.argsort(diff)[:5])):
        print(f"\nPositives where {heading}:")
        for k in order:
            i, j = positives[k]
            print(f"  char4={results['char4'][2][k]:.2f} words={results['words'][2][k]:.2f}  "
                  f"'{titles[i]}'  |  '{titles[j]}'")

    _plot(results)


def _plot(results) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = 1 / 2.54
    fig, axes = plt.subplots(2, 2, figsize=(config.FIG_WIDTH_CM * cm, 9.5 * cm), sharex=True, sharey=True)
    bins = np.linspace(0, 1, 41)
    for ax, name in zip(axes.flat, config.REPRESENTATIONS):
        _, sizes, jp, jn = results[name]
        for data, color, label in ((jn, COLOR_NEG, "random non-duplicates"), (jp, COLOR_POS, "duplicates")):
            ax.hist(data, bins=bins, density=True, color=color, alpha=0.25, linewidth=0)
            ax.hist(data, bins=bins, density=True, histtype="step", color=color, linewidth=1.5, label=label)
        ax.set_title(f"{name}  (mean |set| {sizes.mean():.0f})", fontsize=8, color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(TEXT_2)
        ax.tick_params(labelsize=7, colors=TEXT_2)
    for ax in axes[1]:
        ax.set_xlabel("exact Jaccard similarity", fontsize=8, color=TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel("density", fontsize=8, color=TEXT)
    axes[0, 0].legend(fontsize=7, frameon=False, labelcolor=TEXT)
    fig.suptitle("Exploratory, full data, not used for tuning", fontsize=7, color=TEXT_2, x=0.99, ha="right")
    fig.tight_layout()

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(config.FIGURES_DIR / f"diag_jaccard.{ext}", dpi=200)
    print(f"\nSaved {config.FIGURES_DIR / 'diag_jaccard.png'} (+ .pdf)")


if __name__ == "__main__":
    main()
