"""MSMP+ added to the main figures and tables, plus the replication-check figure (step M7).

Called by `python -m src.plots` when results/msmpp_metrics.csv exists. Everything is
written to NEW files with the suffix "_with_msmpp" (and msmpp_replication.*); the
main pipeline's own figures and tables are never touched.

* MSMP+ curves: one point per t (its (b, r) differs between bootstraps because n
  depends on the sample), mean +- SD over bootstraps; rows marked dup (a t that
  repeats an earlier t's setting) are left out.
* PC, PQ and F1* of MSMP+ compare representations fairly (they do not depend on the
  verifier). The F1 line of MSMP+ is MSM's final F1: a different representation AND
  a different verifier than the main pipeline's logistic regression.
* Colour: emerald #047857, checked with the dataviz palette validator against the four
  main series (colour-blind separation >= 8 from every one of them, contrast >= 3:1).
"""

from __future__ import annotations

import pandas as pd

from src import config
from src.plots import (SERIES, TEXT, TEXT_2, _style_axis, aggregate, fixed_fraction_table,
                       headline_table, make_figures, paired_differences, report, to_latex)

MSMPP = "msmp+"
SUFFIX = "_with_msmpp"
SERIES_WITH = {**SERIES, MSMPP: dict(color="#047857", marker="X", linestyle=(0, (5, 1.5, 1, 1.5)),
                                     label="MSMP+ (LSH + MSM)")}
PUBLISHED = {"pc@0.10": 0.80, "f1@0.05": 0.49, "msm_cited": 0.525, "msm_paper": 0.475}


def load(path=config.RESULTS_DIR / "msmpp_metrics.csv") -> pd.DataFrame:
    """MSMP+ rows, without dup rows and without the stage timings (see step M9)."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("t_")])
    return df[(df["representation"] == MSMPP) & ~df["dup"].astype(bool)].copy()


def _figures(metrics: pd.DataFrame, msmp: pd.DataFrame) -> list:
    both = pd.concat([metrics, msmp], ignore_index=True)
    agg = pd.concat([aggregate(metrics), aggregate(msmp, keys=("t",))], ignore_index=True)
    return make_figures(both, config.FIGURES_DIR, SUFFIX, series=SERIES_WITH, agg=agg,
                        ref_label="verifier, all pairs (no LSH)")


def _tables(metrics: pd.DataFrame, msmp: pd.DataFrame, timings) -> dict:
    out_dir = config.RESULTS_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    both = pd.concat([metrics, msmp], ignore_index=True)
    head = headline_table(both, timings, series=SERIES_WITH)
    fixed = fixed_fraction_table(both, series=SERIES_WITH)
    paired = paired_differences(both, series=SERIES_WITH)
    head.to_csv(out_dir / f"headline{SUFFIX}.csv", index=False)
    fixed.to_csv(out_dir / f"fixed_fraction{SUFFIX}.csv", index=False)
    paired.to_csv(out_dir / f"paired{SUFFIX}.csv", index=False)
    n = metrics["seed"].nunique()
    (out_dir / f"headline{SUFFIX}.tex").write_text(to_latex(
        head, {"fraction": "Fraction", "pq": "PQ", "pc": "PC", "f1_star": "F1*", "precision": "Precision",
               "recall": "Recall", "f1": "F1"},
        f"Training-selected operating point (highest training F1 with training fraction of comparisons "
        f"$\\le$ 5%), test-set results, mean (SD) over {n} bootstraps, including the MSMP+ replication "
        f"(final F1 by MSM).", "tab:headline-msmpp", series=SERIES_WITH), encoding="utf-8")
    pct = {f: f"{f:.0%}" for f in config.REPORT_FRACTIONS}
    (out_dir / f"fixed_fraction{SUFFIX}.tex").write_text(to_latex(
        fixed, {f"{c}@{f:g}": f"{lab} @ {pct[f]}" for f in config.REPORT_FRACTIONS
                for c, lab in (("pc", "PC"), ("f1", "F1"))},
        f"Descriptive comparison at fixed fractions of comparisons (interpolated per bootstrap in "
        f"log-fraction), test sets, mean (SD) over {n} bootstraps, including the MSMP+ replication.",
        "tab:fixed-msmpp", series=SERIES_WITH), encoding="utf-8")
    return {"headline": head, "fixed": fixed, "paired": paired}


def _replication_figure(msmp: pd.DataFrame) -> list:
    """(a) LSH-only PC vs fraction, paper protocol; (b) MSMP+ F1 vs MSM's fraction of comparisons."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lsh = pd.read_csv(config.RESULTS_DIR / "msmpp_lsh.csv")
    lsh = lsh[(lsh["protocol"] == "paper") & ~lsh["dup"].astype(bool)]
    a = lsh.groupby("t")[["fraction", "pc"]].agg(["mean", "std"])
    b = msmp.groupby("t")[["msm_fraction", "f1"]].agg(["mean", "std"])
    style = SERIES_WITH[MSMPP]
    cm = 1 / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(config.FIG_WIDTH_CM * cm, 5.6 * cm))
    for ax, d, (x, y), ylab, letter in (
            (axes[0], a, ("fraction", "pc"), "PC (LSH only, in-bag samples)", "a"),
            (axes[1], b, ("msm_fraction", "f1"), "F1 (MSMP+, test sets)", "b")):
        _style_axis(ax, "pc")
        d = d[d[(x, "mean")] > 0].sort_values((x, "mean"))
        ax.fill_between(d[(x, "mean")], d[(y, "mean")] - d[(y, "std")].fillna(0),
                        d[(y, "mean")] + d[(y, "std")].fillna(0), color=style["color"], alpha=0.15, linewidth=0)
        ax.plot(d[(x, "mean")], d[(y, "mean")], color=style["color"], linestyle=style["linestyle"],
                marker=style["marker"], markersize=3.2, linewidth=1.2, markeredgecolor="white",
                markeredgewidth=0.5, label="ours")
        ax.set_ylabel(ylab, fontsize=7, color=TEXT)
        ax.set_title(f"({letter})", fontsize=7, color=TEXT, loc="left")
    axes[0].set_xlabel("fraction of comparisons (all pairs)", fontsize=7, color=TEXT)
    axes[1].set_xlabel("fraction of MSM's comparisons", fontsize=7, color=TEXT)
    axes[0].plot([0.10], [PUBLISHED["pc@0.10"]], marker="*", markersize=7, color=TEXT, linestyle="none",
                 label="published MSMP+")
    axes[1].plot([0.05], [PUBLISHED["f1@0.05"]], marker="*", markersize=7, color=TEXT, linestyle="none",
                 label="published MSMP+")
    axes[1].axhline(PUBLISHED["msm_cited"], color=TEXT_2, linewidth=0.8, linestyle=(0, (4, 2)),
                    label="MSM 0.525 (as cited)")
    axes[1].axhline(PUBLISHED["msm_paper"], color=TEXT_2, linewidth=0.8, linestyle=(0, (1, 1.5)),
                    label="MSM 0.475 (MSM paper)")
    for ax in axes:
        ax.legend(fontsize=5.5, frameon=False, labelcolor=TEXT, loc="upper left", handlelength=2.4)
    fig.tight_layout()
    written = []
    for ext in ("pdf", "png"):
        path = config.FIGURES_DIR / f"msmpp_replication.{ext}"
        fig.savefig(path, dpi=300)
        written.append(path)
    plt.close(fig)
    return written


def run(metrics: pd.DataFrame, timings: pd.DataFrame | None = None) -> str:
    """Write all *_with_msmpp outputs and the replication figure; return the printed report."""
    msmp = load()
    figures = _figures(metrics, msmp) + _replication_figure(msmp)
    tables = _tables(metrics, msmp, timings)
    return ("WITH MSMP+ (replication)\n" + report(tables, metrics["seed"].nunique())
            + f"\n\nFigures: {', '.join(p.name for p in figures)} in {config.FIGURES_DIR}"
            + f"\nTables:  headline/fixed_fraction/paired{SUFFIX}.csv (+ .tex) in {config.RESULTS_DIR / 'tables'}")
