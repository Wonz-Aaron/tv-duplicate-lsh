"""Figures and tables for the paper, from results/metrics.csv (Step 10).

    python -m src.plots            # main results
    python -m src.plots --tag alnum

Two kinds of result, which the paper must keep apart:

* DESCRIPTIVE (figures, fixed-fraction table): the whole pre-declared (b, r)
  grid evaluated on the out-of-bag test sets. No setting is chosen, so nothing
  is tuned on test data; the curves describe the tradeoff.
* TRAINING-SELECTED (headline table): per bootstrap and representation, the
  (b, r) picked by the rule fixed in Step 0 using training data only. This is
  the honest generalization estimate.

Choices
-------
* Points = mean over bootstraps per (representation, b, r); shaded bands = +-1 SD
  of the y-metric. On log axes the lower band edge is clipped at mean / 10: at
  the strictest settings only a handful of candidates remain, the SD exceeds
  the mean, and mean - SD <= 0 cannot be drawn on a log scale. The fraction of a given (b, r) also varies between bootstraps
  (Step 6); the x position is its mean.
* Log x-axis: the 16 settings span about five orders of magnitude of the
  fraction of comparisons; on a linear axis every efficient setting (< 10%)
  would be squeezed into the leftmost tenth of the plot.
* Log y-axis for PQ and F1*: both run from ~0.0003 to ~0.5.
* Fixed-fraction comparison: per bootstrap, a metric is interpolated linearly in
  log(fraction) between the two grid settings around the target fraction, then
  averaged over bootstraps (mean, SD). Outside a bootstrap's range -> NaN.
* Colour: char 3/4/5-grams are an ordered family -> one-hue blue ramp (light ->
  dark); words is the baseline -> orange. Each series also has its own marker
  and line style, so the figures still work in grayscale.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

ALL_PAIRS = "all_pairs"
SERIES = {
    "words": dict(color="#f47230", marker="o", linestyle="-", label="words"),
    "char3": dict(color="#84b9f3", marker="s", linestyle="--", label="char 3-grams"),
    "char4": dict(color="#257de0", marker="^", linestyle="-.", label="char 4-grams"),
    "char5": dict(color="#0f4a96", marker="D", linestyle=":", label="char 5-grams"),
}
METRIC_LABELS = {"pc": "pair completeness (PC)", "pq": "pair quality (PQ)", "f1_star": "F1*", "f1": "F1"}
LOG_Y = {"pq", "f1_star"}
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TABLE_METRICS = ("fraction", "pq", "pc", "f1_star", "precision", "recall", "f1")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def aggregate(metrics: pd.DataFrame, cols: Sequence[str] = TABLE_METRICS,
              keys: Sequence[str] = ("b", "r")) -> pd.DataFrame:
    """Mean and SD over bootstraps per (representation, *keys), LSH rows only."""
    lsh = metrics[metrics["representation"] != ALL_PAIRS]
    g = lsh.groupby(["representation", *keys])
    out = g[list(cols)].agg(["mean", "std"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    out["n_seeds"] = g.size()
    return out.reset_index()


def interpolate_at(metrics: pd.DataFrame, target: float, metric: str) -> pd.DataFrame:
    """Per (seed, representation): `metric` at fraction = target, linear in log(fraction)."""
    rows = []
    lsh = metrics[(metrics["representation"] != ALL_PAIRS) & (metrics["fraction"] > 0)]
    for (seed, rep), g in lsh.groupby(["seed", "representation"]):
        g = g.sort_values("fraction", kind="mergesort")
        x, y = np.log(g["fraction"].to_numpy()), g[metric].to_numpy()
        value = np.interp(np.log(target), x, y, left=np.nan, right=np.nan)
        rows.append({"seed": seed, "representation": rep, metric: float(value)})
    return pd.DataFrame(rows)


def _mean_sd(values: pd.Series) -> tuple[float, float]:
    values = values.dropna()
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def fixed_fraction_table(metrics: pd.DataFrame, fractions: Sequence[float] = config.REPORT_FRACTIONS,
                         cols: Sequence[str] = ("pc", "pq", "f1_star", "f1"), series: dict = SERIES) -> pd.DataFrame:
    """DESCRIPTIVE: interpolated metrics at fixed fractions of comparisons, mean and SD over bootstraps."""
    rows = []
    for rep in [r for r in series if r in set(metrics["representation"])]:
        row = {"representation": rep}
        for frac in fractions:
            for col in cols:
                vals = interpolate_at(metrics[metrics["representation"] == rep], frac, col)[col]
                row[f"{col}@{frac:g}_mean"], row[f"{col}@{frac:g}_sd"] = _mean_sd(vals)
        rows.append(row)
    return pd.DataFrame(rows)


def headline_table(metrics: pd.DataFrame, timings: pd.DataFrame | None = None,
                   series: dict = SERIES) -> pd.DataFrame:
    """TRAINING-SELECTED: metrics at the headline (b, r) per representation, plus the no-LSH reference."""
    keys = ["seed", "representation", "b", "r"]
    sel = metrics[metrics["headline"] | (metrics["representation"] == ALL_PAIRS)].copy()
    if timings is not None:
        t = timings.copy()
        t["t_test"] = t[["t_shingle", "t_minhash", "t_lsh", "t_verify"]].sum(axis=1, min_count=1)
        sel = sel.merge(t[keys + ["t_test"]], on=keys, how="left")
    rows = []
    for rep in [r for r in [*series, ALL_PAIRS] if r in set(sel["representation"])]:
        g = sel[sel["representation"] == rep]
        row = {"representation": rep, "n_seeds": len(g)}
        for col in TABLE_METRICS + (("t_test",) if timings is not None else ()):
            row[f"{col}_mean"], row[f"{col}_sd"] = _mean_sd(g[col])
        row["chosen"] = "" if rep == ALL_PAIRS or g["b"].isna().all() else ", ".join(
            f"{int(b)}x{int(r)} ({n})" for (b, r), n in g.groupby(["b", "r"]).size()
            .sort_values(ascending=False, kind="mergesort").items())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_differences(metrics: pd.DataFrame, baseline: str = "words",
                       target: float = config.HEADLINE_MAX_TRAIN_FRACTION, series: dict = SERIES) -> pd.DataFrame:
    """Per-bootstrap differences baseline - other in F1 (headline) and in PC/F1 at a fixed fraction.

    Paired: both representations are evaluated on the same bootstrap split, so
    differences are far less noisy than comparing two means.
    """
    head = metrics[metrics["headline"]].set_index(["seed", "representation"])["f1"]
    rows = []
    for rep in [r for r in series if r != baseline and r in set(metrics["representation"])]:
        d_head = (head.xs(baseline, level="representation") - head.xs(rep, level="representation")).dropna()
        row = {"comparison": f"{baseline} - {rep}"}
        row["f1_headline_mean"], row["f1_headline_sd"] = _mean_sd(d_head)
        row["f1_headline_wins"] = f"{int((d_head > 0).sum())}/{len(d_head)}"
        for col in ("pc", "f1"):
            a = interpolate_at(metrics[metrics["representation"] == baseline], target, col).set_index("seed")[col]
            b = interpolate_at(metrics[metrics["representation"] == rep], target, col).set_index("seed")[col]
            d = (a - b).dropna()
            row[f"{col}@{target:g}_mean"], row[f"{col}@{target:g}_sd"] = _mean_sd(d)
            row[f"{col}@{target:g}_wins"] = f"{int((d > 0).sum())}/{len(d)}"
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _style_axis(ax, metric: str) -> None:
    ax.set_xscale("log")
    if metric in LOG_Y:
        ax.set_yscale("log")
    else:
        ax.set_ylim(-0.02, 1.02)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(labelsize=6.5, colors=TEXT_2, length=2.5)
    for frac in config.REPORT_FRACTIONS:
        ax.axvline(frac, color=TEXT_2, linewidth=0.6, linestyle=(0, (1, 2)), zorder=0)


def _draw(ax, agg: pd.DataFrame, metric: str, reference: float | None,
          series: dict = SERIES, ref_label: str = "all pairs (no LSH)") -> None:
    _style_axis(ax, metric)
    for rep, style in series.items():
        g = agg[agg["representation"] == rep].sort_values("fraction_mean")
        if g.empty:
            continue
        x, y, sd = g["fraction_mean"], g[f"{metric}_mean"], g[f"{metric}_std"].fillna(0)
        lo = np.maximum(y - sd, y / 10) if metric in LOG_Y else y - sd
        ax.fill_between(x, lo, y + sd, color=style["color"], alpha=0.15, linewidth=0)
        ax.plot(x, y, color=style["color"], linestyle=style["linestyle"], linewidth=1.2,
                marker=style["marker"], markersize=3.2, markeredgecolor="white", markeredgewidth=0.5,
                label=style["label"])
    if reference is not None:
        ax.axhline(reference, color=TEXT_2, linewidth=0.9, linestyle=(0, (4, 2)), label=ref_label)
    ax.set_ylabel(METRIC_LABELS[metric], fontsize=7, color=TEXT)


def make_figures(metrics: pd.DataFrame, out_dir: Path, suffix: str = "", series: dict = SERIES,
                 agg: pd.DataFrame | None = None,
                 ref_label: str = "all pairs (no LSH)") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = aggregate(metrics) if agg is None else agg
    ref = metrics[metrics["representation"] == ALL_PAIRS]
    ref_f1 = float(ref["f1"].mean()) if len(ref) else None
    cm = 1 / 2.54
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    # 2 x 2 panel figure (one LNCS column width)
    fig, axes = plt.subplots(2, 2, figsize=(config.FIG_WIDTH_CM * cm, 10.5 * cm), sharex=True)
    for ax, metric, letter in zip(axes.flat, ("pc", "pq", "f1_star", "f1"), "abcd"):
        _draw(ax, agg, metric, ref_f1 if metric == "f1" else None, series, ref_label)
        ax.set_title(f"({letter})", fontsize=7, color=TEXT, loc="left")
    # label the reference lines once, in panel (a): smallest to the left of its line, others to the right
    for k, frac in enumerate(sorted(config.REPORT_FRACTIONS)):
        axes[0, 0].text(frac, 1.0, f"{frac:.0%} " if k == 0 else f" {frac:.0%}",
                        transform=axes[0, 0].get_xaxis_transform(), fontsize=5.5, color=TEXT_2,
                        ha="right" if k == 0 else "left", va="bottom")
    for ax in axes[1]:
        ax.set_xlabel("fraction of comparisons", fontsize=7, color=TEXT)
    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.5, frameon=False,
               labelcolor=TEXT, handlelength=2.6, columnspacing=1.5)
    legend_rows = -(-len(labels) // 3)
    fig.tight_layout(rect=(0, 0.09 + 0.04 * max(legend_rows - 2, 0), 1, 1))   # room for a 3rd legend row
    for ext in ("pdf", "png"):
        path = out_dir / f"tradeoff_2x2{suffix}.{ext}"
        fig.savefig(path, dpi=300)
        written.append(path)
    plt.close(fig)

    # one figure per metric (for layouts that need them separately)
    for metric, name in (("pc", "pc"), ("pq", "pq"), ("f1_star", "f1star"), ("f1", "f1")):
        fig, ax = plt.subplots(figsize=(config.FIG_WIDTH_CM * cm, 6.0 * cm))
        _draw(ax, agg, metric, ref_f1 if metric == "f1" else None, series, ref_label)
        ax.set_xlabel("fraction of comparisons", fontsize=7, color=TEXT)
        handles, labels = ax.get_legend_handles_labels()
        if len(labels) <= 5:
            ax.legend(fontsize=6.5, frameon=False, labelcolor=TEXT, handlelength=2.6,
                      loc="lower right" if metric in ("pc", "f1") else "upper right")
            fig.tight_layout()
        else:   # many series (e.g. with the MSMP+ replication): legend below the plot
            fig.set_size_inches(config.FIG_WIDTH_CM * cm, 8.0 * cm)
            fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=6.5, frameon=False,
                       labelcolor=TEXT, handlelength=2.6, columnspacing=1.5)
            fig.tight_layout(rect=(0, 0.2, 1, 1))
        path = out_dir / f"{name}_vs_fraction{suffix}.pdf"
        fig.savefig(path)
        written.append(path)
        plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Table output
# ---------------------------------------------------------------------------
def _fmt(mean: float, sd: float, digits: int = 3) -> str:
    return "--" if np.isnan(mean) else f"{mean:.{digits}f} ({sd:.{digits}f})"


def to_latex(df: pd.DataFrame, columns: dict[str, str], caption: str, label: str,
             series: dict = SERIES) -> str:
    """Minimal booktabs table; `columns` maps a base column name to its header ("x" -> x_mean/x_sd)."""
    lines = [r"\begin{table}", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "r" * len(columns) + "}", r"\toprule",
             " & ".join(["Representation", *columns.values()]) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        name = series.get(row.iloc[0], {}).get("label", "all pairs (no LSH)" if row.iloc[0] == ALL_PAIRS else row.iloc[0])
        cells = [_fmt(row[f"{c}_mean"], row[f"{c}_sd"], 4 if c in ("fraction", "pq", "f1_star") else 3)
                 for c in columns]
        lines.append(" & ".join([name, *cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines).replace("%", r"\%")


def write_tables(metrics: pd.DataFrame, timings: pd.DataFrame | None, out_dir: Path, suffix: str = "") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = metrics["seed"].nunique()
    head = headline_table(metrics, timings)
    fixed = fixed_fraction_table(metrics)
    paired = paired_differences(metrics)
    head.to_csv(out_dir / f"headline{suffix}.csv", index=False)
    fixed.to_csv(out_dir / f"fixed_fraction{suffix}.csv", index=False)
    paired.to_csv(out_dir / f"paired{suffix}.csv", index=False)
    (out_dir / f"headline{suffix}.tex").write_text(to_latex(
        head, {"fraction": "Fraction", "pq": "PQ", "pc": "PC", "f1_star": "F1*", "precision": "Precision",
               "recall": "Recall", "f1": "F1"},
        f"Training-selected operating point (highest training F1 with training fraction of comparisons "
        f"$\\le$ 5%), test-set results, mean (SD) over {n} bootstraps.", "tab:headline"), encoding="utf-8")
    pct = {f: f"{f:.0%}" for f in config.REPORT_FRACTIONS}
    (out_dir / f"fixed_fraction{suffix}.tex").write_text(to_latex(
        fixed, {f"{c}@{f:g}": f"{lab} @ {pct[f]}" for f in config.REPORT_FRACTIONS
                for c, lab in (("pc", "PC"), ("f1", "F1"))},
        f"Descriptive comparison at fixed fractions of comparisons (interpolated per bootstrap in "
        f"log-fraction), test sets, mean (SD) over {n} bootstraps.", "tab:fixed"), encoding="utf-8")
    return {"headline": head, "fixed": fixed, "paired": paired}


def report(tables: dict, n_seeds: int) -> str:
    head, fixed, paired = tables["headline"], tables["fixed"], tables["paired"]
    out = [f"TRAINING-SELECTED headline setting, test results, mean (SD) over {n_seeds} bootstraps"]
    has_t = "t_test_mean" in head
    out.append(f"{'repr':10}" + "".join(f"{c:>17}" for c in TABLE_METRICS) + (f"{'test time (s)':>17}" if has_t else "")
               + "   chosen (b x r)")
    for _, r in head.iterrows():
        cells = "".join(f"{_fmt(r[f'{c}_mean'], r[f'{c}_sd'], 4 if c in ('fraction', 'pq', 'f1_star') else 3):>17}"
                        for c in TABLE_METRICS)
        t = f"{_fmt(r['t_test_mean'], r['t_test_sd'], 2):>17}" if has_t else ""
        out.append(f"{r['representation']:10}{cells}{t}   {r['chosen']}")
    out.append(f"\nDESCRIPTIVE: interpolated at fixed fractions of comparisons (whole grid on test, nothing tuned)")
    keys = [c for c in fixed.columns if c.endswith("_mean")]
    out.append(f"{'repr':10}" + "".join(f"{k.removesuffix('_mean'):>19}" for k in keys))
    for _, r in fixed.iterrows():
        out.append(f"{r['representation']:10}" + "".join(
            f"{_fmt(r[k], r[k.replace('_mean', '_sd')]):>19}" for k in keys))
    out.append("\nPAIRED differences (same bootstrap split), mean (SD), wins = bootstraps where the first is better")
    for _, r in paired.iterrows():
        parts = [f"F1 headline {_fmt(r['f1_headline_mean'], r['f1_headline_sd'])} wins {r['f1_headline_wins']}"]
        for col in ("pc", "f1"):
            k = f"{col}@{config.HEADLINE_MAX_TRAIN_FRACTION:g}"
            parts.append(f"{col.upper()}@5% {_fmt(r[k + '_mean'], r[k + '_sd'])} wins {r[k + '_wins']}")
        out.append(f"{r['comparison']:16} " + " | ".join(parts))
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Figures and tables from results/metrics.csv")
    p.add_argument("--tag", default="", help="read metrics_<tag>.csv and write *_<tag> outputs")
    a = p.parse_args(argv)
    suffix = f"_{a.tag}" if a.tag else ""
    metrics = pd.read_csv(config.RESULTS_DIR / f"metrics{suffix}.csv")
    timings_path = config.RESULTS_DIR / f"timings{suffix}.csv"
    timings = pd.read_csv(timings_path) if timings_path.exists() else None
    figures = make_figures(metrics, config.FIGURES_DIR, suffix)
    tables = write_tables(metrics, timings, config.RESULTS_DIR / "tables", suffix)
    print(report(tables, metrics["seed"].nunique()))
    print(f"\nFigures: {', '.join(p.name for p in figures)} in {config.FIGURES_DIR}")
    print(f"Tables:  headline/fixed_fraction/paired{suffix}.csv (+ .tex) in {config.RESULTS_DIR / 'tables'}")
    # MSMP+ replication (src/msmpp): separate *_with_msmpp outputs; the outputs above are never touched
    if not suffix and (config.RESULTS_DIR / "msmpp_metrics.csv").exists():
        from src.msmpp.figures import run as run_msmpp

        print("\n" + run_msmpp(metrics, timings))


if __name__ == "__main__":
    main()
