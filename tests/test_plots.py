"""Step 10: aggregation, interpolation and figure/table output (toy data, no dataset needed)."""

import math

import numpy as np
import pandas as pd
import pytest

from src.plots import (
    ALL_PAIRS,
    aggregate,
    fixed_fraction_table,
    headline_table,
    interpolate_at,
    make_figures,
    paired_differences,
    report,
    to_latex,
    write_tables,
)


def toy_metrics():
    """2 seeds x 2 representations x 3 settings + reference rows, numbers easy to check."""
    rows = []
    for seed in (0, 1):
        for rep, shift in (("words", 0.1), ("char4", 0.0)):
            for r, frac, pc in ((2, 0.20, 0.9), (5, 0.02, 0.5), (8, 0.002, 0.2)):
                rows.append({"seed": seed, "representation": rep, "b": 120 // r, "r": r,
                             "fraction": frac, "pq": 0.01 / frac * (1 + seed), "pc": pc + shift,
                             "f1_star": 0.01, "precision": 0.5, "recall": pc, "f1": pc / 2 + shift + seed / 10,
                             "headline": r == 5})
        rows.append({"seed": seed, "representation": ALL_PAIRS, "b": np.nan, "r": np.nan, "fraction": 1.0,
                     "pq": 0.0003, "pc": 1.0, "f1_star": 0.0006, "precision": 0.6, "recall": 0.7,
                     "f1": 0.65, "headline": False})
    return pd.DataFrame(rows)


def toy_timings(metrics):
    t = metrics[["seed", "representation", "b", "r"]].copy()
    for c in ("t_shingle", "t_minhash", "t_lsh", "t_verify"):
        t[c] = 0.1
    t.loc[t.representation == ALL_PAIRS, ["t_shingle", "t_minhash", "t_lsh"]] = np.nan
    t.loc[t.representation == ALL_PAIRS, "t_verify"] = 2.0
    return t


def test_interpolation_in_log_fraction_by_hand():
    m = toy_metrics()
    # between fraction 0.02 (pc 0.5) and 0.2 (pc 0.9): the geometric midpoint 0.0632 lies halfway in log
    mid = math.sqrt(0.02 * 0.2)
    got = interpolate_at(m[m.representation == "char4"], mid, "pc")
    assert got["pc"].tolist() == pytest.approx([0.7, 0.7])
    # exactly on a grid point
    assert interpolate_at(m[m.representation == "char4"], 0.02, "pc")["pc"].tolist() == pytest.approx([0.5, 0.5])


def test_interpolation_outside_range_is_nan():
    m = toy_metrics()
    assert interpolate_at(m[m.representation == "char4"], 0.5, "pc")["pc"].isna().all()
    assert interpolate_at(m[m.representation == "char4"], 0.0001, "pc")["pc"].isna().all()


def test_aggregate_mean_and_sd():
    agg = aggregate(toy_metrics())
    row = agg[(agg.representation == "words") & (agg.r == 5)].iloc[0]
    assert row["f1_mean"] == pytest.approx((0.35 + 0.45) / 2)        # f1 = 0.5/2 + 0.1 + seed/10
    assert row["f1_std"] == pytest.approx(np.std([0.35, 0.45], ddof=1))
    assert row["n_seeds"] == 2
    assert ALL_PAIRS not in set(agg.representation)


def test_headline_table_uses_flagged_rows_and_reference():
    m = toy_metrics()
    h = headline_table(m, toy_timings(m)).set_index("representation")
    assert h.loc["char4", "pc_mean"] == pytest.approx(0.5)
    assert h.loc["char4", "chosen"] == "24x5 (2)"
    assert h.loc[ALL_PAIRS, "f1_mean"] == pytest.approx(0.65)
    assert h.loc["char4", "t_test_mean"] == pytest.approx(0.4)       # 4 stages x 0.1 s
    assert h.loc[ALL_PAIRS, "t_test_mean"] == pytest.approx(2.0)     # verification only


def test_fixed_fraction_table():
    t = fixed_fraction_table(toy_metrics(), fractions=(0.02,)).set_index("representation")
    assert t.loc["words", "pc@0.02_mean"] == pytest.approx(0.6)
    assert t.loc["char4", "pc@0.02_mean"] == pytest.approx(0.5)


def test_paired_differences():
    p = paired_differences(toy_metrics(), target=0.02).iloc[0]
    assert p["comparison"] == "words - char4"
    assert p["f1_headline_mean"] == pytest.approx(0.1) and p["f1_headline_wins"] == "2/2"
    assert p["pc@0.02_mean"] == pytest.approx(0.1)


def test_latex_table_is_booktabs_and_escapes_percent():
    m = toy_metrics()
    tex = to_latex(headline_table(m), {"f1": "F1"}, "Fraction <= 5% caption", "tab:x")
    assert r"\toprule" in tex and r"\bottomrule" in tex and r"5\%" in tex
    assert "char 4-grams" in tex and "all pairs (no LSH)" in tex


def test_figures_and_tables_are_written(tmp_path):
    m = toy_metrics()
    figures = make_figures(m, tmp_path / "figures")
    assert {p.name for p in figures} >= {"tradeoff_2x2.pdf", "tradeoff_2x2.png", "f1_vs_fraction.pdf"}
    assert all(p.stat().st_size > 1000 for p in figures)
    tables = write_tables(m, toy_timings(m), tmp_path / "tables")
    assert (tmp_path / "tables" / "headline.tex").exists()
    assert "TRAINING-SELECTED" in report(tables, 2) and "DESCRIPTIVE" in report(tables, 2)
