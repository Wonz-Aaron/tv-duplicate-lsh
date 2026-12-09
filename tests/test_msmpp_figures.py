"""Tests for adding MSMP+ to the figures and tables (src/plots.py parameters, src/msmpp/figures.py)."""

import numpy as np
import pandas as pd

from src.msmpp.figures import MSMPP, SERIES_WITH
from src.plots import (SERIES, aggregate, fixed_fraction_table, headline_table, make_figures,
                       paired_differences)


def toy_metrics():
    """Two seeds; words on a (b, r) grid, MSMP+ on a t grid with seed-dependent (b, r)."""
    rows = []
    for seed in (0, 1):
        for k, (b, r) in enumerate([(60, 2), (24, 5), (12, 10)]):
            frac = [0.3, 0.04, 0.002][k]
            rows.append(dict(seed=seed, representation="words", b=b, r=r, fraction=frac,
                             pq=0.01 * (k + 1), pc=0.9 - 0.3 * k, f1_star=0.02, precision=0.6,
                             recall=0.5 - 0.1 * k, f1=0.5 - 0.1 * k + 0.01 * seed, headline=(k == 1)))
        for k, t in enumerate([0.3, 0.5, 0.7]):
            frac = [0.2, 0.03, 0.001][k]
            rows.append(dict(seed=seed, representation=MSMPP, b=170 + seed, r=k + 5, t=t, fraction=frac,
                             pq=0.01, pc=0.8 - 0.3 * k, f1_star=0.02, precision=0.3, recall=0.3,
                             f1=0.3 - 0.1 * k, headline=(k == 1)))
        rows.append(dict(seed=seed, representation="all_pairs", b=np.nan, r=np.nan, fraction=1.0, pq=0.0003,
                         pc=1.0, f1_star=0.0006, precision=0.7, recall=0.7, f1=0.67, headline=False))
    return pd.DataFrame(rows)


def test_aggregate_by_t_gives_one_point_per_t():
    m = toy_metrics()
    msmp = m[m["representation"] == MSMPP]
    assert len(aggregate(msmp)) == 6                  # (b, r) differs per seed: 2 x 3 groups
    agg = aggregate(msmp, keys=("t",))
    assert len(agg) == 3 and (agg["n_seeds"] == 2).all()


def test_defaults_ignore_msmpp():
    m = toy_metrics()
    assert list(fixed_fraction_table(m)["representation"]) == ["words"]
    assert MSMPP not in set(headline_table(m)["representation"])
    assert paired_differences(m).empty                # only words: nothing to pair with


def test_tables_with_msmpp():
    m = toy_metrics()
    head = headline_table(m, series=SERIES_WITH)
    assert list(head["representation"]) == ["words", MSMPP, "all_pairs"]
    assert head.set_index("representation").loc[MSMPP, "chosen"] == "170x6 (1), 171x6 (1)"
    fixed = fixed_fraction_table(m, series=SERIES_WITH)
    assert list(fixed["representation"]) == ["words", MSMPP]
    paired = paired_differences(m, series=SERIES_WITH)
    row = paired.set_index("comparison").loc[f"words - {MSMPP}"]
    assert row["f1_headline_wins"] == "2/2"
    assert np.isclose(row["f1_headline_mean"], (0.4 - 0.2 + 0.41 - 0.2) / 2)


def test_make_figures_with_extra_series(tmp_path):
    m = toy_metrics()
    lsh = m[m["representation"].isin(["words", "all_pairs"])]
    agg = pd.concat([aggregate(lsh), aggregate(m[m["representation"] == MSMPP], keys=("t",))])
    paths = make_figures(pd.concat([lsh, m[m["representation"] == MSMPP]]), tmp_path, "_with_msmpp",
                         series=SERIES_WITH, agg=agg, ref_label="verifier, all pairs (no LSH)")
    assert {p.name for p in paths} >= {"tradeoff_2x2_with_msmpp.pdf", "f1_vs_fraction_with_msmpp.pdf"}
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
    assert set(SERIES) < set(SERIES_WITH)            # the original series and their styles are kept
    assert all(SERIES_WITH[k] == v for k, v in SERIES.items())


def test_msmpp_is_emerald_and_no_msm_all_pairs():
    assert SERIES_WITH[MSMPP]["color"] == "#047857"
    import src.msmpp.figures as fig
    assert not hasattr(fig, "BENCH")
