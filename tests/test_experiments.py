"""Step 9: bootstrap harness tests."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.experiments import ALL_PAIRS, bootstrap_split, select_headline


# ---------------------------------------------------------------------------
# Bootstrap split
# ---------------------------------------------------------------------------
def test_bootstrap_split_definition():
    n = 1624
    train, test = bootstrap_split(7, n)
    drawn = np.random.default_rng(7).integers(0, n, size=n)
    assert train == sorted(set(drawn.tolist()))          # train = distinct in-bag records
    assert set(train).isdisjoint(test)
    assert sorted(train + test) == list(range(n))        # test = everything never drawn
    assert bootstrap_split(7, n) == (train, test)        # deterministic


def test_bootstrap_split_sizes_near_63_percent():
    shares = [len(bootstrap_split(s, 1624)[0]) / 1624 for s in config.BOOTSTRAP_SEEDS]
    assert all(0.60 < x < 0.66 for x in shares)
    assert np.mean(shares) == pytest.approx(1 - np.exp(-1), abs=0.01)  # 0.632


# ---------------------------------------------------------------------------
# Headline rule (fixed in Step 0)
# ---------------------------------------------------------------------------
def _rows(rep, settings, seed=0):
    return [{"seed": seed, "representation": rep, "b": 120 // r, "r": r, "train_fraction": frac,
             "train_f1": f1} for r, frac, f1 in settings]


def _picked(df, rep, seed=0):
    g = df[(df.representation == rep) & (df.seed == seed) & df.headline]
    assert len(g) == 1
    return int(g.iloc[0]["r"])


def test_headline_best_training_f1_within_five_percent():
    df = pd.DataFrame(_rows("words", [(4, 0.08, 0.70),    # best F1 but fraction > 5%: excluded
                                      (5, 0.04, 0.55),    # qualifies, best among qualifying
                                      (6, 0.02, 0.45)]))
    assert _picked(select_headline(df), "words") == 5


def test_headline_ties_go_to_lower_training_fraction():
    df = pd.DataFrame(_rows("words", [(5, 0.040, 0.50), (6, 0.020, 0.50)]))
    assert _picked(select_headline(df), "words") == 6


def test_headline_falls_back_to_strictest_setting():
    df = pd.DataFrame(_rows("words", [(1, 0.90, 0.6), (2, 0.60, 0.6), (3, 0.20, 0.5)]))
    assert _picked(select_headline(df), "words") == 3


def test_headline_one_per_seed_and_representation_never_reference():
    rows = _rows("words", [(5, 0.04, 0.5), (6, 0.02, 0.4)], seed=0) + \
           _rows("words", [(5, 0.06, 0.5), (6, 0.03, 0.4)], seed=1) + \
           _rows("char4", [(5, 0.04, 0.3), (6, 0.02, 0.35)], seed=0)
    rows.append({"seed": 0, "representation": ALL_PAIRS, "b": np.nan, "r": np.nan,
                 "train_fraction": 1.0, "train_f1": 0.9})
    out = select_headline(pd.DataFrame(rows))
    assert out.groupby(["seed", "representation"])["headline"].sum().drop((0, ALL_PAIRS)).eq(1).all()
    assert not out[out.representation == ALL_PAIRS]["headline"].any()
    assert _picked(out, "words", seed=1) == 6 and _picked(out, "char4") == 6


# ---------------------------------------------------------------------------
# Leakage guard: test gold only inside the metric calls
# ---------------------------------------------------------------------------
def test_test_gold_only_used_in_metric_calls():
    tree = ast.parse((Path(__file__).parent.parent / "src" / "experiments.py").read_text(encoding="utf-8"))
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    allowed = {"candidate_metrics", "classification_metrics"}
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == "G_test" and isinstance(n.ctx, ast.Load)]
    assert uses, "expected G_test to be used for evaluation"
    for use in uses:
        call = parents[use]
        assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in allowed, \
            f"G_test used outside the metric functions (line {use.lineno})"


# ---------------------------------------------------------------------------
# Small end-to-end run on real data
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def small_run():
    if not (config.DATA_ZIP.exists() or config.DATA_JSON.exists()):
        pytest.skip(f"dataset not found; download {config.DATA_URL} into {config.DATA_DIR}")
    from src.experiments import run

    kwargs = dict(seeds=[0], representations=["words", "char4"], grid=[(24, 5), (1, 120)],
                  write=False, verbose=False)
    return run(**kwargs), run(**kwargs)


def test_end_to_end_shape_and_ranges(small_run):
    m, _ = small_run
    assert len(m) == 2 * 2 + 1  # 2 representations x 2 settings + reference
    lsh = m[m.representation != ALL_PAIRS]
    for col in ["fraction", "train_fraction", "pq", "pc", "precision", "recall", "f1", "f1_star"]:
        assert lsh[col].between(0, 1).all(), col
    assert (lsh["tp"] <= lsh["n_found"]).all()                   # predictions are a subset of candidates
    assert (lsh["tp"] + lsh["fn"] == lsh["n_test_gold"]).all()   # missed-by-LSH duplicates count as FN
    assert (m["n_train"] + m["n_test"] == 1624).all()


def test_reference_row(small_run):
    m, _ = small_run
    ref = m[m.representation == ALL_PAIRS].iloc[0]
    assert ref["fraction"] == 1.0 and ref["pc"] == 1.0
    assert ref["n_candidates"] == ref["n_test"] * (ref["n_test"] - 1) // 2


def test_end_to_end_is_deterministic(small_run):
    first, second = small_run
    pd.testing.assert_frame_equal(first, second)
