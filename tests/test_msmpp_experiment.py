"""Tests for the full MSMP+ experiment (src/msmpp/experiment.py)."""

import ast
from pathlib import Path

import pandas as pd
import pytest

import src.msmpp.experiment as exp
from src import config
from src.data_loader import load_dataset
from src.experiments import select_headline
from src.msmpp.brands import brand
from src.msmpp.msm_similarity import load_or_precompute

SRC = Path(__file__).parent.parent / "src" / "msmpp"


def test_labels_only_for_training_and_test_metrics():
    """gold -> true_pairs; G_train -> tune / training metrics; G_test -> test metric calls."""
    tree = ast.parse((SRC / "experiment.py").read_text(encoding="utf-8"))
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    allowed = {"gold": {"true_pairs", "run_seed"},
               "G_train": {"tune", "candidate_metrics", "len"},
               "G_test": {"candidate_metrics", "classification_metrics", "len"}}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in allowed and isinstance(node.ctx, ast.Load):
            call = parents[node]
            assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) \
                and call.func.id in allowed[node.id], f"{node.id} used outside {allowed[node.id]}"


@pytest.fixture(scope="module")
def seed0_rows():
    if not (config.DATA_ZIP.exists() or config.DATA_JSON.exists()):
        pytest.skip(f"dataset not found; download {config.DATA_URL} into {config.DATA_DIR}")
    records, gold = load_dataset()
    cache = load_or_precompute(records, verbose=False)
    shops, brands = [r.shop for r in records], [brand(r) for r in records]
    grid = exp.T_GRID
    exp.T_GRID = (0.45, 0.5, 0.55, 0.6)          # a few cheap thresholds keep the test fast
    try:
        rows = exp.run_seed(0, records, gold, cache, shops, brands)
    finally:
        exp.T_GRID = grid
    return pd.DataFrame(rows)


def test_split_matches_main_pipeline(seed0_rows):
    r = seed0_rows.iloc[0]
    assert (r["n_train"], r["n_test"], r["n_test_gold"], r["n_train_gold"]) == (1003, 621, 58, 150)


def test_rows_are_consistent(seed0_rows):
    d = seed0_rows
    assert len(d) == 4 and set(d["representation"]) == {"msmp+"}
    assert (d["recall"] <= d["pc"] + 1e-12).all()             # MSM only sees LSH candidates
    assert (d["b"] * d["r"] <= d["n"]).all() and (d["train_b"] * d["train_r"] <= d["train_n_sig"]).all()
    assert (d["fraction"].diff().dropna() <= 1e-12).all()      # fewer candidates as t rises
    assert ((d["msm_fraction"] >= 0) & (d["msm_fraction"] <= 1)).all()
    assert (d["tp"] + d["fn"] == d["n_test_gold"]).all()


def test_headline_rule_reused(seed0_rows):
    d = select_headline(seed0_rows[~seed0_rows["dup"]])
    assert d["headline"].sum() == 1
    pick = d[d["headline"]].iloc[0]
    ok = d[d["train_fraction"] <= config.HEADLINE_MAX_TRAIN_FRACTION]
    assert pick["train_f1"] == ok["train_f1"].max()
