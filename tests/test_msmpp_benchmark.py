"""Tests for the MSM benchmark without LSH (src/msmpp/benchmark.py)."""

import ast
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.data_loader import load_dataset
from src.msmpp.benchmark import REPRESENTATION, run_seed, update_metrics_csv
from src.msmpp.msm_similarity import load_or_precompute

SRC = Path(__file__).parent.parent / "src" / "msmpp"


def test_update_metrics_csv_keeps_other_representations(tmp_path):
    path = tmp_path / "m.csv"
    update_metrics_csv(pd.DataFrame({"representation": ["msmp+", "msmp+"], "seed": [0, 1], "f1": [0.1, 0.2]}), path)
    update_metrics_csv(pd.DataFrame({"representation": [REPRESENTATION], "seed": [0], "f1": [0.3]}), path)
    update_metrics_csv(pd.DataFrame({"representation": [REPRESENTATION], "seed": [0], "f1": [0.4]}), path)
    df = pd.read_csv(path)
    assert sorted(df["representation"]) == ["msm_all_pairs", "msmp+", "msmp+"]
    assert df.loc[df["representation"] == REPRESENTATION, "f1"].tolist() == [0.4]   # replaced, not duplicated


def test_labels_only_for_training_tuning_and_test_metrics():
    """gold -> true_pairs only; G_train -> tune only; G_test -> metric calls only."""
    tree = ast.parse((SRC / "benchmark.py").read_text(encoding="utf-8"))
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    allowed = {"gold": {"true_pairs", "run_seed"}, "G_train": {"tune", "len"},
               "G_test": {"candidate_metrics", "classification_metrics", "len"}}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in allowed and isinstance(node.ctx, ast.Load):
            call = parents[node]
            assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) \
                and call.func.id in allowed[node.id], f"{node.id} used in {ast.dump(call)[:80]}"


@pytest.fixture(scope="module")
def data():
    if not (config.DATA_ZIP.exists() or config.DATA_JSON.exists()):
        pytest.skip(f"dataset not found; download {config.DATA_URL} into {config.DATA_DIR}")
    records, gold = load_dataset()
    return records, gold, load_or_precompute(records, verbose=False)


def test_seed0_matches_main_pipeline_split(data):
    row = run_seed(0, *data)
    # the same split as the main experiment (seed 0: 1003 / 621 records, 58 test duplicates)
    assert (row["n_train"], row["n_test"], row["n_test_gold"]) == (1003, 621, 58)
    assert row["fraction"] == 1.0 and row["pc"] == 1.0
    assert row["tp"] + row["fn"] == 58
    # same-shop duplicates can never be found by MSM: recall is capped below 1
    assert row["recall"] < 1
    assert run_seed(0, *data) | {"t_tune": 0, "t_test": 0} == row | {"t_tune": 0, "t_test": 0}   # deterministic
