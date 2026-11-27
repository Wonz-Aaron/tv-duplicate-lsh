"""Step 8: verifier tests."""

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from src import config
from src.data_loader import Record
from src.representations import jaccard
from src.verify_pairs import (
    Verifier,
    active_features,
    all_pairs,
    model_tokens,
    models_match,
    pair_features,
    parse_brand,
    parse_size,
    predict,
    record_attributes,
    tune_tau,
)


# ---------------------------------------------------------------------------
# Parsing (on normalized titles)
# ---------------------------------------------------------------------------
def test_parse_brand():
    assert parse_brand("samsung 46inch class 1080p", {}) == "samsung"
    assert parse_brand("42inch led tv", {"Brand": "LG"}) == "lg"           # title starts with a size
    assert parse_brand("42inch led tv", {"Brand Name": "Sharp Electronics"}) == "sharp"
    assert parse_brand("42inch led tv", {}) is None


def test_parse_size():
    assert parse_size("lg class 32inch 720p 60hz") == 32.0
    assert parse_size("coby 31.5inch class lcd") == 31.5
    assert parse_size("westinghouse 2800 39 1080p 60hz") is None             # bare number: unknown


def test_model_tokens_exclude_units():
    title = "samsung un46es6580 46inch 1080p 2160p 120hz 4k 3d e470 29pfl4508f7"
    assert model_tokens(title) == {"un46es6580", "29pfl4508f7"}              # e470 too short


def test_models_match_exact_prefix_and_guards():
    assert models_match(frozenset({"lc80le650u"}), frozenset({"lc80le650u"}))
    assert models_match(frozenset({"pn64f5300af"}), frozenset({"pn64f5300afxza"}))   # suffix variant
    assert not models_match(frozenset({"e470ia0"}), frozenset({"e470a0"}))           # different models
    assert models_match(frozenset({"ab12cd"}), frozenset({"ab12cdef"}))              # shorter has 6 chars
    assert not models_match(frozenset({"ab12c"}), frozenset({"ab12cde"}))            # 5 chars: too short
    assert not models_match(frozenset(), frozenset({"un46es6580"}))


# ---------------------------------------------------------------------------
# Pair features on real-style titles
# ---------------------------------------------------------------------------
TITLES = [
    ("amazon.com", "Samsung UN46ES6580 46-Inch 1080p 120Hz 3D Slim LED HDTV (Black)"),                     # 0
    ("newegg.com", 'Newegg.com - Refurbished: Samsung 46" Class (45.9" Diag.) 1080p 240Hz LED HDTV UN46ES6580'),  # 1
    ("newegg.com", 'Newegg.com - Samsung 55" Class 1080p 240Hz LED HDTV UN55ES6580'),                     # 2
    ("bestbuy.com", 'Coby 31.5" Class 31.5" Diag. LCD TV 720p HDTV TFTV3229 - Best Buy'),                 # 3
    ("newegg.com", 'Newegg.com - Coby 32" Class ( 31.5" Diag.) 720p 60Hz LCD HDTV TFTV3229'),             # 4
    ("bestbuy.com", 'LG 46" Class 46" Diag. LED 1080p 120Hz HDTV 46LS4500 - Best Buy'),                   # 5
]


@pytest.fixture(scope="module")
def toy_attrs():
    records = [Record(i, shop, title, {}) for i, (shop, title) in enumerate(TITLES)]
    return record_attributes(records)


def feats(attrs, i, j):
    names = config.VERIFIER_FEATURES
    return dict(zip(names, pair_features(attrs, [(i, j)], names)[0]))


def test_true_duplicate_across_shops(toy_attrs):
    f = feats(toy_attrs, 0, 1)
    assert (f["model_match"], f["model_conflict"], f["brand_conflict"], f["size_conflict"], f["same_shop"]) == (1, 0, 0, 0, 0)


def test_same_series_different_size(toy_attrs):
    f = feats(toy_attrs, 1, 2)  # UN46ES6580 vs UN55ES6580, same shop
    assert (f["model_match"], f["model_conflict"], f["size_conflict"], f["brand_conflict"], f["same_shop"]) == (0, 1, 1, 0, 1)


def test_size_tolerance_keeps_31_5_vs_32(toy_attrs):
    f = feats(toy_attrs, 3, 4)  # the same Coby TV: Best Buy "31.5 class", Newegg "32 class"
    assert f["size_conflict"] == 0 and f["model_match"] == 1


def test_brand_conflict(toy_attrs):
    f = feats(toy_attrs, 0, 5)  # Samsung vs LG, both 46"
    assert f["brand_conflict"] == 1 and f["size_conflict"] == 0


def test_jaccard_features_match_representations(toy_attrs):
    f = feats(toy_attrs, 0, 1)
    for name in config.REPRESENTATIONS:
        assert f[f"jaccard_{name}"] == pytest.approx(jaccard(toy_attrs.sets[name][0], toy_attrs.sets[name][1]))


def test_feature_matrix_shape_and_empty_input(toy_attrs):
    X = pair_features(toy_attrs, np.array([[0, 1], [1, 2], [3, 4]]))
    assert X.shape == (3, len(active_features()))
    assert pair_features(toy_attrs, []).shape == (0, len(active_features()))


def test_conflict_ablation_switch(monkeypatch):
    monkeypatch.setattr(config, "USE_CONFLICT_FEATURES", False)
    assert not set(active_features()) & set(config.CONFLICT_FEATURES)
    assert "same_shop" in active_features() and "model_match" in active_features()


def test_records_must_be_in_record_id_order():
    with pytest.raises(ValueError):
        record_attributes([Record(1, "s", "a", {}), Record(0, "s", "b", {})])


def test_all_pairs():
    assert all_pairs([5, 2, 2, 9]).tolist() == [[2, 5], [2, 9], [5, 9]]


# ---------------------------------------------------------------------------
# Threshold tuning (hand-computable)
# ---------------------------------------------------------------------------
def test_tune_tau_by_hand():
    # 3 training duplicates; (4,5) was never proposed by LSH, so it is always an FN.
    G = {(0, 1), (2, 3), (4, 5)}
    C = [(0, 1), (0, 2), (2, 3), (1, 2)]
    s = [0.9, 0.8, 0.7, 0.2]
    # F1 = 2TP / (#predicted + |G|):
    #   tau=0.9: TP1/1 pred -> 2/4 = .50   tau=0.8: TP1/2 -> 2/5 = .40
    #   tau=0.7: TP2/3 pred -> 4/6 = .67   tau=0.2: TP2/4 -> 4/7 = .57
    tau, f1 = tune_tau(C, s, G)
    assert tau == 0.7 and f1 == pytest.approx(2 / 3)


def test_tune_tau_tie_goes_to_higher_threshold():
    G = {(0, 1), (2, 3)}
    C = [(0, 1), (4, 5), (6, 7), (2, 3)]
    s = [0.9, 0.8, 0.7, 0.6]
    # tau=0.9 -> 2/3; tau=0.6 -> 4/6 = 2/3 (tie) -> choose 0.9
    assert tune_tau(C, s, G) == (0.9, pytest.approx(2 / 3))


def test_tune_tau_never_splits_tied_scores():
    # two candidates with the same score: a threshold takes both or neither
    G = {(0, 1)}
    tau, f1 = tune_tau([(0, 1), (2, 3)], [0.5, 0.5], G)
    assert tau == 0.5 and f1 == pytest.approx(2 / 3)  # 2*1 / (2 predicted + 1 gold)


def test_tune_tau_degenerate_cases():
    assert tune_tau([], [], {(0, 1)}) == (math.inf, 0.0)
    assert tune_tau([(0, 2)], [0.9], {(0, 1)}) == (math.inf, 0.0)   # no candidate is a duplicate
    with pytest.raises(ValueError):
        tune_tau([(0, 1)], [0.5, 0.6], {(0, 1)})


def test_predict():
    C = np.array([[0, 1], [0, 2], [2, 3]])
    assert predict(C, np.array([0.9, 0.5, 0.7]), 0.7) == {(0, 1), (2, 3)}
    assert predict(C, np.array([0.9, 0.5, 0.7]), math.inf) == set()


# ---------------------------------------------------------------------------
# Leakage guard: gold labels may only enter through Verifier.fit
# ---------------------------------------------------------------------------
def test_gold_labels_only_used_in_fit():
    tree = ast.parse((Path(__file__).parent.parent / "src" / "verify_pairs.py").read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name != "fit":
            names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} | {a.arg for a in node.args.args}
            if {"gold", "true_pairs"} & names:
                offenders.append(node.name)
    assert offenders == []
    assert "gold" not in Verifier.score.__code__.co_varnames


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real():
    if not (config.DATA_ZIP.exists() or config.DATA_JSON.exists()):
        pytest.skip(f"dataset not found; download {config.DATA_URL} into {config.DATA_DIR}")
    from src.data_loader import load_dataset

    records, gold = load_dataset()
    rng = np.random.default_rng(0)
    train = sorted(set(rng.integers(0, len(records), len(records)).tolist()))
    return records, gold, record_attributes(records), train


def test_parse_rates_per_shop(real):
    records, _, attrs, _ = real
    assert all(b is not None for b in attrs.brand)
    for shop in {r.shop for r in records}:
        idx = [r.record_id for r in records if r.shop == shop]
        assert np.mean([attrs.size[i] is not None for i in idx]) >= 0.9, shop


def test_fit_is_deterministic_and_coefficients_have_expected_signs(real):
    _, gold, attrs, train = real
    v1 = Verifier().fit(attrs, train, gold)
    v2 = Verifier().fit(attrs, train, gold)
    c = v1.coefficients()
    assert c == v2.coefficients()
    assert c["model_match"] > 0
    assert c["model_conflict"] < 0 and c["brand_conflict"] < 0 and c["size_conflict"] < 0
    scores = v1.score(attrs, [(0, 1), (2, 3)])
    assert scores.shape == (2,) and np.all((0 <= scores) & (scores <= 1))


def test_sampled_training_option_runs(real):
    _, gold, attrs, train = real
    v = Verifier().fit(attrs, train, gold, training_pairs="sampled", seed=1)
    assert v.coefficients()["model_match"] > 0
