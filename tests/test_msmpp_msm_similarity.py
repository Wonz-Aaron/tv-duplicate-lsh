"""Tests for the MSM similarity components (src/msmpp/msm_similarity.py)."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import src.msmpp.msm_similarity as ms
from src.msmpp.msm_similarity import (Components, hsim, lv_sim, msm_components, precompute,
                                      preprocess_kvp, qgram_sim, tmwm)

SRC = Path(__file__).parent.parent / "src" / "msmpp"


# ---------------------------------------------------------------------------
# q-grams (MSM Sect. 3.2), q = 3, padded with 2 dummy characters at each end
# ---------------------------------------------------------------------------
def test_qgram_identical_and_disjoint():
    assert qgram_sim("samsung", "samsung") == 1.0
    assert qgram_sim("abc", "xyz") == 0.0
    assert qgram_sim("", "") == 1.0


def test_qgram_hand_examples():
    # 'abc': ##a #ab abc bc$ c$$ ; 'abd': ##a #ab abd bd$ d$$ -> 2 shared of 5 + 5
    # distance = 3 + 3 = 6 -> (10 - 6) / 10
    assert math.isclose(qgram_sim("abc", "abd"), 0.4)
    # 'ab' (4 grams: ##a #ab ab$ b$$) vs 'abc' (5 grams) -> 2 shared
    # distance = (4 - 2) + (5 - 2) = 5 -> (9 - 5) / 9
    assert math.isclose(qgram_sim("ab", "abc"), 4 / 9)
    assert qgram_sim("ab", "abc") == qgram_sim("abc", "ab")


def test_preprocess_kvp():
    # D9: MSMP+ cleaning, then commas, slashes and whitespace removed
    assert preprocess_kvp("Screen Size, Diagonal / 46 Inches") == "screensizediagonal46inch"


# ---------------------------------------------------------------------------
# TMWM (MSM Sect. 2 / 3.2)
# ---------------------------------------------------------------------------
def test_levenshtein_similarity():
    assert math.isclose(lv_sim("kitten", "sitting"), 1 - 3 / 7)
    assert lv_sim("inch", "inch") == 1.0


def test_tmwm_identical_titles():
    assert tmwm("Samsung 46-Inch LED HDTV UN46ES6580", "Samsung 46-Inch LED HDTV UN46ES6580", 0.6) == 1.0


def test_tmwm_rule2_same_series_other_size():
    # cos = 1/3 <= alpha; 46inch vs 55inch: same non-numeric part, other number -> -1
    assert tmwm("samsung 46inch un46es6580", "samsung 55inch un55es6580", 0.6) == -1.0


def test_tmwm_hand_computed():
    # tokens A = ab1 cd, B = ab1 ef -> cos = 1/2 (not > 0.9)
    # length-weighted Levenshtein over all token pairs:
    #   (ab1,ab1) sim 1 weight 6; (ab1,ef) 0 w 5; (cd,ab1) 0 w 5; (cd,ef) 0 w 4 -> 6/20 = 0.3
    # name_sim = 0.5 * 0.5 + 0.5 * 0.3 = 0.4
    # model words ab1 = ab1 (same letters, same number) -> 0.5 * 1 + 0.5 * 0.4 = 0.7
    assert math.isclose(tmwm("ab1 cd", "ab1 ef", alpha=0.9), 0.7)
    assert tmwm("ab1 cd", "ab1 ef", alpha=0.9, beta=0.8) == -1.0      # step 5: not above beta
    assert tmwm("ab1 cd", "ab1 ef", alpha=0.4) == 1.0                 # step 1: cos 0.5 > alpha


def test_tmwm_in_between():
    s = tmwm("LG 47inch 1080p LED HDTV 47LN5400", "LG Electronics 47LN5400 47inch TV 1080p", alpha=0.9)
    assert 0 < s < 1


# ---------------------------------------------------------------------------
# KVP components (Algorithm 1 lines 9-32)
# ---------------------------------------------------------------------------
def test_kvp_hand_example_unmatched_keys_without_model_words():
    # keys: 'screensize' matches itself (sim 1); 'color'/'warranty' match nothing (no shared 3-grams)
    # values '46 inches' and '46"' both become '46inch' -> value sim 1
    # unmatched: Color 'Black' -> {} ; Warranty '1 year' -> {'1'} -> mw = 0 / 1
    fi = {"Screen Size": "46 inches", "Color": "Black"}
    fj = {"Screen Size": '46"', "Warranty": "1 year"}
    assert msm_components(fi, fj, gamma=0.6) == Components(1.0, 1, 1.0, 0.0, 2)


def test_kvp_hand_example_unmatched_keys_with_model_words():
    # 'weight' and 'shipping' share no 3-gram -> unmatched; both values give {'20.8'} -> mw = 1
    fi = {"Screen Size": "46 inches", "Weight": "20.8 lbs"}
    fj = {"Screen Size": '46"', "Shipping": "20.8 lbs"}
    assert msm_components(fi, fj, gamma=0.6) == Components(1.0, 1, 1.0, 1.0, 2)


def test_kvp_counts_every_key_pair_above_gamma():
    # 'screensize' vs 'screensize:' -> 10 shared of 12 + 13 grams, distance 2 + 3 = 5 -> 20/25 = 0.8
    assert math.isclose(qgram_sim("screensize", "screensize:"), 0.8)
    c = msm_components({"Screen Size": "46"}, {"Screen Size": "46", "Screen Size:": "46"}, gamma=0.6)
    assert c.m == 2 and c.min_features == 1          # m > minFeatures, as the pseudocode allows
    assert math.isclose(c.w, 1.8) and c.avg_sim == 1.0


# ---------------------------------------------------------------------------
# hSim (Algorithm 1 lines 34-42)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mu", [0.3, 0.65, 0.9])
@pytest.mark.parametrize("ratio", [(0, 3), (1, 3), (3, 3)])
def test_hsim_weights_sum_to_one(mu, ratio):
    m, min_f = ratio
    assert math.isclose(hsim(1.0, m, 1.0, min_f, title_sim=1.0, mu=mu), 1.0)    # theta1 + theta2 + mu = 1
    assert math.isclose(hsim(1.0, m, 1.0, min_f, title_sim=-1.0, mu=mu), 1.0)   # theta1 + theta2 = 1


def test_hsim_hand_example():
    # ratio 1/2; theta1 = 0.4 * 0.5 = 0.2; theta2 = 1 - 0.6 - 0.2 = 0.2
    # h = 0.2 * 0.5 + 0.2 * 0.2 + 0.6 * 0.8 = 0.62
    assert math.isclose(hsim(0.5, 1, 0.2, 2, title_sim=0.8, mu=0.6), 0.62)
    # title -1: theta1 = 0.5, theta2 = 0.5 -> 0.25 + 0.1 = 0.35
    assert math.isclose(hsim(0.5, 1, 0.2, 2, title_sim=-1.0, mu=0.6), 0.35)


def test_hsim_clamps_ratio():
    # D12: m / minFeatures = 2 -> clamped to 1, so theta2 = 0 and never negative
    assert math.isclose(hsim(1.0, 2, 0.0, 1, title_sim=-1.0, mu=0.6), 1.0)
    assert math.isclose(hsim(1.0, 2, 0.0, 1, title_sim=0.5, mu=0.6), 0.4 + 0.3)


def test_hsim_vectorized():
    args = dict(avg_sim=np.array([0.5, 0.5]), m=np.array([1, 1]), mw_perc=np.array([0.2, 0.2]),
                min_features=np.array([2, 2]), title_sim=np.array([0.8, -1.0]), mu=0.6)
    assert np.allclose(hsim(**args), [0.62, 0.35])


# ---------------------------------------------------------------------------
# precompute: fast version equals the line-by-line functions
# ---------------------------------------------------------------------------
def rec(title, shop, **features):
    return SimpleNamespace(title=title, shop=shop, features=features)


TOY = [
    rec("Samsung UN46ES6580 46-Inch 1080p 120Hz", "amazon.com",
        **{"Screen Size": "46 inches", "Weight": "20.8 lbs", "Brand": "Samsung"}),
    rec('Samsung 46" Class LED HDTV UN46ES6580', "newegg.com",
        **{"Screen Size:": '46"', "Product Weight": "20.8lbs", "Refresh Rate": "120 Hz"}),
    rec("Samsung UN55ES6580 55-Inch 1080p", "bestbuy.com",
        **{"Screen Size Class": "55 inches", "Weight": "35 lbs"}),
    rec("LG 47LN5400 47inch 1080p", "bestbuy.com", **{"Screen Size": "47 inches"}),
    rec("Unbranded 46inch 1080p TV", "thenerds.net", **{"Size": "46 inches", "Weight": "20 lbs"}),
]


def test_precompute_matches_reference():
    c = precompute(TOY, verbose=False)
    # eligible = different shop and not (both brands known and different);
    # 'Unbranded' has no listed brand, so it is eligible with everyone in another shop
    assert {tuple(p) for p in c["pairs"].tolist()} == {(0, 1), (0, 2), (1, 2), (0, 4), (1, 4), (2, 4), (3, 4)}
    for p, (i, j) in enumerate(c["pairs"].tolist()):
        for g, gamma in enumerate(ms.GAMMAS):
            ref = msm_components(TOY[i].features, TOY[j].features, gamma)
            got = (c["avg_sim"][g, p], c["m"][g, p], c["w"][g, p], c["mw_perc"][g, p], c["min_features"][p])
            assert np.allclose(ref, got)
        for k, alpha in enumerate(ms.ALPHAS):
            assert c["title_sim"][k, p] == tmwm(TOY[i].title, TOY[j].title, alpha)


def test_components_symmetric():
    for i, j in [(0, 1), (0, 4), (2, 4)]:
        for gamma in ms.GAMMAS:
            assert msm_components(TOY[i].features, TOY[j].features, gamma) == \
                msm_components(TOY[j].features, TOY[i].features, gamma)
        assert tmwm(TOY[i].title, TOY[j].title, 0.6) == tmwm(TOY[j].title, TOY[i].title, 0.6)


# ---------------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------------
def test_no_label_access():
    tree = ast.parse((SRC / "msm_similarity.py").read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"gold", "modelID", "url", "true_pairs"} & (names | attrs)
