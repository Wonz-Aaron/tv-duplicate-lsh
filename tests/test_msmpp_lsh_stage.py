"""Tests for the MSMP+ LSH stage and brand list (src/msmpp/lsh_stage.py, brands.py)."""

import ast
import itertools
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.msmpp.brands import brand, diff_brand, eligible
from src.msmpp.lsh_stage import T_GRID, band_for_t, evaluate_sample, lsh_candidates, n_eligible_pairs

SRC = Path(__file__).parent.parent / "src" / "msmpp"


def rec(title, shop="a.com", **features):
    return SimpleNamespace(title=title, shop=shop, features=features)


# ---------------------------------------------------------------------------
# t-grid and band_for_t (D7)
# ---------------------------------------------------------------------------
def test_t_grid():
    assert len(T_GRID) == 21 and T_GRID[0] == 0.0 and T_GRID[-1] == 1.0
    assert all(math.isclose(b - a, 0.05) for a, b in zip(T_GRID, T_GRID[1:]))


@pytest.mark.parametrize("n, t, expected", [
    # n = 4: r=1 -> (1/4) = 0.25, r=2 -> (1/2)^(1/2) = 0.707, r=3,4 -> b=1 -> 1.0
    (4, 0.0, (4, 1, 0.25)),
    (4, 0.5, (2, 2, math.sqrt(0.5))),   # |0.707-0.5| = 0.207 < |0.25-0.5| = 0.25
    (4, 1.0, (1, 4, 1.0)),              # tie among b = 1 -> larger b*r -> r = n
    (120, 0.0, (120, 1, 1 / 120)),
    (2, 0.9, (1, 2, 1.0)),
])
def test_band_for_t_hand_cases(n, t, expected):
    b, r, thr = band_for_t(n, t)
    assert (b, r) == expected[:2] and math.isclose(thr, expected[2])


@pytest.mark.parametrize("n", [1, 7, 120, 1475, 2015])
def test_band_for_t_properties(n):
    for t in T_GRID:
        b, r, thr = band_for_t(n, t)
        assert b >= 1 and r >= 1 and b * r <= n and b == n // r
        assert math.isclose(thr, (1 / b) ** (1 / r))
        # no other r is strictly closer to t
        assert all(abs((1 / (n // q)) ** (1 / q) - t) >= abs(thr - t) - 1e-12 for q in range(1, n + 1))


# ---------------------------------------------------------------------------
# Candidates = brute-force band comparison
# ---------------------------------------------------------------------------
def brute_force(sig, b, r, ids):
    out = set()
    for x, y in itertools.combinations(range(sig.shape[1]), 2):
        if any(np.array_equal(sig[k * r:(k + 1) * r, x], sig[k * r:(k + 1) * r, y]) for k in range(b)):
            out.add((min(ids[x], ids[y]), max(ids[x], ids[y])))
    return out


@pytest.mark.parametrize("b, r", [(12, 1), (6, 2), (4, 3), (3, 3), (2, 5), (1, 12), (1, 7)])
def test_candidates_equal_brute_force(b, r):
    rng = np.random.default_rng(0)
    sig = rng.integers(0, 3, size=(13, 15)).astype(np.uint64)  # 13 rows: b*r may be < n
    ids = rng.permutation(100)[:15].tolist()
    got = {tuple(p) for p in lsh_candidates(sig, b, r, ids).tolist()}
    assert got == brute_force(sig, b, r, ids)


def test_candidates_reject_too_many_rows():
    with pytest.raises(ValueError):
        lsh_candidates(np.zeros((5, 3), dtype=np.uint64), 2, 3, [0, 1, 2])


# ---------------------------------------------------------------------------
# Brands and eligibility (D8)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("title, features, expected", [
    ("Newegg.com - LG 47 Class 1080p HDTV - 47LN5400", {}, "lg"),
    ('Samsung 46" Class LED HDTV', {}, "samsung"),
    ("UN46ES6580 46-Inch HDTV", {"Brand": "Samsung"}, "samsung"),       # brand field fallback
    ("UN46ES6580 46-Inch HDTV", {"Brand Name": "LG Electronics"}, "lg"),
    ('Elite - 60" Class / LED / 1080p', {}, None),                       # product line, not a brand
    ("Unknown 32inch TV", {}, None),
])
def test_brand(title, features, expected):
    assert brand(rec(title, **features)) == expected


def test_diff_brand_needs_both_known():
    assert diff_brand("lg", "samsung")
    assert not diff_brand("lg", "lg")
    assert not diff_brand("lg", None) and not diff_brand(None, None)


def test_eligible_mask_and_count():
    shops = ["a", "b", "a", "c"]
    brands = ["lg", "lg", "lg", "sony"]
    pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 3], [2, 1]])
    #               ok     same shop  lg/sony  lg/sony  ok
    assert eligible(pairs, shops, brands).tolist() == [True, False, False, False, True]
    brands_unknown = ["lg", "lg", "lg", None]
    assert eligible(pairs, shops, brands_unknown).tolist() == [True, False, True, True, True]
    assert n_eligible_pairs([0, 1, 2, 3], shops, brands) == 2         # (0,1), (1,2)
    assert n_eligible_pairs([0, 1, 2, 3], shops, brands_unknown) == 5  # + (0,3), (1,3), (2,3)


# ---------------------------------------------------------------------------
# One sample end to end (toy data)
# ---------------------------------------------------------------------------
def test_evaluate_sample_toy():
    records = [
        rec("Samsung UN46ES6580 46-Inch 1080p 120Hz", "amazon.com", Weight="20.8 lbs"),
        rec('Samsung 46" 1080p 240Hz LED HDTV UN46ES6580', "newegg.com", Weight="20.8lbs"),
        rec("Toshiba 32SL410U 32 inch 720p 60Hz", "newegg.com"),
        rec('Toshiba - 32" / LED / 720p / 60Hz / HDTV', "bestbuy.com", Model="32SL410U"),
        rec("LG 47LN5400 47inch 1080p 120hz", "bestbuy.com"),
    ]
    shops = [r.shop for r in records]
    brands = [brand(r) for r in records]
    G = {(0, 1), (2, 3)}
    rows = evaluate_sample(records, range(5), G, mh_seed=1_000_000, shops=shops, brands=brands)
    assert len(rows) == len(T_GRID)
    assert rows[0]["fraction"] >= rows[-1]["fraction"]
    for row in rows:
        assert 0 <= row["fraction"] <= 1 and 0 <= row["msm_fraction"] <= 1
        assert row["n_gold"] == 2 and row["b"] * row["r"] <= row["n_sig"]
    seen = set()
    for row in rows:  # dup flags mark repeated (b, r)
        assert row["dup"] == ((row["b"], row["r"]) in seen)
        seen.add((row["b"], row["r"]))
    # determinism (wall-clock timings excluded)
    strip = lambda rs: [{k: v for k, v in r.items() if not k.startswith("t_")} for r in rs]
    assert strip(rows) == strip(evaluate_sample(records, range(5), G, 1_000_000, shops, brands))
    # hand check: eligible pairs are exactly the two true duplicates (other pairs: same shop or other brand)
    assert rows[0]["n_eligible"] == 2


# ---------------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------------
def test_brands_never_touch_labels():
    tree = ast.parse((SRC / "brands.py").read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not {"gold", "modelID", "url", "true_pairs", "G"} & (names | attrs)


def test_lsh_stage_uses_labels_only_for_metrics():
    """`gold` only feeds true_pairs; `G` only feeds candidate_metrics (or is passed through)."""
    tree = ast.parse((SRC / "lsh_stage.py").read_text(encoding="utf-8"))
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    allowed = {"gold": {"true_pairs"}, "G": {"candidate_metrics", "evaluate_sample"}}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in allowed and isinstance(node.ctx, ast.Load):
            call = parents[node]
            assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) \
                and call.func.id in allowed[node.id], f"{node.id} used outside {allowed[node.id]}"
