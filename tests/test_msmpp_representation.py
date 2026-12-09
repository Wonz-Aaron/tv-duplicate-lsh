"""Tests for MSMP+ cleaning and model words (src/msmpp/cleaning.py, representation.py)."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import config
from src.data_loader import load_dataset
from src.msmpp.cleaning import clean
from src.msmpp.representation import msmpp_feature_sets, title_model_words, value_model_words

SRC = Path(__file__).parent.parent / "src" / "msmpp"


def rec(title, **features):
    return SimpleNamespace(title=title, features=features)


# ---------------------------------------------------------------------------
# Cleaning: MSMP+ Table 1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    ('46"', "46inch"),
    ("46-Inch", "46inch"),
    ("46 inches", "46inch"),
    ("46 Inch", "46inch"),
    ("46inch", "46inch"),
    ("23 Inch", "23inch"),        # D2: step 3, not the paper's example '23 inch'
    ("46”", "46inch"),            # D2: other inch quotes found in the data
    ("46''", "46inch"),
    ("46″", "46inch"),
    ("120 Hz", "120hz"),
    ("240HZ", "240hz"),
    ("60Hertz", "60hz"),
    ("60 hertz", "60hz"),
    ("600-hz", "600hz"),
    ("120\thz", "120hz"),
])
def test_table1_variants(raw, expected):
    assert clean(raw) == expected


def test_clean_in_context():
    assert clean('Samsung 46" Class 1080p 120 Hz LED HDTV UN46ES6580') == \
        "samsung 46inch class 1080p 120hz led hdtv un46es6580"


def test_clean_leaves_other_text_alone():
    assert clean('The "Smart" TV') == 'the "smart" tv'       # quote not after a number
    assert clean("Screen Size inches") == "screen size inch"  # unit word unified, no number to join
    assert clean("pinches khz") == "pinches khz"              # only whole words


# ---------------------------------------------------------------------------
# Model words
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("token", ["720p", "un46es6580", "29pfl4508f7", "46inch", "120hz", "3d"])
def test_title_model_words_single(token):
    assert title_model_words(token) == {token}


def test_title_model_words_ignore_plain_words_and_numbers():
    assert title_model_words("samsung led hdtv 1080 class") == set()


def test_title_model_words_msmp_example_title():
    # MSMP (2016) Table 1, product 2, cleaned: same model words as its Table 2,
    # in lowercase (cleaning) and with '46-inch' joined to '46inch' (step 3).
    t = clean("Samsung UN46ES6580 46-Inch 1080p 120Hz 3D HDTV")
    assert title_model_words(t) == {"un46es6580", "46inch", "1080p", "120hz", "3d"}


@pytest.mark.parametrize("value, expected", [
    ("20.8 lbs", {"20.8"}),          # D3: per whitespace token
    ("20.8lbs", {"20.8"}),
    ("41.7", {"41.7"}),
    (clean("41.7 inches"), {"41.7"}),
    ("abc", set()),
    ("yes", set()),
    ("1920 x 1080", {"1920", "1080"}),
    ("1920x1080", set()),            # anchored: letters between numbers do not match
])
def test_value_model_words(value, expected):
    assert value_model_words(value) == expected


# ---------------------------------------------------------------------------
# Algorithm 1
# ---------------------------------------------------------------------------
def test_algorithm1_toy():
    a = rec("Samsung UN46ES6580 46-Inch LED HDTV")
    b = rec("Samsung LED HDTV", **{"Model": "UN46ES6580", "Weight": "20.8 lbs"})
    c = rec("LG 47LN5400 HDTV", **{"Weight": "20.8lbs", "Color": "Black"})
    f = msmpp_feature_sets([a, b, c])
    assert f.feature_sets[0] == {"un46es6580", "46inch"}
    # B's title has no model words; A's title model word occurs in B's values
    assert f.feature_sets[1] == {"un46es6580", "20.8"}
    assert f.feature_sets[2] == {"47ln5400", "20.8"}
    assert (f.n_title_mw, f.n_value_mw, f.n_mw, f.n_sig) == (3, 1, 4, 2)


def test_title_model_word_in_values_needs_the_set():
    # D5: MW is built from the records passed in. Without A, 'un46es6580'
    # is not a title model word, so B's value token is not a feature.
    b = rec("Samsung LED HDTV", Model="UN46ES6580")
    assert msmpp_feature_sets([b]).feature_sets[0] == frozenset()


def test_signature_length_rounds_up():
    f = msmpp_feature_sets([rec("a1 b2 c3")])
    assert (f.n_mw, f.n_sig) == (3, 2)


def test_deterministic_and_order_independent():
    recs = [rec("Samsung UN46ES6580 46-Inch"), rec("LG 47LN5400", Size="46 inches"),
            rec("Sony KDL40 40inch", Weight="20.8 lbs")]
    f1, f2 = msmpp_feature_sets(recs), msmpp_feature_sets(recs)
    assert f1 == f2
    f3 = msmpp_feature_sets(recs[::-1])
    assert f3.feature_sets[::-1] == f1.feature_sets and f3.n_mw == f1.n_mw


# ---------------------------------------------------------------------------
# Leakage: the modules only read titles and feature values
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("module", ["cleaning.py", "representation.py"])
def test_no_label_or_url_access(module):
    tree = ast.parse((SRC / module).read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    forbidden = {"gold", "modelID", "url", "true_pairs"}
    assert not forbidden & (names | attrs | strings)


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def records():
    if not (config.DATA_ZIP.exists() or config.DATA_JSON.exists()):
        pytest.skip(f"dataset not found; download {config.DATA_URL} into {config.DATA_DIR}")
    return load_dataset()[0]


def test_no_empty_feature_sets_on_real_data(records):
    f = msmpp_feature_sets(records)
    assert len(f.feature_sets) == len(records)
    assert min(len(s) for s in f.feature_sets) > 0
    assert f.n_sig == (f.n_mw + 1) // 2


def test_no_brand_words_as_features(records):
    counts = {}
    for s in msmpp_feature_sets(records).feature_sets:
        for w in s:
            counts[w] = counts.get(w, 0) + 1
    assert not {"samsung", "lg", "sony", "hdtv", "led"} & set(counts)
