"""Step 4: representation tests (no data needed)."""

import pytest

from src import config
from src.data_loader import Record
from src.representations import (
    REGISTRY,
    char_ngrams,
    feature_sets,
    get_representation,
    jaccard,
    record_feature_sets,
    word_unigrams,
)


def test_char_ngrams_hand_checked():
    assert char_ngrams("qn90b", 3) == {"qn9", "n90", "90b"}
    assert char_ngrams("qn90b", 4) == {"qn90", "n90b"}
    assert char_ngrams("qn90b", 5) == {"qn90b"}


def test_char_ngrams_include_spaces():
    assert char_ngrams("lg 55", 3) == {"lg ", "g 5", " 55"}


def test_char_ngrams_collapse_duplicates():
    # "aaaa" has three 2-gram windows but only one distinct 2-gram
    assert char_ngrams("aaaa", 2) == {"aa"}
    assert char_ngrams("abab", 2) == {"ab", "ba"}


def test_count_of_windows_for_distinct_text():
    text = "samsung un46es6580"  # 18 characters
    assert len(char_ngrams(text, 4)) <= len(text) - 4 + 1 == 15


def test_short_text_rule():
    assert char_ngrams("ab", 3) == {"ab"}
    assert char_ngrams("abc", 3) == {"abc"}  # exactly k -> one window
    with pytest.raises(ValueError):
        char_ngrams("", 3)
    with pytest.raises(ValueError):
        char_ngrams("abc", 0)


def test_word_unigrams():
    assert word_unigrams("lg 55inch led led") == {"lg", "55inch", "led"}
    with pytest.raises(ValueError):
        word_unigrams("   ")


def test_returns_frozensets_and_is_deterministic():
    for rep in REGISTRY.values():
        a, b = rep("sharp lc80le650u"), rep("sharp lc80le650u")
        assert isinstance(a, frozenset) and a == b


def test_registry_matches_config():
    assert set(REGISTRY) == set(config.REPRESENTATIONS) == {"words", "char3", "char4", "char5"}
    assert get_representation("char4")("qn90b") == {"qn90", "n90b"}
    with pytest.raises(ValueError):
        get_representation("char9")


def test_feature_sets_and_record_feature_sets():
    titles = ["sharp lc80le650u", "lg 55inch"]
    assert feature_sets(titles, "words") == ({"sharp", "lc80le650u"}, {"lg", "55inch"})
    records = [Record(0, "newegg.com", "Newegg.com - Sharp LC-80LE650U", {})]
    # normalization happens first: shop prefix gone, hyphen joined
    assert record_feature_sets(records, "words") == ({"sharp", "lc80le650u"},)


def test_jaccard_hand_checked():
    a, b = frozenset({"ab", "bc", "cd", "de"}), frozenset({"ab", "bc", "cd", "df"})
    assert jaccard(a, b) == pytest.approx(3 / 5)  # the handoff's worked example
    assert jaccard(a, a) == 1.0
    assert jaccard(a, frozenset({"zz"})) == 0.0
    with pytest.raises(ValueError):
        jaccard(a, frozenset())


def test_hyphen_variant_identical_after_normalization():
    # Both spellings of the Sharp model end up with identical feature sets.
    r1 = Record(0, "bestbuy.com", "LC-80LE650U", {})
    r2 = Record(1, "newegg.com", "LC80LE650U", {})
    for name in REGISTRY:
        s1, s2 = record_feature_sets([r1, r2], name)
        assert s1 == s2
