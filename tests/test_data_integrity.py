"""Step 2: dataset integrity and leakage tests.

Synthetic tests always run. Tests marked with the ``dataset`` fixture need
data/TVs-all-merged.zip (or the extracted .json) and are skipped otherwise.
"""

import dataclasses
import json
import zipfile
from collections import Counter

import pytest

from src import config
from src.data_loader import Record, gold_labels, load_dataset, n_pairs, true_pairs


# ---------------------------------------------------------------------------
# Synthetic tests (no data needed)
# ---------------------------------------------------------------------------
TOY_GOLD = ("LC-70LE550U", "A1", "LC70LE550U", "A1", "e470i-A0", "E470I-A0", "B2")


def test_gold_label_policies():
    assert gold_labels(TOY_GOLD, "exact") == TOY_GOLD
    assert gold_labels(TOY_GOLD, "casefold")[4:6] == ("e470i-a0", "e470i-a0")
    assert gold_labels(TOY_GOLD, "alnum")[0] == gold_labels(TOY_GOLD, "alnum")[2] == "lc70le550u"
    with pytest.raises(ValueError):
        gold_labels(TOY_GOLD, "nonsense")


def test_true_pairs_per_policy():
    ids = range(len(TOY_GOLD))
    assert true_pairs(ids, TOY_GOLD, "exact") == {(1, 3)}
    assert true_pairs(ids, TOY_GOLD, "casefold") == {(1, 3), (4, 5)}
    assert true_pairs(ids, TOY_GOLD, "alnum") == {(0, 2), (1, 3), (4, 5)}


def test_true_pairs_ordering_duplicates_and_subsets():
    # unsorted input with repeats (as in a bootstrap draw) -> each pair once, i < j
    assert true_pairs([3, 1, 1, 3, 3], TOY_GOLD, "exact") == {(1, 3)}
    assert true_pairs([1, 0, 2], TOY_GOLD, "exact") == set()  # partner 3 not in subset
    assert true_pairs([], TOY_GOLD) == set()
    with pytest.raises(IndexError):
        true_pairs([0, 99], TOY_GOLD)


def test_n_pairs():
    assert [n_pairs(n) for n in (0, 1, 2, 5)] == [0, 0, 1, 10]
    assert n_pairs(1624) == 1_317_876


def _write_json(tmp_path, obj):
    p = tmp_path / config.DATA_JSON_NAME
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def _listing(model_id, **overrides):
    base = {"shop": "s", "title": "t", "modelID": model_id, "url": "u", "featuresMap": {}}
    return base | overrides


def test_loader_rejects_modelid_mismatch(tmp_path):
    with pytest.raises(ValueError, match="group key"):
        load_dataset(_write_json(tmp_path, {"A": [_listing("B")]}))


def test_loader_rejects_missing_keys_and_empty_titles(tmp_path):
    bad = _listing("A")
    del bad["url"]
    with pytest.raises(ValueError, match="misses keys"):
        load_dataset(_write_json(tmp_path, {"A": [bad]}))
    with pytest.raises(ValueError, match="title"):
        load_dataset(_write_json(tmp_path, {"A": [_listing("A", title="  ")]}))


def test_loader_drops_leaky_fields_on_toy_data(tmp_path):
    fm = {"Product Model:": "A", "Manufacturer Part Number:": "A", "Brand": "Sony"}
    records, gold = load_dataset(_write_json(tmp_path, {"A": [_listing("A", featuresMap=fm)]}))
    assert gold == ("A",)
    assert dict(records[0].features) == {"Brand": "Sony"}


# ---------------------------------------------------------------------------
# Real-data tests
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def dataset():
    if not (config.DATA_ZIP.exists() or config.DATA_JSON.exists()):
        pytest.skip(f"dataset not found; download {config.DATA_URL} into {config.DATA_DIR}")
    return load_dataset()


@pytest.fixture(scope="module")
def positives(dataset):
    records, gold = dataset
    return {p: true_pairs(range(len(records)), gold, p) for p in config.LABEL_POLICIES}


def test_record_and_group_counts(dataset):
    records, gold = dataset
    assert len(records) == len(gold) == 1624
    assert [r.record_id for r in records] == list(range(1624))
    assert len(set(gold)) == 1262


def test_shop_counts(dataset):
    records, _ = dataset
    assert Counter(r.shop for r in records) == {
        "bestbuy.com": 773, "newegg.com": 668, "amazon.com": 163, "thenerds.net": 20,
    }


def test_group_sizes(dataset):
    _, gold = dataset
    assert Counter(Counter(gold).values()) == {1: 933, 2: 300, 3: 25, 4: 4}


def test_pair_counts(dataset, positives):
    records, _ = dataset
    assert n_pairs(len(records)) == 1_317_876
    same_shop_pairs = sum(n_pairs(c) for c in Counter(r.shop for r in records).values())
    assert n_pairs(len(records)) - same_shop_pairs == 783_327  # cross-shop pairs
    exact = positives["exact"]
    assert len(exact) == 399
    assert sum(records[i].shop == records[j].shop for i, j in exact) == 12
    assert len(positives["casefold"]) == 412
    assert len(positives["alnum"]) == 458


def test_positive_pairs_are_well_formed(positives):
    for pairs in positives.values():
        assert all(i < j for i, j in pairs)
    # looser policies only add pairs
    assert positives["exact"] <= positives["casefold"] <= positives["alnum"]


def test_predictor_side_has_no_gold_fields(dataset):
    records, _ = dataset
    field_names = {f.name for f in dataclasses.fields(Record)}
    assert field_names == {"record_id", "shop", "title", "features"}
    for r in records:
        assert not hasattr(r, "modelID") and not hasattr(r, "url")
        assert not (config.LEAKY_FEATURE_KEYS & r.features.keys())
    with pytest.raises(TypeError):  # features are read-only
        records[0].features["x"] = "y"
    with pytest.raises(dataclasses.FrozenInstanceError):
        records[0].title = "changed"


def test_record_ids_carry_no_group_information(dataset, positives):
    # In file order almost every duplicate pair would be adjacent. After the
    # seeded shuffle about 2 * 399 / 1624 ~ 0.5 adjacent pairs are expected.
    adjacent = sum(j - i == 1 for i, j in positives["exact"])
    assert adjacent < 10


def test_loading_is_deterministic(dataset):
    records, gold = dataset
    records2, gold2 = load_dataset()
    assert records2 == records and gold2 == gold
    records3, gold3 = load_dataset(seed=config.RECORD_ID_SEED + 1)
    assert gold3 != gold and sorted(gold3) == sorted(gold)  # same data, new order


def test_zip_and_json_give_identical_results(dataset, tmp_path):
    if not config.DATA_ZIP.exists():
        pytest.skip("zip not present")
    with zipfile.ZipFile(config.DATA_ZIP) as zf:
        member = next(n for n in zf.namelist() if n.endswith(config.DATA_JSON_NAME))
        extracted = tmp_path / config.DATA_JSON_NAME
        extracted.write_bytes(zf.read(member))
    assert load_dataset(config.DATA_ZIP) == load_dataset(extracted)
