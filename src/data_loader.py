"""Leak-safe loading of the TV dataset (Step 2).

``load_dataset`` returns TWO separate objects:

* ``records`` -- what a predictor may see: record_id, shop, title, features.
  The ``modelID`` and ``url`` fields are not copied, and the featuresMap keys
  in ``config.LEAKY_FEATURE_KEYS`` (the modelID under another name) are dropped.
* ``gold`` -- ``gold[record_id]`` is the raw modelID, for training labels and
  evaluation only. Never pass it to normalization, features, MinHash, LSH or
  test-time scoring.

record_ids 0..N-1 come from a seeded permutation of the listings rather than
file order, because the file is grouped by modelID (file order would give
duplicates consecutive ids, which is a leak waiting to happen).

Run ``python -m src.data_loader`` for a summary and sample pairs.
"""

from __future__ import annotations

import itertools
import json
import re
import zipfile
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from src import config

Pair = tuple[int, int]

_REQUIRED_KEYS = frozenset({"shop", "title", "modelID", "url", "featuresMap"})


@dataclass(frozen=True, slots=True)
class Record:
    """One listing as seen by the predictor. Deliberately has no modelID/url."""

    record_id: int
    shop: str
    title: str
    features: Mapping[str, str]  # read-only view of featuresMap minus leaky keys


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _default_path() -> Path:
    if config.DATA_JSON.exists():
        return config.DATA_JSON
    if config.DATA_ZIP.exists():
        return config.DATA_ZIP
    raise FileNotFoundError(
        f"Dataset not found. Download {config.DATA_URL} and place it at {config.DATA_ZIP}"
    )


def _read_raw(path: Path) -> dict:
    """Read the raw JSON object from a .zip (containing the .json) or a .json file."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            members = [n for n in zf.namelist() if n.endswith(config.DATA_JSON_NAME)]
            if len(members) != 1:
                raise ValueError(f"expected exactly one {config.DATA_JSON_NAME} in {path}, found {members}")
            raw = zf.read(members[0])
    else:
        raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("top level of the dataset must be a JSON object {modelID: [listings]}")
    return data


def _flatten(raw: dict) -> list[dict]:
    """Flatten {modelID: [listing, ...]} into a list, validating each listing."""
    flat = []
    for group_key, listings in raw.items():
        for listing in listings:
            missing = _REQUIRED_KEYS - listing.keys()
            if missing:
                raise ValueError(f"listing in group {group_key!r} misses keys {sorted(missing)}")
            if listing["modelID"] != group_key:
                raise ValueError(f"modelID {listing['modelID']!r} != group key {group_key!r}")
            if not isinstance(listing["title"], str) or not listing["title"].strip():
                raise ValueError(f"empty or non-string title in group {group_key!r}")
            flat.append(listing)
    return flat


def load_dataset(
    path: str | Path | None = None, seed: int = config.RECORD_ID_SEED
) -> tuple[tuple[Record, ...], tuple[str, ...]]:
    """Return ``(records, gold)`` with ``records[i].record_id == i``.

    ``gold[i]`` is the raw modelID of record i (gold label; evaluation only).
    """
    flat = _flatten(_read_raw(Path(path) if path is not None else _default_path()))
    order = np.random.default_rng(seed).permutation(len(flat))

    records: list[Record] = []
    gold: list[str] = []
    for record_id, src_idx in enumerate(order):
        listing = flat[int(src_idx)]
        features = {
            str(k): str(v) for k, v in listing["featuresMap"].items() if k not in config.LEAKY_FEATURE_KEYS
        }
        # Only these four fields are copied: modelID and url never enter a Record.
        records.append(Record(record_id, listing["shop"], listing["title"], MappingProxyType(features)))
        gold.append(listing["modelID"])
    return tuple(records), tuple(gold)


# ---------------------------------------------------------------------------
# Gold labels (training / evaluation only)
# ---------------------------------------------------------------------------
def _canonical(model_id: str, policy: str) -> str:
    if policy == "exact":
        return model_id
    if policy == "casefold":
        return model_id.casefold()
    if policy == "alnum":
        return re.sub(r"[^0-9a-z]", "", model_id.lower())
    raise ValueError(f"unknown label policy {policy!r}; expected one of {config.LABEL_POLICIES}")


def gold_labels(gold: Sequence[str], policy: str = config.LABEL_POLICY) -> tuple[str, ...]:
    """Gold label per record_id under ``policy`` ("exact", "casefold" or "alnum")."""
    return tuple(_canonical(m, policy) for m in gold)


def true_pairs(
    record_ids: Iterable[int], gold: Sequence[str], policy: str = config.LABEL_POLICY
) -> set[Pair]:
    """All unordered duplicate pairs (i, j), i < j, among ``record_ids``.

    Repeated ids (e.g. a bootstrap sample drawn with replacement) are counted once.
    """
    ids = sorted(set(record_ids))
    if ids and (ids[0] < 0 or ids[-1] >= len(gold)):
        raise IndexError("record_id out of range")
    groups: dict[str, list[int]] = defaultdict(list)
    for rid in ids:  # sorted -> combinations below yield i < j
        groups[_canonical(gold[rid], policy)].append(rid)
    return {pair for members in groups.values() for pair in itertools.combinations(members, 2)}


def n_pairs(n: int) -> int:
    """Number of unordered pairs among n records."""
    return n * (n - 1) // 2


# ---------------------------------------------------------------------------
# Eyeballing helper
# ---------------------------------------------------------------------------
def _main() -> None:
    records, gold = load_dataset()
    all_ids = range(len(records))
    positives = sorted(true_pairs(all_ids, gold))
    print(f"{len(records)} records, {len(set(gold))} modelID groups, {len(positives)} exact positive pairs")

    rng = np.random.default_rng(config.DIAG_SEED)

    def show(i: int, j: int) -> None:
        print(f"  [{i:4d}] {records[i].shop:13s} {records[i].title}")
        print(f"  [{j:4d}] {records[j].shop:13s} {records[j].title}\n")

    print("\n5 random POSITIVE pairs:")
    for k in rng.choice(len(positives), size=5, replace=False):
        show(*positives[k])

    print("5 random NEGATIVE pairs:")
    positive_set, shown = set(positives), 0
    while shown < 5:
        i, j = sorted(int(x) for x in rng.choice(len(records), size=2, replace=False))
        if (i, j) not in positive_set:
            show(i, j)
            shown += 1


if __name__ == "__main__":
    _main()
