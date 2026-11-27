"""Sanity checks on src/config.py. No data file is needed."""

import math

import pytest

from src import config


def test_validate_passes():
    config.validate()


def test_design_decisions_are_locked_in():
    # Changing any of these is a deliberate decision: update this test too.
    assert config.LABEL_POLICY == "exact"
    assert config.PAIR_UNIVERSE == "all"
    assert config.SIGNATURE_LENGTH == 120
    assert config.N_BOOTSTRAPS == 20
    assert config.HEADLINE_MAX_TRAIN_FRACTION == 0.05


def test_representations():
    assert config.REPRESENTATIONS == ("words", "char3", "char4", "char5")


def test_band_grid_covers_all_divisors_of_n():
    grid = config.BAND_GRID
    assert len(grid) == 16  # 120 has 16 divisors
    assert all(b * r == 120 for b, r in grid)
    assert grid[0] == (120, 1)  # loosest
    assert grid[-1] == (1, 120)  # strictest
    assert [r for _, r in grid] == sorted(r for _, r in grid)


def test_band_grid_for_n100_matches_handoff_table():
    grid100 = set(config.band_grid(100))
    assert grid100 >= {(50, 2), (25, 4), (20, 5), (10, 10), (5, 20)}
    assert len(grid100) == 9  # vs 16 for n = 120


def test_lsh_thresholds_match_handoff_and_increase_with_r():
    assert config.lsh_threshold(50, 2) == pytest.approx(0.141, abs=1e-3)
    assert config.lsh_threshold(10, 10) == pytest.approx(0.794, abs=1e-3)
    thresholds = [config.lsh_threshold(b, r) for b, r in config.BAND_GRID[1:]]  # skip b=120,r=1
    assert all(t1 < t2 for t1, t2 in zip(thresholds, thresholds[1:]))
    assert config.lsh_threshold(1, 120) == 1.0
    assert all(0 < t <= 1 and math.isfinite(t) for t in thresholds)


def test_bootstrap_and_minhash_seeds():
    seeds = config.BOOTSTRAP_SEEDS
    assert len(seeds) == len(set(seeds)) == config.N_BOOTSTRAPS >= 5
    mh = [config.minhash_seed(s) for s in seeds]
    assert len(set(mh)) == len(mh)  # one distinct MinHash seed per bootstrap
    assert mh == [config.minhash_seed(s) for s in seeds]  # deterministic
    assert not set(mh) & set(seeds)


def test_paths_live_inside_project():
    for p in (config.DATA_DIR, config.DATA_ZIP, config.RESULTS_DIR, config.FIGURES_DIR, config.METRICS_CSV):
        assert p.is_absolute()
        assert config.PROJECT_ROOT in p.parents


def test_validate_rejects_inconsistent_grid(monkeypatch):
    monkeypatch.setattr(config, "BAND_GRID", config.BAND_GRID + ((7, 7),))
    with pytest.raises(ValueError):
        config.validate()


def test_validate_rejects_too_few_bootstraps(monkeypatch):
    monkeypatch.setattr(config, "N_BOOTSTRAPS", 4)
    monkeypatch.setattr(config, "BOOTSTRAP_SEEDS", (0, 1, 2, 3))
    with pytest.raises(ValueError):
        config.validate()
