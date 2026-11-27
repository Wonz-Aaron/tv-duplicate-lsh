"""Bootstrap experiment harness (Step 9). Entry point of the project.

    python -m src.experiments                        # all 20 bootstraps (main results)
    python -m src.experiments --n-bootstraps 2       # quick run
    python -m src.experiments --label-policy alnum --tag alnum          # sensitivity
    python -m src.experiments --no-conflict-features --tag noconflict   # ablation

Per bootstrap seed s (config.BOOTSTRAP_SEEDS):
  1. Draw N = 1624 indices with replacement (numpy Generator(s)).
     train = the distinct drawn records, test = the records never drawn (out-of-bag).
  2. Fit ONE verifier on pairs of training records (gold labels: training only).
  3. For each representation and each (b, r) in config.BAND_GRID, with the
     MinHash seed config.minhash_seed(s):
       a. TRAINING: signatures + LSH on training records -> training candidates
          -> tau maximising training F1 (training duplicates missed by LSH = FN).
       b. TEST: signatures + LSH on test records only -> test candidates ->
          verifier scores -> predict with the frozen tau -> metrics vs test gold.
  4. Reference "all_pairs": the verifier on ALL test pairs (no LSH), tau tuned
     on all training pairs. Fraction = 1 and PC = 1 by construction.
  5. Headline flag: within each (seed, representation), the (b, r) with the
     highest TRAINING F1 among settings with TRAINING fraction <= 5%
     (ties -> lower training fraction, then larger r); if none qualifies, the
     strictest setting.

Test gold labels are used only inside candidate_metrics / classification_metrics.

Outputs (results/):
  metrics{_tag}.csv   one row per seed x representation x (b, r) + reference rows (deterministic)
  timings{_tag}.csv   test-side wall-clock times (vary between runs, hence a separate file)
  verifier{_tag}.csv  per-seed verifier coefficients, fit time and split sizes
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from math import comb

import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_dataset, true_pairs
from src.evaluation import candidate_metrics, classification_metrics
from src.lsh import candidate_pair_array
from src.minhash import signatures
from src.normalize import normalize_titles
from src.representations import feature_sets
from src.verify_pairs import Verifier, active_features, all_pairs, predict, record_attributes, tune_tau

ALL_PAIRS = "all_pairs"  # representation label of the no-LSH reference rows


# ---------------------------------------------------------------------------
# Bootstrap split
# ---------------------------------------------------------------------------
def bootstrap_split(seed: int, n: int) -> tuple[list[int], list[int]]:
    """(train, test): distinct in-bag record_ids and out-of-bag record_ids, both sorted."""
    drawn = np.random.default_rng(seed).integers(0, n, size=n)
    in_bag = np.zeros(n, dtype=bool)
    in_bag[drawn] = True
    return np.flatnonzero(in_bag).tolist(), np.flatnonzero(~in_bag).tolist()


# ---------------------------------------------------------------------------
# Headline operating point
# ---------------------------------------------------------------------------
def select_headline(df: pd.DataFrame, max_train_fraction: float = config.HEADLINE_MAX_TRAIN_FRACTION) -> pd.DataFrame:
    """Add a boolean 'headline' column (rule fixed in Step 0; uses TRAINING columns only)."""
    df = df.copy()
    df["headline"] = False
    lsh_rows = df[df["representation"] != ALL_PAIRS]
    for _, g in lsh_rows.groupby(["seed", "representation"], sort=True):
        ok = g[g["train_fraction"] <= max_train_fraction]
        if len(ok):
            pick = ok.sort_values(["train_f1", "train_fraction", "r"], ascending=[False, True, False],
                                  kind="mergesort").index[0]
        else:
            pick = g.sort_values("r", ascending=False, kind="mergesort").index[0]
        df.loc[pick, "headline"] = True
    return df


# ---------------------------------------------------------------------------
# One bootstrap
# ---------------------------------------------------------------------------
def _score_matrix(n: int, pairs: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Dense lookup table S[i, j] = score of training pair (i, j); NaN elsewhere."""
    S = np.full((n, n), np.nan)
    S[pairs[:, 0], pairs[:, 1]] = scores
    return S


def run_bootstrap(seed: int, records, gold, attrs, representations: Sequence[str],
                  grid: Sequence[tuple[int, int]], label_policy: str, use_conflict_features: bool,
                  verbose: bool = True) -> tuple[list[dict], list[dict], dict]:
    N = len(records)
    train, test = bootstrap_split(seed, N)
    G_train = true_pairs(train, gold, label_policy)
    G_test = true_pairs(test, gold, label_policy)  # used ONLY in the metric calls below
    mh_seed = config.minhash_seed(seed)
    base = {"seed": seed, "n_train": len(train), "n_test": len(test),
            "n_train_gold": len(G_train), "label_policy": label_policy,
            "conflict_features": use_conflict_features}

    # --- verifier (training data only) ------------------------------------
    features = active_features() if use_conflict_features else tuple(
        f for f in config.VERIFIER_FEATURES if f not in config.CONFLICT_FEATURES)
    t0 = time.perf_counter()
    verifier = Verifier(features=features).fit(attrs, train, gold, policy=label_policy)
    t_fit = time.perf_counter() - t0
    train_pairs = all_pairs(train)
    if len(verifier.train_pairs_) == len(train_pairs):
        S_train = _score_matrix(N, verifier.train_pairs_, verifier.train_scores_)
    else:  # verifier was fitted on sampled pairs: score every training pair once
        S_train = _score_matrix(N, train_pairs, verifier.score(attrs, train_pairs))
    verifier_row = base | {"t_fit": t_fit} | {f"coef_{k}": v for k, v in verifier.coefficients().items()}

    metric_rows, timing_rows = [], []
    train_titles = normalize_titles(records[i].title for i in train)

    for rep in representations:
        # training side (not timed)
        train_sig = signatures(feature_sets(train_titles, rep), config.SIGNATURE_LENGTH, mh_seed)
        # test side (timed, as a deployed system would run it)
        t0 = time.perf_counter()
        test_sets = feature_sets(normalize_titles(records[i].title for i in test), rep)
        t_shingle = time.perf_counter() - t0
        t0 = time.perf_counter()
        test_sig = signatures(test_sets, config.SIGNATURE_LENGTH, mh_seed)
        t_minhash = time.perf_counter() - t0

        for b, r in grid:
            C_train, _ = candidate_pair_array(train_sig, b, r, train)
            tau, train_f1 = tune_tau(C_train, S_train[C_train[:, 0], C_train[:, 1]], G_train)
            train_cm = candidate_metrics(C_train, G_train, train)

            t0 = time.perf_counter()
            C_test, stats = candidate_pair_array(test_sig, b, r, test)
            t_lsh = time.perf_counter() - t0
            t0 = time.perf_counter()
            P = predict(C_test, verifier.score(attrs, C_test), tau)
            t_verify = time.perf_counter() - t0

            cm = candidate_metrics(C_test, G_test, test)
            clf = classification_metrics(P, G_test, test)
            metric_rows.append(base | {
                "representation": rep, "n": config.SIGNATURE_LENGTH, "b": b, "r": r,
                "threshold": config.lsh_threshold(b, r),
                "train_n_candidates": train_cm.n_candidates, "train_fraction": train_cm.fraction,
                "train_pc": train_cm.pc, "train_f1": train_f1, "tau": tau,
                "n_test_gold": cm.n_gold, "n_candidates": cm.n_candidates, "n_found": cm.n_found,
                "fraction": cm.fraction, "pq": cm.pq, "pc": cm.pc, "f1_star": cm.f1_star,
                "precision": clf.precision, "recall": clf.recall, "f1": clf.f1,
                "tp": clf.tp, "fp": clf.fp, "fn": clf.fn, "max_bucket": stats.max_bucket_size,
            })
            timing_rows.append({"seed": seed, "representation": rep, "b": b, "r": r,
                                "n_test": len(test), "t_shingle": t_shingle, "t_minhash": t_minhash,
                                "t_lsh": t_lsh, "t_verify": t_verify})

    # --- reference: verifier on ALL test pairs (no LSH) --------------------
    tau, train_f1 = tune_tau(train_pairs, S_train[train_pairs[:, 0], train_pairs[:, 1]], G_train)
    test_pairs = all_pairs(test)
    t0 = time.perf_counter()
    P = predict(test_pairs, verifier.score(attrs, test_pairs), tau)
    t_verify = time.perf_counter() - t0
    cm = candidate_metrics(test_pairs, G_test, test)
    clf = classification_metrics(P, G_test, test)
    metric_rows.append(base | {
        "representation": ALL_PAIRS, "n": np.nan, "b": np.nan, "r": np.nan, "threshold": np.nan,
        "train_n_candidates": len(train_pairs), "train_fraction": 1.0, "train_pc": 1.0,
        "train_f1": train_f1, "tau": tau, "n_test_gold": cm.n_gold, "n_candidates": cm.n_candidates,
        "n_found": cm.n_found, "fraction": cm.fraction, "pq": cm.pq, "pc": cm.pc, "f1_star": cm.f1_star,
        "precision": clf.precision, "recall": clf.recall, "f1": clf.f1,
        "tp": clf.tp, "fp": clf.fp, "fn": clf.fn, "max_bucket": np.nan,
    })
    timing_rows.append({"seed": seed, "representation": ALL_PAIRS, "b": np.nan, "r": np.nan,
                        "n_test": len(test), "t_shingle": np.nan, "t_minhash": np.nan,
                        "t_lsh": np.nan, "t_verify": t_verify})

    if verbose:
        print(f"seed {seed:2d}: train {len(train)} records / {len(G_train)} duplicates, "
              f"test {len(test)} records / {cm.n_gold} duplicates ({comb(len(test), 2):,} pairs)")
    return metric_rows, timing_rows, verifier_row


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------
def run(seeds: Sequence[int] = config.BOOTSTRAP_SEEDS, representations: Sequence[str] = config.REPRESENTATIONS,
        grid: Sequence[tuple[int, int]] = config.BAND_GRID, label_policy: str = config.LABEL_POLICY,
        use_conflict_features: bool = config.USE_CONFLICT_FEATURES, tag: str = "",
        write: bool = True, verbose: bool = True) -> pd.DataFrame:
    config.validate()
    # Giant buckets are expected for r <= 2; max_bucket is recorded in the CSV instead.
    logging.getLogger("src.lsh").setLevel(logging.ERROR)
    records, gold = load_dataset()
    attrs = record_attributes(records)  # per-record, label-free preprocessing
    metric_rows, timing_rows, verifier_rows = [], [], []
    start = time.perf_counter()
    for seed in seeds:
        m, t, v = run_bootstrap(seed, records, gold, attrs, representations, grid, label_policy,
                                use_conflict_features, verbose)
        metric_rows += m
        timing_rows += t
        verifier_rows.append(v)
    metrics = select_headline(pd.DataFrame(metric_rows))
    if write:
        suffix = f"_{tag}" if tag else ""
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(config.RESULTS_DIR / f"metrics{suffix}.csv", index=False)
        pd.DataFrame(timing_rows).to_csv(config.RESULTS_DIR / f"timings{suffix}.csv", index=False)
        pd.DataFrame(verifier_rows).to_csv(config.RESULTS_DIR / f"verifier{suffix}.csv", index=False)
    if verbose:
        print(f"\n{len(seeds)} bootstrap(s) in {time.perf_counter() - start:.0f}s")
        print(summarize(metrics))
    return metrics


def summarize(metrics: pd.DataFrame) -> str:
    """Mean (SD) over bootstraps of the headline setting per representation + reference."""
    rows = metrics[metrics["headline"] | (metrics["representation"] == ALL_PAIRS)]
    cols = ["fraction", "pq", "pc", "f1_star", "precision", "recall", "f1"]
    lines = [f"Headline setting per representation, mean (SD) over {metrics['seed'].nunique()} bootstrap(s)",
             f"{'representation':15}" + "".join(f"{c:>17}" for c in cols) + "   chosen (b,r)"]
    order = [r for r in [*config.REPRESENTATIONS, ALL_PAIRS] if r in set(rows["representation"])]
    for rep in order:
        g = rows[rows["representation"] == rep]
        cells = "".join(f"{g[c].mean():>9.4f} ({g[c].std(ddof=1) if len(g) > 1 else 0:.4f})" for c in cols)
        chosen = "" if rep == ALL_PAIRS else ", ".join(
            f"{int(b)}x{int(r)}:{n}" for (b, r), n in g.groupby(["b", "r"]).size().sort_index().items())
        lines.append(f"{rep:15}{cells}   {chosen}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Bootstrap evaluation of MinHash-LSH duplicate detection")
    p.add_argument("--n-bootstraps", type=int, default=config.N_BOOTSTRAPS,
                   help="use the first N seeds of config.BOOTSTRAP_SEEDS")
    p.add_argument("--representations", nargs="+", default=list(config.REPRESENTATIONS))
    p.add_argument("--label-policy", default=config.LABEL_POLICY, choices=config.LABEL_POLICIES)
    p.add_argument("--no-conflict-features", action="store_true")
    p.add_argument("--tag", default="", help="suffix for the output file names")
    a = p.parse_args(argv)
    run(seeds=config.BOOTSTRAP_SEEDS[: a.n_bootstraps], representations=a.representations,
        label_policy=a.label_policy, use_conflict_features=not a.no_conflict_features, tag=a.tag)


if __name__ == "__main__":
    main()
