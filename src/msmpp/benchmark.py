"""MSM benchmark without LSH, in the main pipeline's bootstrap protocol (MSM Sect. 4).

Per bootstrap seed (the main pipeline's bootstrap_split):
  TRAIN  every pair of the in-bag records is a candidate; MSM compares the
         eligible ones (other shop, not diffBrand), the rest are infinite.
         (alpha, gamma, mu, eps) tuned by training F1 (src.msmpp.clustering.tune).
  TEST   the same on the out-of-bag records with the tuned parameters;
         precision, recall, F1 with src.evaluation.classification_metrics
         (exact labels, all pairs). PQ, PC, F1* and fraction are those of
         "every pair is a candidate" (fraction = 1), like the main pipeline's
         all_pairs rows.
Rows go to results/msmpp_metrics.csv with representation "msm_all_pairs", in the
main metrics.csv columns plus the MSM parameters. Rows of other representations
in that file are kept.

Gold labels enter only through true_pairs -> tune (training) and the metric calls (test).

Run:  python -m src.msmpp.benchmark [--n-bootstraps 20]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_dataset, true_pairs
from src.evaluation import candidate_metrics, classification_metrics
from src.experiments import bootstrap_split
from src.msmpp.clustering import predict, tune
from src.msmpp.msm_similarity import load_or_precompute
from src.verify_pairs import all_pairs

REPRESENTATION = "msm_all_pairs"
OUT_CSV = config.RESULTS_DIR / "msmpp_metrics.csv"


def update_metrics_csv(rows: pd.DataFrame, path=OUT_CSV) -> None:
    """Replace the rows of rows' representation(s) in results/msmpp_metrics.csv; keep the others."""
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old["representation"].isin(rows["representation"].unique())]
        rows = pd.concat([old, rows], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False)


def run_seed(seed: int, records, gold, cache) -> dict:
    train, test = bootstrap_split(seed, len(records))
    G_train = true_pairs(train, gold, config.LABEL_POLICY)   # tuning on training data only
    G_test = true_pairs(test, gold, config.LABEL_POLICY)     # metrics only

    t0 = time.perf_counter()
    res = tune(train, all_pairs(train), cache, G_train)
    t_tune = time.perf_counter() - t0

    t0 = time.perf_counter()
    test_pairs = all_pairs(test)
    P = predict(test, test_pairs, cache, res.best)
    t_test = time.perf_counter() - t0
    cm = candidate_metrics(test_pairs, G_test, test)
    clf = classification_metrics(P, G_test, test)
    return {
        "seed": seed, "n_train": len(train), "n_test": len(test), "n_train_gold": len(G_train),
        "label_policy": config.LABEL_POLICY, "conflict_features": np.nan,
        "representation": REPRESENTATION, "n": np.nan, "b": np.nan, "r": np.nan, "threshold": np.nan,
        "train_n_candidates": len(train) * (len(train) - 1) // 2, "train_fraction": 1.0,
        "train_pc": 1.0, "train_f1": res.f1, "tau": np.nan,
        "n_test_gold": len(G_test), "n_candidates": cm.n_candidates, "n_found": cm.n_found,
        "fraction": cm.fraction, "pq": cm.pq, "pc": cm.pc, "f1_star": cm.f1_star,
        "precision": clf.precision, "recall": clf.recall, "f1": clf.f1,
        "tp": clf.tp, "fp": clf.fp, "fn": clf.fn, "max_bucket": np.nan, "headline": False,
        # MSMP+ extras
        "t": np.nan, "n_sig": np.nan, "msm_fraction": 1.0,
        "alpha": res.best.alpha, "gamma": res.best.gamma, "mu": res.best.mu, "eps": res.best.eps,
        "t_tune": t_tune, "t_test": t_test,
    }


def run(seeds: Sequence[int] = config.BOOTSTRAP_SEEDS, write: bool = True,
        verbose: bool = True) -> pd.DataFrame:
    records, gold = load_dataset()
    cache = load_or_precompute(records, verbose=verbose)   # label-free
    rows = []
    for seed in seeds:
        rows.append(run_seed(seed, records, gold, cache))
        if verbose:
            r = rows[-1]
            print(f"seed {seed:2d}: train {r['n_train']} / {r['n_train_gold']} dup, test {r['n_test']} / "
                  f"{r['n_test_gold']} dup | alpha {r['alpha']} gamma {r['gamma']} mu {r['mu']} eps {r['eps']} | "
                  f"train F1 {r['train_f1']:.3f} | test P {r['precision']:.3f} R {r['recall']:.3f} "
                  f"F1 {r['f1']:.3f} | {r['t_tune']:.1f}s")
    df = pd.DataFrame(rows)
    if write:
        update_metrics_csv(df)
    if verbose:
        print(summarize(df))
    return df


def summarize(df: pd.DataFrame) -> str:
    def ms(col):
        return f"{df[col].mean():.3f} ({df[col].std(ddof=1):.3f})" if len(df) > 1 else f"{df[col].iloc[0]:.3f}"

    out = [f"\nMSM without LSH, {len(df)} bootstrap(s), mean (SD):",
           f"  precision {ms('precision')}  recall {ms('recall')}  F1 {ms('f1')}  (train F1 {ms('train_f1')})",
           "  published: F1 0.475 (MSM paper, Table 4); 0.525 (as cited by MSMP / MSMP+)",
           "  chosen parameters (value: number of bootstraps):"]
    for p in ("alpha", "gamma", "mu", "eps"):
        counts = df[p].value_counts().sort_index()
        out.append(f"    {p:<6}" + "  ".join(f"{v:g}: {n}" for v, n in counts.items())
                   + f"   (MSM mean {dict(alpha=0.602, gamma=0.756, mu=0.650, eps=0.522)[p]})")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n-bootstraps", type=int, default=config.N_BOOTSTRAPS)
    args = p.parse_args(argv)
    run(seeds=tuple(range(args.n_bootstraps)))


if __name__ == "__main__":
    main()
