"""Full MSMP+ (LSH + MSM) in the main pipeline's bootstrap protocol (MSMP+ Sect. 4.4).

For each bootstrap seed (src.experiments.bootstrap_split) and each t of the t-grid:
  TRAIN  MSMP+ features, MW and n on the in-bag records; signatures with the
         main pipeline's MinHash seed for this bootstrap; LSH at band_for_t(n, t)
         -> training candidates; (alpha, gamma, mu, eps) tuned by training F1 on
         them (non-candidates, same shop and diffBrand are infinite).
  TEST   the same on the out-of-bag records (their own MW and n, hence their own
         (b, r) for the same t) -> test candidates -> MSM with the tuned
         parameters -> predicted pairs.
One row per (seed, t) in results/msmpp_metrics.csv (representation "msmp+"), in the
main metrics.csv columns: b, r, n, threshold describe the TEST setting;
train_b, train_r, train_n_sig the training one. When a t gives the same (b, r)
as an earlier t on both train and test, the row repeats that result and has
dup = True (D7); dup rows are ignored for the headline and in plots.
Headline per seed: the main pipeline's select_headline (highest training F1 among
the t with training fraction <= 5%).

Gold labels enter only through true_pairs -> tune / training metrics (training)
and the test metric calls.

Run:  python -m src.msmpp.experiment [--n-bootstraps 20]
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src import config
from src.data_loader import load_dataset, true_pairs
from src.evaluation import candidate_metrics, classification_metrics
from src.experiments import bootstrap_split, select_headline
from src.lsh import candidate_pair_array
from src.minhash import signatures
from src.msmpp.brands import brand, eligible
from src.msmpp.clustering import predict, tune
from src.msmpp.lsh_stage import T_GRID, band_for_t, n_eligible_pairs
from src.msmpp.msm_similarity import load_or_precompute
from src.msmpp.representation import msmpp_feature_sets

REPRESENTATION = "msmp+"
OUT_CSV = config.RESULTS_DIR / "msmpp_metrics.csv"


def update_metrics_csv(rows: pd.DataFrame, path=OUT_CSV) -> None:
    """Replace the rows of rows' representation(s) in results/msmpp_metrics.csv; keep the others."""
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old["representation"].isin(rows["representation"].unique())]
        rows = pd.concat([old, rows], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False)


def _signatures(records, ids, seed):
    f = msmpp_feature_sets([records[i] for i in ids])
    return signatures(f.feature_sets, f.n_sig, config.minhash_seed(seed)), f.n_sig


def run_seed(seed: int, records, gold, cache, shops, brands) -> list[dict]:
    train, test = bootstrap_split(seed, len(records))
    G_train = true_pairs(train, gold, config.LABEL_POLICY)   # training only
    G_test = true_pairs(test, gold, config.LABEL_POLICY)     # metrics only

    t0 = time.perf_counter()
    sig_tr, n_tr = _signatures(records, train, seed)
    sig_te, n_te = _signatures(records, test, seed)
    t_minhash = time.perf_counter() - t0
    n_elig_test = n_eligible_pairs(test, shops, brands)

    rows, done = [], {}
    for t in T_GRID:
        b_tr, r_tr, _ = band_for_t(n_tr, t)
        b_te, r_te, thr_te = band_for_t(n_te, t)
        key = (b_tr, r_tr, b_te, r_te)
        dup = key in done
        if not dup:
            t0 = time.perf_counter()
            C_tr = candidate_pair_array(sig_tr[: b_tr * r_tr], b_tr, r_tr, train)[0]
            t_lsh_train = time.perf_counter() - t0

            t0 = time.perf_counter()
            res = tune(train, C_tr, cache, G_train)
            t_tune = time.perf_counter() - t0
            cm_tr = candidate_metrics(C_tr, G_train, train)

            t0 = time.perf_counter()
            C_te, stats = candidate_pair_array(sig_te[: b_te * r_te], b_te, r_te, test)
            t_lsh_test = time.perf_counter() - t0

            t0 = time.perf_counter()
            P = predict(test, C_te, cache, res.best)
            t_msm_test = time.perf_counter() - t0

            cm = candidate_metrics(C_te, G_test, test)
            clf = classification_metrics(P, G_test, test)
            done[key] = {
                "train_n_candidates": cm_tr.n_candidates, "train_fraction": cm_tr.fraction,
                "train_pc": cm_tr.pc, "train_f1": res.f1,
                "n_candidates": cm.n_candidates, "n_found": cm.n_found, "fraction": cm.fraction,
                "pq": cm.pq, "pc": cm.pc, "f1_star": cm.f1_star,
                "precision": clf.precision, "recall": clf.recall, "f1": clf.f1,
                "tp": clf.tp, "fp": clf.fp, "fn": clf.fn, "max_bucket": stats.max_bucket_size,
                "msm_fraction": int(eligible(C_te, shops, brands).sum()) / n_elig_test,
                "alpha": res.best.alpha, "gamma": res.best.gamma, "mu": res.best.mu, "eps": res.best.eps,
                "t_lsh_train": t_lsh_train, "t_tune": t_tune, "t_lsh_test": t_lsh_test, "t_msm_test": t_msm_test,
            }
        rows.append({
            "seed": seed, "n_train": len(train), "n_test": len(test), "n_train_gold": len(G_train),
            "label_policy": config.LABEL_POLICY, "conflict_features": np.nan,
            "representation": REPRESENTATION, "n": n_te, "b": b_te, "r": r_te, "threshold": thr_te,
            "tau": np.nan, "n_test_gold": len(G_test), "headline": False,
            "t": t, "n_sig": n_te, "train_b": b_tr, "train_r": r_tr, "train_n_sig": n_tr, "dup": dup,
            "t_minhash": t_minhash,
        } | done[key])
    return rows


def run(seeds: Sequence[int] = config.BOOTSTRAP_SEEDS, write: bool = True,
        verbose: bool = True) -> pd.DataFrame:
    logging.getLogger("src.lsh").setLevel(logging.ERROR)   # giant buckets at r <= 2 are expected
    records, gold = load_dataset()
    cache = load_or_precompute(records, verbose=verbose)   # label-free
    shops = [r.shop for r in records]
    brands = [brand(r) for r in records]                    # label-free
    start, rows = time.perf_counter(), []
    for seed in seeds:
        rows += run_seed(seed, records, gold, cache, shops, brands)
        if verbose:
            print(f"seed {seed:2d} done ({time.perf_counter() - start:.0f}s)")
    df = pd.DataFrame(rows)
    head = select_headline(df[~df["dup"]])["headline"]
    df.loc[head.index, "headline"] = head
    if write:
        update_metrics_csv(df)
    if verbose:
        print(f"\n{len(seeds)} bootstrap(s) in {time.perf_counter() - start:.0f}s")
        print(summarize(df))
    return df


def _ms(s: pd.Series) -> str:
    return f"{s.mean():>9.4f} ({s.std(ddof=1) if len(s) > 1 else 0:.4f})"


def summarize(df: pd.DataFrame) -> str:
    """Headline summary in the format of src.experiments.summarize, plus the replication checks."""
    from src.plots import interpolate_at   # the main pipeline's per-bootstrap interpolation

    cols = ["fraction", "pq", "pc", "f1_star", "precision", "recall", "f1"]
    lines = [f"Headline setting, mean (SD) over {df['seed'].nunique()} bootstrap(s)",
             f"{'representation':15}" + "".join(f"{c:>17}" for c in cols) + "   chosen (b,r) [test]"]
    head = df[df["headline"]]
    chosen = ", ".join(f"{int(b)}x{int(r)}:{n}" for (b, r), n in head.groupby(["b", "r"]).size().sort_index().items())
    lines.append(f"{REPRESENTATION:15}" + "".join(_ms(head[c]) for c in cols) + f"   {chosen}")

    d = df[~df["dup"]]
    lines.append("\nReplication check (per-bootstrap interpolation, mean (SD)):")
    for x, target, published in (("msm_fraction", 0.05, "~0.49"), ("fraction", 0.05, None)):
        v = interpolate_at(d.assign(fraction=d[x]), target, "f1")["f1"].dropna()
        lines.append(f"  F1 at {x} = {target}: {v.mean():.3f} ({v.std(ddof=1):.3f}), {len(v)} bootstraps"
                     + (f"   published MSMP+: {published}" if published else ""))
    viol = int((d["recall"] > d["pc"] + 1e-12).sum())
    # MSM never compares same-shop pairs, so recall (not PC) is capped at the share of cross-shop duplicates
    lines.append(f"\nChecks: recall <= PC in every row: {'yes' if viol == 0 else f'NO ({viol} rows)'}; "
                 f"max recall {d['recall'].max():.3f} (MSM cannot reach same-shop duplicates)")
    lines.append("\nMean over bootstraps per t:")
    lines.append(f"{'t':>5} {'b x r (test)':>13} {'fraction':>9} {'msm_frac':>9} {'PC':>6} {'F1*':>7}"
                 f" {'P':>6} {'R':>6} {'F1':>6} {'train F1':>9}")
    for t, g in df.groupby("t"):
        br = g.groupby(["b", "r"]).size().idxmax()
        lines.append(f"{t:5.2f} {f'{br[0]} x {br[1]}':>13} {g['fraction'].mean():9.4f} {g['msm_fraction'].mean():9.4f}"
                     f" {g['pc'].mean():6.3f} {g['f1_star'].mean():7.4f} {g['precision'].mean():6.3f}"
                     f" {g['recall'].mean():6.3f} {g['f1'].mean():6.3f} {g['train_f1'].mean():9.3f}")
    stages = ["t_minhash", "t_lsh_train", "t_tune", "t_lsh_test", "t_msm_test"]
    per_seed = {s: (df[df["t"] == 0][s].sum() if s == "t_minhash" else d[s].sum()) / df["seed"].nunique()
                for s in stages}
    lines.append("\nSeconds per bootstrap: " + ", ".join(f"{s[2:]} {v:.1f}" for s, v in per_seed.items()))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n-bootstraps", type=int, default=config.N_BOOTSTRAPS)
    args = p.parse_args(argv)
    run(seeds=tuple(range(args.n_bootstraps)))


if __name__ == "__main__":
    main()
