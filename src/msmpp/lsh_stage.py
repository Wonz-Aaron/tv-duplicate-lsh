"""MSMP+ MinHash + LSH stage and the LSH-only replication check (MSMP+ Sect. 3.3, 4.3).

Signatures: src/minhash.signatures with n = ceil(|MW| / 2) from M1 (D6).
t-grid: 0, 0.05, ..., 1 (MSMP+ Sect. 4.3: "from 0 to 1 with a step size of 0.05").
(b, r) for a t (D7): r >= 1, b = floor(n / r), the realised threshold
(1/b)^(1/r) nearest to t; ties -> larger b*r, then smaller r. Only the first
b*r signature rows are used (src/lsh needs b*r == number of rows).
Several t can map to the same (b, r) for a given n: candidates are computed
once and the later rows are flagged dup=True (they are left out of the
interpolations; D7 "drop duplicate (b, r)").

Two LSH-only evaluations (no MSM), written to results/msmpp_lsh.csv:
  paper      : MSMP+ Sect. 4.3 - the distinct in-bag records of each bootstrap
               (~63%) are the sample; MW, n and signatures are built on it.
  harmonized : the main pipeline's bootstrap_split; built on the out-of-bag
               test records only.
Metrics (D15): src/evaluation.candidate_metrics (PQ, PC, F1*, fraction =
candidates / all pairs of the evaluated records), plus msm_fraction =
eligible candidates / eligible pairs (eligible = different shop and not
diff_brand), the x-axis MSMP uses. MSMP+ Sect. 4.3 divides by "the total
number of possible comparisons", i.e. `fraction`.

Gold labels enter only the candidate_metrics call.

Run:  python -m src.msmpp.lsh_stage [--n-bootstraps 20]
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
from src.evaluation import candidate_metrics
from src.experiments import bootstrap_split
from src.lsh import candidate_pair_array
from src.minhash import signatures
from src.msmpp.brands import brand, eligible
from src.msmpp.representation import msmpp_feature_sets

T_GRID: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(21))
PROTOCOLS: tuple[str, ...] = ("paper", "harmonized")
OUT_CSV = config.RESULTS_DIR / "msmpp_lsh.csv"


def band_for_t(n: int, t: float) -> tuple[int, int, float]:
    """(b, r, realised threshold) for signature length n and target threshold t (D7)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    best = None
    for r in range(1, n + 1):
        b = n // r
        thr = (1.0 / b) ** (1.0 / r)
        key = (abs(thr - t), -b * r, r)
        if best is None or key < best[0]:
            best = (key, b, r, thr)
    return best[1], best[2], best[3]


def lsh_candidates(sig: np.ndarray, b: int, r: int, record_ids: Sequence[int]) -> np.ndarray:
    """Candidate pairs (k x 2 record ids, i < j) from the first b*r signature rows."""
    if b * r > sig.shape[0]:
        raise ValueError(f"b*r = {b * r} exceeds the signature length {sig.shape[0]}")
    return candidate_pair_array(sig[: b * r], b, r, record_ids)[0]


def n_eligible_pairs(ids: Sequence[int], shops: Sequence[str], brands: Sequence[str | None]) -> int:
    """Number of eligible pairs among ids (different shop and not diff_brand)."""
    ids = np.asarray(ids, dtype=np.int64)
    iu, ju = np.triu_indices(len(ids), k=1)
    return int(eligible(np.stack([ids[iu], ids[ju]], axis=1), shops, brands).sum())


def evaluate_sample(records, ids: Sequence[int], G: set, mh_seed: int,
                    shops: Sequence[str], brands: Sequence[str | None]) -> list[dict]:
    """All t of the grid on one sample of records. G (gold pairs) is used only for metrics."""
    ids = list(ids)
    feats = msmpp_feature_sets([records[i] for i in ids])
    t0 = time.perf_counter()
    sig = signatures(feats.feature_sets, feats.n_sig, mh_seed)
    t_minhash = time.perf_counter() - t0
    n_elig = n_eligible_pairs(ids, shops, brands)

    rows, seen = [], {}
    for t in T_GRID:
        b, r, thr = band_for_t(feats.n_sig, t)
        dup = (b, r) in seen
        if not dup:
            t0 = time.perf_counter()
            C = lsh_candidates(sig, b, r, ids)
            t_lsh = time.perf_counter() - t0
            cm = candidate_metrics(C, G, ids)
            n_cand_elig = int(eligible(C, shops, brands).sum())
            seen[(b, r)] = (cm, n_cand_elig, t_lsh)
        cm, n_cand_elig, t_lsh = seen[(b, r)]
        rows.append({
            "t": t, "b": b, "r": r, "threshold": thr, "dup": dup,
            "n_records": len(ids), "n_mw": feats.n_mw, "n_sig": feats.n_sig,
            "n_gold": cm.n_gold, "n_candidates": cm.n_candidates, "n_found": cm.n_found,
            "fraction": cm.fraction, "pq": cm.pq, "pc": cm.pc, "f1_star": cm.f1_star,
            "n_eligible": n_elig, "n_candidates_eligible": n_cand_elig,
            "msm_fraction": n_cand_elig / n_elig if n_elig else np.nan,
            "t_minhash": t_minhash, "t_lsh": t_lsh,
        })
    return rows


def run(seeds: Sequence[int] = config.BOOTSTRAP_SEEDS, write: bool = True,
        verbose: bool = True) -> pd.DataFrame:
    # Giant buckets are expected for r <= 2 (as in src.experiments); not an error.
    logging.getLogger("src.lsh").setLevel(logging.ERROR)
    records, gold = load_dataset()
    shops = [r.shop for r in records]
    brands = [brand(r) for r in records]  # label-free
    rows = []
    for seed in seeds:
        train, test = bootstrap_split(seed, len(records))
        for protocol, ids in (("paper", train), ("harmonized", test)):
            G = true_pairs(ids, gold, config.LABEL_POLICY)  # metrics only
            for row in evaluate_sample(records, ids, G, config.minhash_seed(seed), shops, brands):
                rows.append({"protocol": protocol, "seed": seed, "representation": "msmp+"} | row)
        if verbose:
            print(f"seed {seed:2d} done")
    df = pd.DataFrame(rows)
    if write:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        df.drop(columns=["t_minhash", "t_lsh"]).to_csv(OUT_CSV, index=False)
    if verbose:
        print(summarize(df))
    return df


def pc_at(df: pd.DataFrame, target: float, x: str = "fraction") -> tuple[float, float, int]:
    """Mean, SD and number of bootstraps of PC interpolated at x = target (linear in log x)."""
    from src.plots import interpolate_at  # the main pipeline's interpolation

    d = df[~df["dup"]].assign(fraction=df[x])
    vals = interpolate_at(d, target, "pc")["pc"].dropna()
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, len(vals)


def summarize(df: pd.DataFrame) -> str:
    out = []
    for protocol in PROTOCOLS:
        d = df[df["protocol"] == protocol]
        out.append(f"\n{protocol} protocol, mean over {d['seed'].nunique()} bootstrap(s); "
                   f"records {d['n_records'].mean():.0f}, |MW| {d['n_mw'].mean():.0f}, n {d['n_sig'].mean():.0f}")
        out.append(f"{'t':>5} {'b x r (most common)':>20} {'thr':>6} {'fraction':>9} {'msm_frac':>9}"
                   f" {'PC':>6} {'PQ':>8} {'F1*':>7}")
        for t, g in d.groupby("t"):
            br = g.groupby(["b", "r"]).size().idxmax()
            out.append(f"{t:5.2f} {f'{br[0]} x {br[1]}':>20} {g['threshold'].mean():6.3f}"
                       f" {g['fraction'].mean():9.4f} {g['msm_fraction'].mean():9.4f}"
                       f" {g['pc'].mean():6.3f} {g['pq'].mean():8.5f} {g['f1_star'].mean():7.4f}")
        for x in ("fraction", "msm_fraction"):
            m, s, k = pc_at(d, 0.10, x)
            out.append(f"PC at {x} = 0.10: {m:.3f} (SD {s:.3f}, {k} bootstraps)"
                       + ("   published MSMP+: ~0.80" if protocol == "paper" else ""))
    if "t_lsh" in df:
        per_seed = df["seed"].nunique()
        mh = df[df["t"] == 0].groupby("protocol")["t_minhash"].sum() / per_seed
        lsh = df[~df["dup"]].groupby("protocol")["t_lsh"].sum() / per_seed
        out.append("\nseconds per bootstrap and sample: " + ", ".join(
            f"{p}: minhash {mh[p]:.1f}, lsh (all t) {lsh[p]:.1f}" for p in mh.index))
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--n-bootstraps", type=int, default=config.N_BOOTSTRAPS)
    args = p.parse_args(argv)
    run(seeds=tuple(range(args.n_bootstraps)))


if __name__ == "__main__":
    main()
