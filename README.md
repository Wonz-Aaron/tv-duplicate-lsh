# Scalable product duplicate detection: character n-grams vs words in MinHash LSH

Code for the assignment *Scalable Product Duplicate Detection*: finding which of
1,624 TV listings from four web shops (Amazon, Newegg, Best Buy, TheNerds)
describe the same product, **without comparing every pair**.

Each product title is normalized and turned into a set of features. Hand-written
**MinHash** and **LSH banding** then select a small set of candidate pairs, and
only those are checked by a logistic-regression verifier. The research question
is how the **feature representation** used for LSH affects the
effectiveness/efficiency tradeoff:

* **character n-grams** of the whole normalized title, n = 3, 4, 5 (the studied representation), versus
* **word unigrams** (a simple baseline).

Earlier work (MSMP, MSMP+) used *model words* as the LSH representation; this
project deliberately uses a different one, as the assignment requires.

**Answer, in short:** LSH cuts the comparisons by ≈ 96.4% at the training-selected
setting. Word unigrams have the highest mean F1 (0.53), against 0.67 when every
pair is verified. Character n-grams do **not** outperform word
unigrams, and they get worse as n grows (n = 3 is close to words; n = 4 and 5
are clearly worse).

---

## Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [Method](#2-method)
3. [Repository structure](#3-repository-structure)
4. [Setup](#4-setup)
5. [Reproducing the results](#5-reproducing-the-results)
6. [Checking that you reproduced them](#6-checking-that-you-reproduced-them)
7. [Running the tests](#7-running-the-tests)
8. [Outputs explained](#8-outputs-explained)
9. [Evaluation protocol and design decisions](#9-evaluation-protocol-and-design-decisions)
10. [Configuration and options](#10-configuration-and-options)
11. [Implementation notes](#11-implementation-notes)
12. [Limitations](#12-limitations)
13. [MSMP+ replication](#13-msmp-replication)
14. [References](#14-references)

---

## 1. Results at a glance

Out-of-bag test sets, mean (SD) over 20 bootstraps. Each representation is
evaluated at the LSH setting chosen **on training data only** (highest training
F1 with a training fraction of comparisons ≤ 5%).

| representation | fraction of comparisons | PC | precision | recall | **F1** |
|---|---:|---:|---:|---:|---:|
| word unigrams | 0.036 | 0.655 | 0.706 | 0.429 | **0.529** (0.056) |
| char 3-grams | 0.033 | 0.558 | 0.656 | 0.410 | **0.499** (0.088) |
| char 4-grams | 0.035 | 0.495 | 0.628 | 0.355 | **0.448** (0.086) |
| char 5-grams | 0.032 | 0.413 | 0.613 | 0.301 | **0.395** (0.093) |
| all pairs (no LSH) | 1.000 | 1.000 | 0.678 | 0.671 | **0.671** (0.055) |

At fixed budgets (interpolated per bootstrap; descriptive):

| representation | PC @ 5% | F1 @ 5% | PC @ 10% | F1 @ 10% |
|---|---:|---:|---:|---:|
| word unigrams | 0.713 | 0.552 | 0.821 | 0.596 |
| char 3-grams | 0.627 | 0.532 | 0.751 | 0.587 |
| char 4-grams | 0.579 | 0.496 | 0.716 | 0.562 |
| char 5-grams | 0.516 | 0.457 | 0.668 | 0.542 |

Paired over the same 20 splits, word unigrams have a higher PC at 5% than char
3/4/5-grams in 17/20, 19/20 and 19/20 bootstraps. The F1 differences are less
consistent: word unigrams have a higher headline F1 than char 3/4/5-grams in
12/20, 15/20 and 19/20 bootstraps, and a higher F1 at 5% than char 3-grams in
only 13/20 (`results/tables/paired.csv`).

![PC, PQ, F1* and F1 against the fraction of comparisons](results/figures/tradeoff_2x2.png)

---

## 2. Method

```text
title ──► normalize ──► feature set ──► MinHash signature ──► LSH banding ──► candidate pairs ──► verifier ──► duplicates
          (rules)      (char n-grams    (n = 120 hash         (b bands x r      (only these are     (logistic
                        or words)        functions)            rows, b*r = 120)  compared)           regression)
```

1. **Normalization** (`src/normalize.py`): Unicode repair, lowercase, removal of
   shop boilerplate ("Newegg.com -", "- Best Buy", ...), condition and model-year
   tags, and diagonal-size fragments; unit unification (46" / 46-Inch -> `46inch`,
   120 Hz -> `120hz`); hyphens inside model numbers removed (`LC-80LE650U` ->
   `lc80le650u`). Uses only the title text.
2. **Representation** (`src/representations.py`): the set of character n-grams
   of the whole normalized title, spaces included (n = 3, 4, 5), or the set of words.
3. **MinHash** (`src/minhash.py`): `h_j(x) = (a_j x + b_j) mod (2^61 - 1)` on
   stable 64-bit feature ids; the signature entry is the minimum over the
   product's features. 120 hash functions.
4. **LSH** (`src/lsh.py`): the signature is cut into b bands of r rows; two
   products become a candidate pair if all r values of at least one band are
   equal. All 16 settings with b × r = 120 are evaluated (from 120×1, loosest,
   to 1×120, strictest).
5. **Verifier** (`src/verify_pairs.py`): a logistic regression on pair features
   (Jaccard similarity in all four representations; model-number match or
   conflict; brand and screen-size conflict; same shop). It is fitted once per
   bootstrap on training pairs, and the **same** fitted verifier scores the
   candidates of every representation, so differences between representations
   come from LSH alone. Only the decision threshold τ is tuned per LSH setting,
   on training data.
6. **Evaluation** (`src/experiments.py`, `src/evaluation.py`): bootstrap with
   out-of-bag test sets; pair quality (PQ), pair completeness (PC), F1*, and
   final precision, recall and F1, all against the fraction of comparisons.

---

## 3. Repository structure

```text
tv-duplicate-lsh/
├── README.md
├── requirements.txt          pinned dependencies (Python 3.14)
├── pyproject.toml            pytest configuration
├── data/                     put TVs-all-merged.zip here (not committed)
├── src/
│   ├── config.py             every tunable constant and design decision, in one place
│   ├── data_loader.py        leak-safe loading: predictor-visible records vs gold labels
│   ├── normalize.py          title normalization
│   ├── representations.py    char n-grams, word unigrams, exact Jaccard
│   ├── minhash.py            MinHash from scratch (overflow-safe arithmetic mod 2^61 - 1)
│   ├── lsh.py                LSH banding and candidate pairs from scratch
│   ├── verify_pairs.py       pair features, logistic-regression verifier, threshold tuning
│   ├── evaluation.py         PQ, PC, F1*, fraction of comparisons, precision, recall, F1
│   ├── experiments.py        bootstrap evaluation harness  -> results/metrics.csv
│   ├── plots.py              figures and tables            -> results/figures, results/tables
│   └── msmpp/                MSMP+ replication (section 13)
├── scripts/                  exploratory diagnostics (full data; see section 12)
│   ├── diag_jaccard.py       Jaccard distributions of duplicates vs non-duplicates
│   └── diag_lsh.py           measured LSH candidate rates vs the theoretical S-curve
├── tests/                    pytest suite (one file per module)
├── results/                  metrics.csv, timings.csv, verifier.csv, msmpp_*.csv (generated, not committed)
│   ├── figures/              PDF/PNG figures
│   └── tables/               CSV and LaTeX tables
└── paper/                    empty placeholder (the paper is not included)
```

---

## 4. Setup

**Requirements:** Python **3.14** (tested with 3.14.6 on Linux and Windows) and
about 1 GB of free memory. The pinned packages are numpy, pandas, matplotlib,
scikit-learn (logistic regression only) and pytest.

**1. Get the code and create a virtual environment** (run all commands from the
repository root, the folder containing `README.md`):

macOS / Linux:
```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
py -3.14 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # allows the activate script in this window
.venv\Scripts\activate
pip install -r requirements.txt
```

**2. Get the data.** Download
<https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip> and save it,
**still zipped and under exactly this name**, as:

```text
data/TVs-all-merged.zip
```

An extracted `data/TVs-all-merged.json` also works. To make sure you have the
same file as used for the reported results, compare its SHA-256 checksum with
`e9be21edd86647c01d9ee77c574f6203fbf0f74482642f164e8a785814fdb835`:

```bash
sha256sum data/TVs-all-merged.zip                                # macOS: shasum -a 256 data/TVs-all-merged.zip
```
```powershell
Get-FileHash data\TVs-all-merged.zip -Algorithm SHA256         # Windows PowerShell
```

---

## 5. Reproducing the results

Two commands, run from the repository root with the virtual environment active:

```bash
python -m src.experiments     # bootstrap evaluation -> results/metrics.csv, timings.csv, verifier.csv
python -m src.plots           # figures and tables   -> results/figures/, results/tables/
```

| command | what | time* |
|---|---|---|
| `python -m src.experiments` | 20 bootstraps × 4 representations × 16 LSH settings + no-LSH reference | ~11–13 min |
| `python -m src.plots` | all figures and tables from `results/metrics.csv` | ~5 s |

\* Measured: 667 s on a Windows laptop, 763 s on a Linux server.

`src.plots` only reads the CSV files, so figures and tables can be redrawn
without rerunning the experiment. For a quick smoke test (~1.5 min):

```bash
python -m src.experiments --n-bootstraps 2 --tag smoke
```

The tag writes the output to `results/metrics_smoke.csv` (and
`timings_smoke.csv`, `verifier_smoke.csv`); without it, the smoke test would
overwrite `results/metrics.csv`.

The exploratory diagnostic figures (full data; exploratory only, see the
disclosure in section 12) are produced by two separate scripts (~1.5 min together):

```bash
python -m scripts.diag_jaccard    # -> results/figures/diag_jaccard.pdf/.png
python -m scripts.diag_lsh        # -> results/figures/diag_lsh_scurve.pdf/.png
```

---

## 6. Checking that you reproduced them

All randomness is seeded and no result depends on Python's per-process salted
`hash()` (feature ids come from `blake2b`; all orderings are sorted), so the
experiment is **deterministic**. Rerunning on the same machine gives a
byte-identical `results/metrics.csv`, and runs on Linux and Windows agreed in
every reported digit.

To check your run, compare the summary printed at the end of
`python -m src.experiments` with section 1. It must read:

```text
representation          fraction               pq               pc          f1_star        precision           recall               f1   chosen (b,r)
words             0.0364 (0.0077)   0.0055 (0.0014)   0.6553 (0.0911)   0.0109 (0.0027)   0.7062 (0.0872)   0.4292 (0.0671)   0.5291 (0.0555)   24x5:20
char3             0.0332 (0.0112)   0.0055 (0.0020)   0.5578 (0.1234)   0.0109 (0.0039)   0.6563 (0.1124)   0.4097 (0.0888)   0.4992 (0.0884)   15x8:1, 20x6:7, 24x5:12
char4             0.0347 (0.0112)   0.0045 (0.0012)   0.4950 (0.1082)   0.0089 (0.0023)   0.6278 (0.1192)   0.3555 (0.0832)   0.4484 (0.0857)   24x5:13, 30x4:7
char5             0.0322 (0.0122)   0.0041 (0.0010)   0.4131 (0.1186)   0.0080 (0.0020)   0.6127 (0.1493)   0.3014 (0.0861)   0.3948 (0.0933)   24x5:5, 30x4:15
all_pairs         1.0000 (0.0000)   0.0003 (0.0000)   1.0000 (0.0000)   0.0006 (0.0001)   0.6778 (0.0800)   0.6713 (0.0649)   0.6715 (0.0545)
```

The 2-bootstrap smoke test must print F1 0.4745 (0.0361) for word unigrams.
The per-bootstrap lines must start with
`seed  0: train 1003 records / 150 duplicates, test 621 records / 58 duplicates`.

What differs between runs and machines:
* `results/timings.csv`, the `t_fit` column of `results/verifier.csv` and the
  `t_test_mean`/`t_test_sd` columns of `results/tables/headline.csv`, because they
  contain wall-clock times;
* the creation dates embedded in the figure PDFs, and tiny rendering
  differences in the PNGs.

---

## 7. Running the tests

```bash
pytest
```

Expected: `284 passed` in about a minute (283 passed, 1 skipped if you use
the extracted JSON instead of the zip); 117 of them belong to the MSMP+
replication (`tests/test_msmpp_*.py`). Without the dataset, the tests
that need real data are **skipped** (they report how to get the data); all
others still run.

The suite covers, among other things:
* dataset counts (1,624 listings, 1,262 products, 399 duplicate pairs, ...);
* hand-checkable examples for n-grams, MinHash (a worked mod-5 example), LSH
  banding (the A/B/C example), metrics and threshold tuning;
* MinHash arithmetic checked against exact Python integers, because NumPy
  wraps uint64 overflow silently;
* **leakage guards** that fail if gold labels (modelID) are used anywhere except
  fitting the verifier, tuning τ on training data, and the final metric calls.

---

## 8. Outputs explained

**`results/metrics.csv`**: one row per bootstrap × representation × (b, r),
plus one `all_pairs` reference row per bootstrap. Main columns:

| column | meaning |
|---|---|
| `seed`, `representation`, `b`, `r` | bootstrap and LSH setting (`all_pairs` = no LSH) |
| `n_train`, `n_test`, `n_train_gold`, `n_test_gold` | split sizes and duplicate pairs in each |
| `train_fraction`, `train_f1`, `tau` | training side: used for choosing the setting and τ |
| `n_candidates`, `fraction` | test candidate pairs and fraction of all test pairs |
| `pq`, `pc`, `f1_star` | candidate-stage metrics on the test set |
| `precision`, `recall`, `f1`, `tp`, `fp`, `fn` | final-stage metrics on the test set |
| `headline` | `True` for the training-selected setting of that bootstrap and representation |

**`results/tables/`**:
* `headline.csv/.tex`: training-selected setting, mean (SD) over bootstraps (section 1, first table);
* `fixed_fraction.csv/.tex`: metrics interpolated at 5% and 10% of comparisons (second table);
* `paired.csv`: paired differences between word unigrams and each n-gram length, with win counts.

**`results/figures/`**:
* `tradeoff_2x2.pdf/.png`: PC, PQ, F1* and F1 against the fraction of comparisons (one figure);
* `pc_/pq_/f1star_/f1_vs_fraction.pdf`: the same panels as separate figures;
* `diag_jaccard`, `diag_lsh_scurve`: exploratory diagnostics (scripts in `scripts/`).

Lines are means over the 20 bootstraps for each (b, r); shaded bands are ±1 SD
across bootstraps.

**`results/timings.csv`**: test-side wall-clock times per stage (shingling,
MinHash, LSH, verification). **`results/verifier.csv`**: verifier coefficients
and fit time per bootstrap.

---

## 9. Evaluation protocol and design decisions

All decisions below were fixed **before** any test-set result was seen; they
are recorded in `src/config.py`. The normalization rules and verifier
tolerances were designed by inspecting the full dataset, however (see
section 12).

* **Bootstrap.** For each of 20 seeds, 1,624 listings are drawn with
  replacement. The distinct drawn listings (≈ 63%) form the training set; the
  never-drawn listings (≈ 37%, about 600 listings and 53 duplicate pairs) form
  the test set. Reported numbers are averages over the 20 test sets.
* **Gold labels.** Two listings are duplicates if and only if they have the
  same `modelID`, compared **exactly** as given. The data contain 59 more pairs
  whose modelIDs differ only in case or punctuation (e.g. `LC70LE550U` /
  `LC-70LE550U`); they count as non-duplicates, which slightly penalizes the method.
* **No leakage.** `modelID`, the JSON group keys and the `url` field (which
  often contains the modelID, e.g. for Amazon and TheNerds listings) never
  reach normalization, features, MinHash, LSH or the verifier. TheNerds' `Product Model:` and `Manufacturer Part Number:`
  fields are dropped when loading. Record ids are assigned through a seeded
  shuffle, because the file is ordered by modelID.
* **Pair universe.** All unordered pairs, same-shop pairs included (the data
  contain 12 same-shop duplicate pairs). The fraction of comparisons is
  `candidate pairs / all pairs of the test set`.
* **Unknown group size.** The method does not know that a product has at most
  4 listings: pairs are decided independently, with no cluster-size or
  one-per-shop limit.
* **Training vs test.** The verifier is fitted, and τ and the headline setting
  are chosen, on training data only. Test labels are used only to compute the
  final metrics. The curves over the full (b, r) grid are **descriptive** (the
  grid is fixed in advance and nothing is selected on the test set); the
  headline table is the **training-selected** estimate.
* **Headline rule.** Per bootstrap and representation: the (b, r) with the
  highest training F1 among settings with training fraction ≤ 5% (ties: lower
  fraction, then larger r).
* **Seeds.** Bootstrap seeds 0–19; MinHash seed = 1,000,000 + bootstrap seed,
  shared by all representations within a bootstrap (paired comparisons).

---

## 10. Configuration and options

Every constant (signature length, LSH grid, number of bootstraps, seeds,
verifier features, parsing tolerances, figure size) is in **`src/config.py`**,
and a test locks the main design decisions.

`src.experiments` has options for additional analyses that are **not** part
of the reported results:

```bash
python -m src.experiments --n-bootstraps 5                          # fewer bootstraps
python -m src.experiments --representations words char3             # subset of representations
python -m src.experiments --label-policy alnum --tag alnum          # case/punctuation-insensitive labels
python -m src.experiments --no-conflict-features --tag noconflict   # verifier without conflict features
python -m src.plots --tag alnum                                     # figures/tables for a tagged run
```

---

## 11. Implementation notes

* **No LSH or MinHash library is used**; both are implemented in `src/minhash.py`
  and `src/lsh.py`. scikit-learn is used only for the logistic regression.
* MinHash arithmetic modulo 2^61 − 1 is done in uint64 by splitting operands
  into 32-bit halves, so no intermediate result overflows; it is tested against
  exact Python integers.
* Feature ids come from `blake2b`, not from a vocabulary, so a product's
  signature depends only on its own features and the seed. Train and test
  subsets therefore get exactly the signatures they would get on the full data.
* LSH buckets compare whole band vectors exactly, band by band (equal vectors
  in different bands never match), so there are no accidental bucket collisions.
* `scripts/diag_lsh.py` confirms the implementation: averaged over 20 seeds,
  measured candidate probabilities lie on the theoretical curve 1 − (1 − s^r)^b.

---

## 12. Limitations

* **Label noise:** 59 duplicate pairs differ only in modelID spelling and count
  as non-duplicates under the exact labels used.
* **Identical template titles:** some Best Buy titles (e.g.
  `Samsung - 59" Class / Plasma / 1080p / 600Hz / 3D / HDTV`) are shared by
  several different models; no title-based method can separate them.
* **Small test sets:** ≈ 53 duplicate pairs per test set, so a single
  bootstrap is noisy. Use the averages, and the paired comparisons for
  differences between representations.
* **High LSH variance:** common shingles (`inch`, `hdtv`) sometimes put
  hundreds of listings in one bucket, so with the data held fixed the number of
  candidates for a given (b, r) varies by up to about 4.5 between hash seeds
  (e.g. char 3-grams at 20×6).
* **Training cost:** the verifier is fitted on all ≈ 500k training pairs. This is
  a quadratic step at training time only; at test time only LSH candidates are scored.
* **Rules designed on the full data:** the normalization rules and verifier
  tolerances (for example the 0.6-inch size tolerance, the minimum length of 6
  for a model-number prefix match, and joining model numbers across a slash)
  were designed by inspecting titles and known duplicate pairs from the full
  dataset, which overlaps every test set. This may inflate absolute F1, mainly
  for the verifier. It affects all representations equally, since they share
  normalization and verifier.
* **Exploratory diagnostics** (`scripts/`) use the full dataset; no LSH setting
  or threshold was chosen from them.
* **Comparison with earlier papers:** MSMP reports fractions relative to the
  comparisons MSM performs (cross-shop, same-brand pairs, ≈ 7.7% of all pairs on
  this dataset), whereas fractions here are relative to all pairs, as defined in
  the assignment. Their protocols also differ, so absolute numbers are not
  directly comparable; section 13 re-runs MSMP+ under this repository's protocol.
* Results are for TVs from four shops; other product types or shops may behave differently.

---

## 13. MSMP+ replication

As a model-word baseline, `src/msmpp/` re-implements MSMP+ (Hartveld et al.
2018): data cleaning, model words from titles and key–value values, binary
vectors, MinHash with a signature of half the vector length, LSH for
t = 0, 0.05, …, 1, and MSM (similarity plus adapted single-linkage
clustering) with its parameters tuned on training F1 for every t. It reuses
this repository's data loader, MinHash, LSH, bootstrap splits, metrics and
headline rule, so its results are paired with the main ones. No existing
module changes behaviour: the main results still reproduce byte-identically.

```bash
python -m src.msmpp.lsh_stage    # LSH-only check, ~13 min   -> results/msmpp_lsh.csv
python -m src.msmpp.experiment   # full MSMP+, ~15 min       -> results/msmpp_metrics.csv
python -m src.plots              # also writes *_with_msmpp figures/tables and msmpp_replication.pdf
```

The first MSM run builds a label-free similarity cache in `results/cache/`
(≈ 15 s, not committed).

| 20 bootstraps, mean (SD) | Published | Here |
|---|---|---|
| PC at 10% of comparisons (LSH only, in-bag samples) | ≈ 0.80 | 0.749 (0.020); 0.789 relative to MSM's comparisons |
| F1 at 5% of MSM's comparisons | ≈ 0.49 | 0.331 (0.043) |
| Headline F1 (same selection rule as the main results) | – | 0.341 (0.057), vs 0.529 for words |

The LSH stage reproduces the published pair completeness; the final F1 does
not. Word unigrams keep more duplicates than MSMP+'s model words (PC at 5%:
0.713 vs 0.632, higher in 17/20 bootstraps) and have a higher headline F1 in
20/20. PC, PQ and F1\* compare the representations alone; the F1 of MSMP+
also reflects a different verifier (MSM instead of the logistic regression).

Two causes of the lower F1 are visible in the data. TMWM, MSM's title
similarity, rejects about a third of the true duplicate pairs, because Best
Buy's fractional diagonals are stored without separators (`54-5/8"` becomes
`5458"`). In addition, Best Buy titles without a model number cannot be told
apart from same-brand models with the same specifications.

Choices where the papers are not specific (the full list is in
`src/msmpp/__init__.py`):
* the fixed-prime MinHash of `src/minhash.py` instead of a random prime;
* for each t, the (b, r) whose threshold (1/b)^(1/r) is closest to t;
* a hand-written brand list (Wikipedia's list misses Insignia, Coby and Dynex);
* TMWM's internal weights set to 0.5;
* a reduced parameter grid: β = 0, α ∈ {0.5, 0.6, 0.7}, γ ∈ {0.6, …, 0.9},
  μ ∈ {0.3, …, 0.9}, ε ∈ {0.1, …, 0.9};
* 20 bootstraps (the papers use 100 for LSH and 10 for MSM).

---

## 14. References

* van Bezu, R., Borst, S., Rijkse, R., Verhagen, J., Vandic, D., Frasincar, F.:
  Multi-component similarity method for Web product duplicate detection. SAC 2015,
  pp. 761–768. ACM (2015). https://doi.org/10.1145/2695664.2695818
* van Dam, I., van Ginkel, G., Kuipers, W., Nijenhuis, N., Vandic, D., Frasincar, F.:
  Duplicate detection in web shops using LSH to reduce the number of computations.
  SAC 2016, pp. 772–779. ACM (2016). https://doi.org/10.1145/2851613.2851861
* Hartveld, A., van Keulen, M., Mathol, D., van Noort, T., Plaatsman, T., Frasincar, F.,
  Schouten, K.: An LSH-based model-words-driven product duplicate detection method.
  CAiSE 2018, LNCS vol. 10816, pp. 409–423. Springer (2018).
  https://doi.org/10.1007/978-3-319-91563-0_25
* Dataset: https://personal.eur.nl/frasincar/datasets/TVs-all-merged.zip
