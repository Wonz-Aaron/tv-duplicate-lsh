"""Replication of MSMP+ (Hartveld et al., CAiSE 2018).

Pipeline: cleaning -> model words (title + key-value values) -> binary vectors
-> MinHash -> LSH -> MSM (similarity + adapted single-linkage clustering).

Decisions where the papers are not specific (D1-D15 of the replication spec,
with the changes agreed in step M0):
  D1  Data via src/data_loader (no modelID/url; TheNerds model-number keys
      dropped). No title normalization from the main pipeline.
  D2  Follow cleaning step 3 ("23 Inch" -> "23inch"), not the paper's example.
      Besides '"', the inch quote is also written as '”', '″' and "''" in the data.
  D3  Value regex applied to each whitespace token of a cleaned value.
  D4  "Title model word in p's values" = equal to a whitespace token of a
      cleaned value of p.
  D5  MW = union over the records passed in; n = ceil(|MW| / 2).
  D6  MinHash from src/minhash.py (same linear-mod-prime family, fixed prime).
  D7  (b, r) per t: r >= 1, b = floor(n / r), nearest (1/b)^(1/r) to t;
      ties -> larger b*r, then smaller r. t-grid 0, 0.05, ..., 1 (MSMP+ 4.3).
  D8  Hand-written brand list; brand from title, else Brand / Brand Name field.
  D9  KVP keys and values: clean(), then drop commas, slashes and whitespace.
  D10 mw(C, D) = |C & D| / |C | D|; exMW = title-regex model words plus
      value-regex numbers of the unmatched values (MSMP+ Sect. 2).
  D11 TMWM weights 0.5; "approximately equal" = Levenshtein similarity > 0.5.
  D12 m / minFeatures clamped to 1 (logged), so theta1 <= 1 - mu.
  D13 beta = 0; alpha {0.5, 0.6, 0.7}; gamma {0.6, ..., 0.9};
      mu {0.3, ..., 0.9}; eps {0.1, ..., 0.9}. Ties: closest to MSM's
      published means, then lexicographic.
  D14 Harmonized: the main pipeline's 20 bootstrap splits. Paper protocol:
      LSH only, on in-bag samples.
  D15 Main-pipeline metrics; msm_fraction (eligible pairs) logged as well.
"""
