# Ablation TF2: Results

Analysis fixed in `THESIS_FAITHFUL_ABLATION_PROTOCOL.md`. 1,200 runs, all successful; the BF and CBF rows
(480 runs) are identical to TF1. Raw data: `results/thesis_faithful/tf2_results.csv`. Lower is better.

## Does the cultural knowledge itself help?

Yes, in most cases. CULTURE and BLIND mutate equally often and keep a mutation under the same rule; BLIND uses
random values instead of the belief space. Paired over 30 seeds, intra-cluster distance:

| Dataset | Features | Median CULTURE - BLIND | CULTURE lower | Holm p |
|---|---|---:|---:|---:|
| Iris | raw | -4.60 | 30/30 | < 0.0001 |
| Iris | z-score | -3.45 | 24/30 | 0.33 |
| Wine | raw | +37.03 | 13/30 | 0.70 |
| Wine | z-score | -97.08 | 29/30 | < 0.0001 |
| Glass | raw | -25.18 | 27/30 | < 0.0001 |
| Glass | z-score | -52.17 | 28/30 | < 0.0001 |
| Cancer | raw | -191.28 | 30/30 | < 0.0001 |
| Cancer | z-score | -66.63 | 30/30 | < 0.0001 |

The knowledge brings a significant gain in 6 of 8 cases and no detectable gain in 2.

## Where does the gain over plain BF come from?

Mean intra-cluster distance:

| Dataset | Features | BF | BLIND | CULTURE | RESTRUCTURE | CBF |
|---|---|---:|---:|---:|---:|---:|
| Iris | raw | 109.66 | 102.51 | 97.52 | 106.69 | 97.42 |
| Iris | z-score | 140.45 | 133.35 | 133.09 | 138.34 | 129.24 |
| Wine | raw | 17,281.7 | 16,848.8 | 16,860.0 | 16,766.8 | 16,679.8 |
| Wine | z-score | 663.62 | 582.37 | 490.98 | 627.18 | 470.08 |
| Glass | raw | 380.12 | 293.08 | 262.23 | 352.98 | 249.45 |
| Glass | z-score | 562.72 | 474.06 | 422.45 | 543.87 | 405.71 |
| Cancer | raw | 3,897.7 | 3,222.7 | 2,992.5 | 3,738.2 | 2,994.5 |
| Cancer | z-score | 1,436.2 | 1,180.0 | 1,104.2 | 1,389.4 | 1,103.9 |

- BLIND alone beats plain BF in every case. In 7 of 8 cases it already gives more than half of the gain that
  CULTURE gives; on z-scored Wine it gives 47%.
- Split-and-merge alone beats BF in 3 of 8 cases (raw Wine, z-scored Wine, raw Glass). Added to CULTURE it gives
  a further significant gain in 4 of 8 (both Wine and both Glass cases) and none on Iris or Cancer.
- BLIND used about 11% to 31% more evaluations than CULTURE, so the comparison does not favor CULTURE.

## What this means for the thesis claim

TF1 concluded that the cultural component improves bacterial foraging. That stands, with a limit: much of the
improvement comes from adding a mutation that is kept only when it helps, and the knowledge adds to that.
None of this changes the comparison with K-Means.
