# Linux Reproduction Check

Independent rerun on 2026-12-29 from a fresh clone of commit `8c3ff38`, compared row by row with the committed
results. Runtime and version columns are ignored. "Same" means equal text and a relative numeric difference
below 1e-9 (below 1e-12 absolute for values near zero).

**Environment:** Ubuntu 26.04 (Debian family) in WSL2, Intel Core i7-8650U, Python 3.14.4, library versions as pinned
in `requirements.txt`. All three test suites pass.

**Second environment:** Debian 12 (bookworm), Python 3.14.5, the Docker image of this repository built from the same
commit, containers without network access, same PC. All three test suites pass. GitHub Actions builds and tests the
same image for every push.

| Part | Published rows | Ubuntu 26.04: same / rerun | Debian 12: same / rerun |
|---|---:|---:|---:|
| Main experiment TF1 | 1,680 | 1,680 of 1,680 | 1,680 of 1,680 |
| Ablation TF2 | 1,200 | 1,200 of 1,200 | not repeated |
| First version V1 (made on Windows) | 240 | 240 of 240 | not repeated |
| Sensor project, grouping, without neural network | 270 | 126 of 126 | not repeated |
| Sensor project, anomalies, without neural network | 360 | 12 of 12 | not repeated |

The largest relative difference in the squared distances and error rates of TF1 is 5.6e-14 on Ubuntu and
5.6e-14 on Debian; in TF2 they are exactly equal.

All nine analysis tables were regenerated from the committed results: eight are identical byte for byte (apart from
line endings) and one differs by at most 1.6e-15. The TF1 analysis was also run on the 1,680 new Ubuntu rows: all 96
paired comparisons give the same conclusion (79 significant before and 70 after the Holm correction, in the same
rows). Beyond the last digits, only the runtime statistics differ.

## Neural network rows are not bit-identical

The autoencoder rows (AE16 and the AE detector) differ between platforms, although seed, thread count and
library versions are the same. This confirms the caution in `PROJECT_B_RUN_RECORD.md`.

| | Published | This rerun |
|---|---:|---:|
| Error rate with K-Means, average of 12 seeds | 48.2% | 48.7% |
| Error rate with BF, average of 12 seeds | 72.1% | 73.4% |
| Error rate with Cultural BF, average of 12 seeds | 64.2% | 68.0% |
| Biggest change of a single run (K-Means / BF / Cultural BF) |  | 6.2 / 12.5 / 17.8 points |
| Anomaly score (ROC-AUC), average of 6 activities, seed 3 | 0.670 | 0.669 |

- Two trainings on the same Linux system give identical weights.
- Restricting the processor instruction set also changes the trained weights: after two epochs on random test data
  the training loss differs in the eighth digit. Longer training can amplify such differences.
- Published seeds 0-2 were produced on this same PC under Windows (its checkpoint equals the published rows exactly)
  and also differ from the Linux rerun, so the processor alone does not explain the differences.
- Single AE16 runs can change by many percentage points, so compare averages over seeds, not single runs.

All 12 published error-rate comparisons that use AE16 keep their direction on the repeated seeds, but in 3 of them
the p-value on these 12 seeds moves across 0.05 (mean difference in percentage points, unadjusted Wilcoxon p,
exploratory; pairs with a failed HAND run are left out):

| Comparison | Published, same seeds | This rerun |
|---|---:|---:|
| AE16 - PCA16, K-Means | -0.7 (p = 0.531) | -0.2 (p = 1.000) |
| AE16 - RAW, K-Means | -3.7 (p = 0.077) | -3.1 (p = 0.176) |
| AE16 - HAND, K-Means | +5.9 (p < 0.001) | +6.5 (p < 0.001) |
| CBF - BF on AE16 | -7.8 (p = 0.027) | -5.4 (p = 0.052) |
| CBF - K-Means on AE16 | +16.0 (p < 0.001) | +19.3 (p < 0.001) |
| BF - K-Means on AE16 | +23.9 (p < 0.001) | +24.7 (p < 0.001) |
| AE16 - PCA16, BF | +7.1 (p = 0.016) | +8.4 (p = 0.012) |
| AE16 - RAW, BF | -4.0 (p = 0.129) | -2.6 (p = 0.380) |
| AE16 - HAND, BF | -8.7 (p = 0.016) | -7.3 (p = 0.156) |
| AE16 - PCA16, CBF | +0.5 (p = 0.850) | +4.2 (p = 0.151) |
| AE16 - RAW, CBF | -8.2 (p = 0.016) | -4.4 (p = 0.110) |
| AE16 - HAND, CBF | -12.0 (p = 0.031) | -8.4 (p = 0.031) |

With only 12 seeds these tests have little power; they do not replace the published 30-seed tests. A full 30-seed
repetition of the AE16 and AE rows was not done.

## Not rerun

Of the 360 clustering runs 162 were repeated (only 2 of the 60 BF and CBF runs on RAW), and 18 of the 540
anomaly runs (seed 3). The edge latency measurement was not repeated, because it describes one specific machine.
