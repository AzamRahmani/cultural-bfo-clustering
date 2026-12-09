# Project B Results

This report summarizes the predeclared analysis (`PROJECT_B_ANALYSIS_PLAN.md`)
of the full Project B experiment (`PROJECT_B_RUN_RECORD.md`). All numbers
come from `results/project_b/analysis/` and `results/project_b/edge_results.csv`;
values here are rounded.

**Scope.** These results hold for UCI HAR, the fixed autoencoder of
`PROJECT_B_PROTOCOL.md`, and its settings only (protocol Section 14). The BF
and CBF prototypes are those of Project A with their temporary settings.

## 1. Run Outcome

| Part | Runs | Failed |
|---|---:|---:|
| Clustering (4 representations × 3 algorithms × 30 seeds) | 360 | 26 |
| Anomaly (6 withheld activities × 3 detectors × 30 seeds) | 540 | 0 |
| Edge (2 models) | 2 | 0 |

All 26 failures are BF (13) and CBF (13) on HAND: no member of the initial
population produced every requested cluster. Paired tests that involve HAND
with BF or CBF use the 17 complete pairs.

## 2. RQ1: Representation for Clustering (K-Means)

Primary metric: clustering error rate, % (lower is better).

| Representation | Mean error rate (95% CI) | ARI | NMI |
|---|---|---:|---:|
| HAND (561 features) | 42.05 (41.80, 42.30) | 0.422 | 0.564 |
| AE16 | 48.57 (47.18, 49.95) | 0.353 | 0.452 |
| PCA16 | 49.11 (47.73, 50.49) | 0.312 | 0.436 |
| RAW | 52.00 (50.51, 53.49) | 0.309 | 0.446 |

Confirmatory tests (family C, Holm-adjusted; d = AE16 − other):

| Comparison | Median d (points) | Holm p | Rank-biserial r |
|---|---:|---:|---:|
| AE16 − PCA16 | −0.70 | 0.51 | −0.14 |
| AE16 − HAND | +7.13 | <0.0001 | +0.99 |
| AE16 − RAW | −2.05 | 0.0025 | −0.65 |

- AE16 clustered better than the raw signals.
- AE16 and PCA16 were not distinguishable on error rate. On the exploratory
  agreement measures, AE16 had higher ARI than PCA16 (Holm p = 0.0001) and no
  adjusted NMI difference.
- The provider's handcrafted features clustered best on every measure. The
  learned representation did not reach them.

## 3. RQ2: Anomaly Detection (Withheld Activity)

Primary metric: ROC-AUC (higher is better). Activity `ALL` is the per-seed
mean over the six withheld activities.

| Withheld activity | AE | PCA | IF |
|---|---:|---:|---:|
| 1 WALKING | 0.835 | 0.804 | 0.832 |
| 2 WALKING_UPSTAIRS | 0.880 | 0.837 | 0.796 |
| 3 WALKING_DOWNSTAIRS | 0.954 | 0.923 | 0.902 |
| 4 SITTING | 0.303 | 0.205 | 0.239 |
| 5 STANDING | 0.332 | 0.239 | 0.358 |
| 6 LAYING | 0.794 | 0.926 | 0.519 |
| **ALL** | **0.683** | **0.656** | **0.608** |

Confirmatory tests (family C): AE − PCA median +0.027, AE − IF median +0.075,
both Holm p < 0.0001, r = +1.00 (AE higher in all 30 seeds).

- Across activities, AE reconstruction error ranked unseen-activity windows
  higher than PCA and Isolation Forest did.
- The advantage is not uniform (exploratory family E3): PCA beat AE when
  LAYING was withheld, IF beat AE for STANDING, and AE and IF did not differ
  for WALKING.
- For SITTING and STANDING all detectors scored **below 0.5**: windows of the
  withheld static activity looked *more* normal than the training data. These
  activities are close to the remaining static activity, so a
  reconstruction-based novelty detector cannot separate them here. This is a
  negative result and is reported as such.
- PCA scores are deterministic, so its 30 values per activity are identical;
  the test compares AE's seed variability against a constant.
- Secondary PR-AUC (`ALL`): AE 0.393, PCA 0.378, IF 0.286; AE higher than both
  (Holm p < 0.0001).

## 4. RQ3: Edge Feasibility

Measured once, ONNX Runtime, one intra-op thread, 100 warm-up and 1000 timed
single-window runs, in the Linux container.

| Model | Parameters | float32 weights | ONNX file | Median latency | p95 latency | Max abs. ONNX difference |
|---|---:|---:|---:|---:|---:|---:|
| AE16 encoder | 44,560 | 178 KB | 186 KB | 0.017 ms | 0.024 ms | 3.6e-7 |
| PCA16 | 18,448 | 74 KB | 77 KB | 0.005 ms | 0.007 ms | 1.4e-6 |

Both models are small, and the ONNX exports reproduce the PyTorch and
scikit-learn outputs to float32 precision. The encoder needs about 2.4 times
the parameters of PCA and about 3 times its latency. These latencies describe
a server CPU, not a phone (protocol Section 14).

## 5. RQ4: BF and CBF on HAR (exploratory)

| Representation | K-Means | BF | CBF | Median CBF − BF | Holm p |
|---|---:|---:|---:|---:|---:|
| HAND | 42.05 | 78.95 | 76.15 | −3.87 | 0.030 |
| RAW | 52.00 | 76.33 | 72.18 | −3.53 | 0.023 |
| PCA16 | 49.11 | 66.98 | 63.36 | −2.80 | 0.030 |
| AE16 | 48.57 | 70.32 | 62.89 | −7.18 | 0.0001 |

Mean error rate, %. BF and CBF were worse than K-Means on every
representation (all Holm p ≤ 0.0012, r ≥ +0.99). CBF had a lower
error rate than BF on every representation, but CBF also used more fitness
evaluations (for example 2318 versus 1989 on AE16), so the comparison is not
at equal search cost. With the temporary prototype settings, neither
prototype transfers to HAR as a competitive clusterer.

## 6. Interpretation

- **RQ1:** the autoencoder representation is better than raw signals for
  K-Means, comparable to PCA of the same dimension, and worse than the
  handcrafted features.
- **RQ2:** the autoencoder is the best of the three detectors on average, but
  withheld static activities (SITTING, STANDING) are not detected by any
  method.
- **RQ3:** the encoder is small and fast enough on a PC; no phone was measured.
- **RQ4:** BF and CBF are not competitive with K-Means on HAR under the
  current prototype settings.
- **Runtimes.** Clustering runtimes on RAW include extreme outliers (mean BF
  runtime about 3100 s against a median of about 236 s), consistent with the
  run being paused and resumed across sessions and machines. Runtime fields
  are not interpreted beyond medians.
- **Environment.** Clustering seeds 0–2 ran on Windows, the rest on Linux; see
  `PROJECT_B_RUN_RECORD.md`.

## 7. Reproduce

```powershell
python analyze_project_b.py
```

The analysis validates every result file against its metadata sidecar before
writing `results/project_b/analysis/`.
