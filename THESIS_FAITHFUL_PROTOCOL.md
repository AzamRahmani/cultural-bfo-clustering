# Thesis-Faithful Experiment TF1: Protocol

Version 1. Fixed and committed before any TF1 run. Algorithms and assumptions
are those of `THESIS_FAITHFUL_DECISIONS.md`; Project A and Project B files and
results are not modified.

## 1. Purpose

TF1 runs the thesis-faithful Cultural BF (CBF) against the comparison methods
of both thesis chapters, on both feature scalings, and sets the results beside
the values the thesis reports. It tests the thesis claims under a documented
reconstruction; it cannot confirm the original MATLAB implementation.

## 2. Research Questions

- **RQ1 (thesis claim):** Does CBF reach a lower intra-cluster distance and a
  lower error rate than thesis-faithful BF (BFOA)?
- **RQ2 (comparison methods):** How does CBF compare with K-Means, GA, PSO, GSA
  and BH on the same measures?
- **RQ3 (reported values, descriptive):** How close are the TF1 values on raw
  features to thesis Tables 5-3, 5-4 and 5-5?
- **RQ4 (scaling, exploratory):** Does the ranking of methods change between
  raw and z-scored features?

## 3. Datasets and Cluster Counts

Loaded with `data_loader.load_standardized_dataset`, which returns the raw
features used here: Iris (150 × 4, k = 3), Wine (178 × 13, k = 3), Glass
(214 × 9, k = 6), Cancer (OpenML breast-w, 683 × 9 after removing rows with
missing values, k = 2). Glass has no thesis-reported values; it appears only
in Chapter 6.

## 4. Scalings

`raw` (features as loaded) and `zscore` (mean 0, population standard deviation
1, fitted on the whole dataset). Each measure is computed in the space of its
run's scaling. Values are never compared across scalings or datasets.

## 5. Methods

| Method | Implementation | Thesis chapter |
|---|---|---|
| KMEANS | scikit-learn `KMeans`, k-means++ initialization, `n_init=1`, `random_state=seed` | 5 and 6 |
| GA | `baselines_thesis.run_ga` | 5 |
| PSO | `baselines_thesis.run_pso` | 5 |
| BF | `bf_thesis.run_bf_thesis` (BFOA in Chapter 5, BF in Chapter 6) | 5 and 6 |
| GSA | `baselines_thesis.run_gsa` | 6 |
| BH | `baselines_thesis.run_bh` | 6 |
| CBF | `bf_thesis.run_cbf_thesis` | proposed method |

All settings are the module defaults; nothing is tuned.

## 6. Seeds and Run Count

Seeds 0–29, the same for every method; each run's random generator is seeded
with its seed only. 4 datasets × 2 scalings × 7 methods × 30 seeds = 1,680
runs.

## 7. Per-Run Fields

dataset, scaling, method, seed, run_status, failure_description,
squared_distance (the optimization objective), intra_cluster_distance (D,
Section 5-2-1), error_rate_percent (Section 5-2-2 with optimal one-to-one
mapping), objective_evaluations, repairs, runtime_seconds.

For KMEANS, objective_evaluations is the number of Lloyd iterations and
repairs is 0.

## 8. Metrics

| Metric | Role | Better |
|---|---|---|
| intra_cluster_distance | primary | lower |
| error_rate_percent | primary | lower |
| squared_distance | secondary (optimization objective) | lower |
| objective_evaluations, runtime_seconds | cost, descriptive | lower |

## 9. Statistics

Descriptive statistics per dataset × scaling × method over successful runs:
count, mean, population standard deviation, sample standard deviation,
median, minimum (the "best" of thesis tables), maximum ("worst"),
quartiles, interquartile range, Student t 95% confidence interval.

Paired comparisons by seed, complete cases only: two-sided Wilcoxon
signed-rank (`zero_method="wilcox"`, `method="auto"`), matched-pairs
rank-biserial r, median difference d = CBF − other, Holm-Bonferroni within
each family at α = 0.05. All differences zero → no test, r = 0.

| Family | Role | Comparisons |
|---|---|---|
| C | confirmatory, RQ1 | CBF − BF on intra_cluster_distance and error_rate_percent, per dataset, raw scaling (8 tests) |
| E1 | exploratory, RQ1 | the same on zscore scaling (8) |
| E2 | exploratory, RQ2 | CBF − KMEANS, GA, PSO, GSA, BH on both primary metrics, per dataset and scaling (80) |

RQ3 is descriptive: for Iris, Wine and Cancer on raw features, each method's
minimum and sample standard deviation of intra_cluster_distance and its mean
and minimum error rate are set beside Tables 5-3, 5-4 and 5-5, with the
difference. No test is run against reported values. RQ4 is descriptive:
methods are ranked by mean of each primary metric per dataset and scaling.

## 10. Failure Policy

A run that raises an exception is recorded as failed with its description
and kept. No run is repeated or replaced.

## 11. Outputs

`results/thesis_faithful/tf1_results.csv` with a metadata sidecar holding the
environment, Git commit, command, timestamps, the SHA-256 of this protocol
file, and the CSV fingerprint. The run refuses to start on a working tree with
uncommitted changes to tracked files, and resumes from a checkpoint after an
interruption. The analysis writes to `results/thesis_faithful/analysis/`.

## 12. Interpretation Rules

- TF1 tests a reconstruction. Agreement with the thesis tables supports the
  reconstruction and the reported numbers together; disagreement does not
  show which of the two differs.
- The assumptions of `THESIS_FAITHFUL_DECISIONS.md` hold throughout. BF and
  CBF use more objective evaluations per iteration than the baselines; the
  comparison is at equal iterations, not equal cost.
- The thesis does not state its run count or standard-deviation convention;
  TF1 uses 30 runs and reports both conventions.
- Negative and inconclusive results are reported.
