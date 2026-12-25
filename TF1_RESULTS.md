# Thesis-Faithful Experiment TF1: Results

Predeclared analysis (`THESIS_FAITHFUL_PROTOCOL.md` Section 9) of the single
TF1 run. Numbers come from `results/thesis_faithful/analysis/`; values here
are rounded. Lower is better for every measure reported.

**Scope.** TF1 tests the reconstruction of `THESIS_FAITHFUL_DECISIONS.md`,
not the original MATLAB code. All 1,680 runs succeeded.

## 1. Run Record

Commit `19fbe5b`, clean tree, one Linux x86_64 environment (Intel Xeon,
Python 3.13.18, numpy 2.5.2, scikit-learn 1.9.0, scipy 1.18.0). The run
completed Iris and Wine, stopped when OpenML was unreachable for Glass, and
resumed from its checkpoint once access was allowed; `tf1.log` shows both
sessions. Each unit is seeded independently, so the resume does not change
any value.

## 2. RQ1: CBF versus BF (thesis claim)

Confirmatory family C (raw features), d = CBF − BF, n = 30 pairs each:

| Dataset | Intra-cluster distance, median d | Holm p | Error rate, median d (points) | Holm p | r (error) |
|---|---:|---:|---:|---:|---:|
| Iris | −12.1 | < 0.0001 | −0.67 | 0.54 | −0.21 |
| Wine | −451.4 | < 0.0001 | 0.00 | 0.54 | −0.42 |
| Glass | −133.5 | < 0.0001 | −6.08 | < 0.0001 | −0.99 |
| Cancer | −892.9 | < 0.0001 | −1.46 | < 0.0001 | −0.99 |

CBF reached a lower intra-cluster distance than BF in all 30 seeds on every
dataset. Its error rate was lower on Glass and Cancer; on Iris and Wine no
adjusted difference was found. On z-scored features (family E1) the
distance result is the same, and the error rate is also lower on Wine
(median −35.7 points); Iris again shows no difference.

CBF used a similar number of objective evaluations as BF, within about 10%
(for example 2,291 versus 2,390 on raw Iris, 3,098 versus 2,895 on raw
Glass), so this advantage is not bought with extra evaluations.

## 3. RQ2: CBF versus the Other Methods (exploratory, family E2)

| Compared with | CBF lower (Holm p < 0.05) | No difference | CBF higher |
|---|---:|---:|---:|
| GA | 14 | 2 | 0 |
| PSO | 13 | 3 | 0 |
| GSA | 11 | 5 | 0 |
| BH | 12 | 4 | 0 |
| K-Means | 0 | 9 | 7 |

Counts over 4 datasets × 2 scalings × 2 primary measures. CBF beat every
metaheuristic baseline in most comparisons and was never worse than one.
It did not beat K-Means anywhere. K-Means reached a lower intra-cluster
distance on raw Iris, Glass and Cancer and on z-scored Wine and Glass, and a
lower error rate on raw Glass and z-scored Wine (3.8% versus 10.2% mean).
The metaheuristics used 900 to 3,100 objective evaluations per run;
K-Means needed 2 to 8 Lloyd iterations.

## 4. RQ3: Comparison with the Reported Values (raw features)

Intra-cluster distance, thesis value (Table 5-3) beside the TF1 minimum over
30 runs:

| Dataset | Method | Thesis | TF1 minimum | TF1 mean |
|---|---|---:|---:|---:|
| Iris | K-Means | 97.33 | 97.20 | 97.22 |
| Iris | CBF | 95.98 | 97.04 | 97.42 |
| Wine | K-Means | 16,555.7 | 16,555.7 | 17,151.4 |
| Wine | CBF | 16,214.8 | 16,545.2 | 16,679.8 |
| Cancer | K-Means | 2,964.4 | 2,987.0 | 2,988.3 |
| Cancer | CBF | 2,836.2 | 2,979.5 | 2,994.5 |

- **K-Means** reproduces the thesis value on Iris and Wine and is within 1%
  on Cancer.
- **The improvements the thesis reports were not reached.** No method in
  any of the 210 raw runs per dataset reached the thesis values for GA, PSO,
  BFOA or the proposed method on Wine or Cancer; on Iris, only the thesis
  K-Means value was reached.
- **Why they could not be reached.** Eight of these values lie below the lowest distance found for the data
  with the same number of clusters (Iris 96.54, Wine 16,292.18, Cancer 2,964.39; `check_thesis_minimum.py`).
  The thesis K-Means value on Cancer equals that minimum; K-Means itself gives 2,986.96.
- **Stability agrees in direction.** Among the methods of Table 5-4, CBF had
  the smallest sample standard deviation of intra-cluster distance on every
  dataset (Iris 0.18, Wine
  94.5, Cancer 7.0; thesis 0.31, 76.2, 18.8). The baselines varied far more
  than Table 5-4 reports (for example GA on Wine 1,037 versus 142.6).
- **Error rates do not fit one preprocessing.** On raw Wine every method
  had a mean error rate of 30% to 35%; the thesis reports 10.7% to 16.9%. The raw
  intra-cluster distances match the thesis, but the error rates do not, so
  Tables 5-3 and 5-5 are unlikely to come from the same preprocessing. On
  Cancer the TF1 error rates (3.9% for CBF and K-Means) are close to the
  thesis range (3.4% to 5.9%), but K-Means is not the worst method there.

## 5. RQ4: Scaling (exploratory)

Scaling changes the ranking. On raw features CBF ranks first or second by
mean intra-cluster distance on every dataset; on z-scored Wine K-Means is
first on both measures. Z-scoring cut the Wine error rate of K-Means from
34.0% to 3.8% and of CBF from 29.8% to 10.2%. Rankings per dataset are in
`rankings.csv`.

## 6. Interpretation

- **Supported:** the cultural component improves bacterial foraging. CBF
  beats BF on compactness in every seed and on error rate where the data
  allow a difference, at similar evaluation cost, and it is the most stable
  method among the metaheuristics.
- **Not supported:** that the proposed method beats K-Means, and the size of
  the improvements in Tables 5-3 and 5-5. Under this reconstruction K-Means
  is equal or better while using a tiny fraction of the computation.
- **Limits:** the reconstruction rests on the assumptions of
  `THESIS_FAITHFUL_DECISIONS.md` (encoding, fixed k, Passino defaults,
  repair, schedule). A different reading of the unspecified parts could
  change the results; the agreement of K-Means with Table 5-3 shows that
  the data and the distance measure are not the source of the gap.

## 7. Reproduce

```powershell
python run_thesis_faithful.py --output <new path>.csv
python analyze_thesis_faithful.py --results <new path>.csv --output-dir <new folder>
```
