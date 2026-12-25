# Thesis Direct Reading: Chapters 4 and 5

This record verifies the items of `docs/archive/THESIS_EVIDENCE_AUDIT.md` against the text of
`original_thesis.pdf` (83 pages, kept in the separate `AzamRahmani/thesis`
repository), Chapters 4 (Proposed Data-Clustering Method) and 5 (Experiments
and Evaluation of Results). Section numbers below are the thesis's own.

It records evidence and decisions to be taken. It changes no algorithm, test,
or result.

**Note (December 2026):** `original_thesis.pdf` is an English translation that differs from the Persian original in
Chapters 4 and 5. See `ORIGINAL_THESIS_CHECK.md`.

## 1. Confirmed by Direct Reading

| Item | Thesis evidence | Section |
|---|---|---|
| Intra-cluster distance | D = Σⱼ Σ_{xᵢ∈Cⱼ} ‖xᵢ − cⱼ‖, ordinary (not squared) Euclidean | 5-2-1 |
| Error rate | misclassified / total × 100, after matching clusters to classes to maximize correct assignments | 5-2-2 |
| Parameters (Table 5-1) | S = 10, MaxIter = 100, Nre = 30, Pr = 0.60, Ps = 0.10, Pm = 0.10, Kmax = 10, Pac = 0.20 | 5-3 |
| Datasets (Table 5-2) | Iris 150×4, 3 classes; Wine 178×13, 3; Wisconsin Breast Cancer 683×9, 2 | 5-3 |
| Jcc | Jcc(θ, P) = Σᵢ [−dₐ exp(−wₐ Σₘ (θₘ − θₘⁱ)²) + hᵣ exp(−wᵣ Σₘ (θₘ − θₘⁱ)²)], added to the objective when health is evaluated | 4-2-1 |
| BF loop structure | nested: elimination-dispersal ⊃ reproduction ⊃ chemotactic steps; least healthy half removed, healthiest half duplicated; best bacterium retained | 4-2-2, Figure 4-2 |
| Belief space | normative, situational, domain, temporal, spatial knowledge, search history; acceptance and influence functions | 4-3 |
| Structural operators | replacement, division (split), merging, repair, gene transfer | 4-4 |
| Implementation | MATLAB, repeated runs; best, worst, mean, standard deviation reported | 5-1, 5-3 |

## 2. Not Specified in the Thesis

These are needed for a faithful implementation but appear nowhere in
Chapters 4 and 5:

- Jcc coefficients dₐ, wₐ, hᵣ, wᵣ.
- Step size C(i), chemotactic steps N_c, swim length N_s, elimination-dispersal events N_ed and probability P_ed.
- Equation 4-2: the text announces "the exact relation", but only N_accept(G) = f(popsize, P_accept, G) is given.
- The influence function's equation.
- The candidate encoding: "cluster assignments or cluster-related information".
- The number of repeated runs and the standard-deviation convention (population or sample).

## 3. New Findings

### 3.1 Table 5-3 was computed on unnormalized data

Section 5-3 states that feature values were normalized before clustering. The
K-Means values in Table 5-3 match unnormalized data instead
(`python check_thesis_scaling.py`, best of 20 K-Means seeds):

| Dataset | Thesis K-Means | Raw | Z-score | Min-max |
|---|---:|---:|---:|---:|
| Iris | 97.33 | 97.20 | 129.00 | 29.22 |
| Wine | 16,555.70 | 16,555.68 | 450.79 | 88.70 |

Wine matches to two decimals; Iris 97.33 is within 0.2% of the best raw value
found here (97.20), while both normalized variants are far off. Cancer could not be checked in this
environment because OpenML was unreachable. The repository's current
pipeline standardizes features, so its fitness values are not comparable with
Table 5-3.

### 3.2 Two candidate objective functions

Section 4-4 says the objective "evaluates the compactness and separation" of
clusters and that the Davies-Bouldin index "is used as one criterion for
evaluating candidate partitions". Section 5-2-1 evaluates results with the
intra-cluster distance D. The thesis does not say which one bacteria are
optimized on. The repository currently optimizes squared Euclidean distance,
which is neither.

### 3.3 Iteration budget versus loop structure

Figure 4-2 describes the classic nested BFOA loops, but Table 5-1 gives a
single MaxIter = 100 and a "reproduction interval" Nre = 30, which reads as a
flat loop with reproduction every 30 iterations. The two descriptions do not
determine one schedule.

### 3.4 Variable cluster count versus fixed-k evaluation

Kmax = 10 with split and merge operators implies that candidates may change
their number of clusters, while the error rate and Table 5-3 compare against
a fixed class count (3, 3, 2). How the final k is fixed is not stated.

### 3.5 Chapter 5 and Chapter 6 disagree

Confirmed: Chapter 5 evaluates Iris, Wine, Cancer against K-Means, GA, PSO,
and BFOA. Chapter 6 (6-2) summarizes four datasets including Glass and
comparison methods K-Means, GSA, BF, and BH, none of which have results in
Chapter 5. GSA and BH are listed as missing implementations in
`docs/archive/REPRODUCTION_STATUS.md`; on the Chapter 5 evidence they are not needed, and
GA and PSO would be.

## 4. Decisions Required

1. **Scaling for reproduction:** compare with Table 5-3 on raw data (matches the
   reported numbers) or keep standardized data (matches the stated method).
2. **Optimization objective:** ordinary Euclidean D, Davies-Bouldin, or a
   combination.
3. **Comparison methods:** the Chapter 5 set (GA, PSO, BFOA) or the Chapter 6 set
   (GSA, BF, BH).
4. **Unspecified parameters (Section 2):** take standard BFOA defaults from the
   literature, documented as assumptions.
5. **Cluster count:** fixed k equal to the class count, or variable k up to
   Kmax with a stated rule for the final k.
