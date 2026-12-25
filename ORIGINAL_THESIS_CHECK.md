# Check Against the Persian Original

TF1, TF2 and `THESIS_DIRECT_READING.md` are based on an English translation of the thesis made in August
2026. In December 2026 the Persian original (version of 15 February 2017) and a MATLAB program
(files dated 2014 to 1 January 2016) were found and compared with it.

## The translation is not reliable for Chapters 4 and 5

| | Translation | Persian original |
|---|---|---|
| Datasets | Iris, Wine, Cancer | Iris, Wine, Glass, Cancer |
| Comparison methods | K-Means, GA, PSO, BFOA | K-Means, GSA, BF, BH |
| Bacteria | 10 | 100 |
| Reproduction (N_re) | 30 | 4 |
| Replace / split / merge | 0.60 / 0.10 / 0.10 | 0.45 / 0.30 / 0.25 |
| Maximum clusters | 10 | 30 |
| Acceptance ratio | 0.20 | 0.35 |
| Acceptance (Eq. 4-2) | formula missing | [popsize P + popsize (1 - P) / g] |
| Encoding | not defined | a variable-length list of clusters |
| Normalization | stated | not mentioned |

All numbers in Tables 5-3 to 5-5 also differ.

## What this means for TF1 and TF2

They test a relative of the thesis method: bacterial foraging with chemotaxis on cluster centers, guided
by a belief space. The original method has no chemotaxis. It copies, mutates and repairs lists of clusters.
TF1 and TF2 remain valid for the method they define, but "thesis-faithful" refers to the translation.

## The reported values

- 11 of the 12 values of the proposed method in Table 5-3 are below the lowest distance found
  (`python check_thesis_minimum.py`).
- The reported worst value is lower than the mean on Iris, Glass and Cancer.
- The standard deviations of the proposed method are too small for the reported range on Iris, Wine and Cancer.
- The K-Means, GSA and BH columns are the values published in A. Hatamlou, "Black hole: A new heuristic
  optimization approach for data clustering", Information Sciences 222, 2013.

How the values of the proposed method were produced is not known.

## The MATLAB program

It optimizes squared distances to a central data point and does not fix the number of clusters. A C++ port,
run with the settings of the original Table 5-1, returned a median of 18 clusters on Iris (100 runs) with a mean
intra-cluster distance of 174.7. K-Means with 18 clusters gives 45.9. This version did not produce the reported
values. The program itself is not part of this repository.
