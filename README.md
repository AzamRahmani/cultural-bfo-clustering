# Cultural Bacterial Foraging for Data Clustering

[![tests](https://github.com/AzamRahmani/cultural-bfo-clustering/actions/workflows/tests.yml/badge.svg)](https://github.com/AzamRahmani/cultural-bfo-clustering/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository is a Python reimplementation and evaluation of my master's thesis (M.Sc. Computer Engineering – Software Engineering, Islamic Azad University, Qazvin Branch, 2016), which combines Bacterial Foraging Optimization with a Cultural Algorithm for data clustering. The method was rebuilt from an English translation of the thesis and tested under predeclared protocols. The Persian original and the MATLAB program were found later, in December 2026, and they describe a different variant: see [`ORIGINAL_THESIS_CHECK.md`](ORIGINAL_THESIS_CHECK.md).

## Key Findings

- **Cultural knowledge helps bacterial foraging.** In a 1,680-run experiment (4 datasets, raw and z-scored features, 7 methods, 30 seeds), the Cultural BF method reached a lower intra-cluster distance than plain BF in every seed on every dataset, at a similar evaluation cost, and was the most stable metaheuristic ([`TF1_RESULTS.md`](TF1_RESULTS.md)). An ablation with 1,200 runs shows that the knowledge itself helps in 6 of 8 cases, while much of the gain comes from the added mutation step ([`TF2_RESULTS.md`](TF2_RESULTS.md)).
- **It does not beat K-Means.** K-Means was as good or better in all 16 comparisons and significantly better in 7, at a fraction of the computation. The improvements reported in the 2016 thesis were not reproduced.
- **The reported thesis values cannot be used.** In Table 5-3 of the Persian original, 11 of the 12 values of the proposed method lie below the lowest intra-cluster distance found for the data ([`check_thesis_minimum.py`](check_thesis_minimum.py)). The K-Means, GSA and BH columns are the values published by Hatamlou (2013). Details: [`ORIGINAL_THESIS_CHECK.md`](ORIGINAL_THESIS_CHECK.md).
- **Extension to sensor data.** On UCI HAR, a 16-dimensional convolutional autoencoder clustered activities better than raw signals, comparably to PCA and worse than handcrafted features; its reconstruction error was the best novelty detector on average but failed on withheld sitting and standing; the encoder has 44,560 parameters and runs in 0.017 ms per window on a server CPU ([`PROJECT_B_RESULTS.md`](PROJECT_B_RESULTS.md)).

Every experiment has a protocol committed before it ran, 30 seeds, paired Wilcoxon tests with Holm correction, and raw results with SHA-256 fingerprints.

To run all tests or rerun any experiment in Docker, see [`DOCKER.md`](DOCKER.md): `docker compose build`, then `docker compose run --rm tests`.

The results were repeated on Ubuntu 26.04 and Debian 12 from a fresh clone: every repeated run without a neural network is the same, and the autoencoder rows differ between platforms. See [`LINUX_REPRODUCTION.md`](LINUX_REPRODUCTION.md).

## Experiment V1 (Project A)

The predefined prototype experiment ran once: 4 datasets (Iris, Wine, Glass, Cancer) × 2 algorithms (BF, CBF) × 30 seeds = 240 runs, with 8 Glass failures retained.

- `EXPERIMENT_PROTOCOL.md`: the experiment protocol
- `EXPERIMENT_V1_RUN_RECORD.md`: execution record, validation, failures, and the documented CBF archive gap
- `ANALYSIS_PLAN.md`: statistical methods, fixed before any metric was summarized
- `RESULTS_V1.md`: results and their interpretation limits
- `results/`: raw results, run metadata sidecar, and analysis outputs, stored byte for byte

In short: the BF–CBF difference depends on the dataset and the metric, CBF used more fitness evaluations, and no general superiority of either method is established.

## Project B

Learned sensor representations, anomaly detection, and edge feasibility on UCI HAR. Project A files and results are not modified.

The full experiment ran once: 360 clustering runs (26 failed), 540 anomaly runs, and 2 edge measurements.

- `PROJECT_B_RUN_RECORD.md`: execution record, environments, and failures
- `PROJECT_B_RESULTS.md`: results and their interpretation limits
- `results/project_b/`: raw results, metadata sidecars, exported ONNX models, and analysis outputs, stored byte for byte

In short: the autoencoder representation clustered better than raw signals, comparably to PCA, and worse than the handcrafted features; autoencoder reconstruction error was the best anomaly detector on average but failed, like the others, on withheld static activities; BF and CBF were not competitive with K-Means.

- `PROJECT_B_PROTOCOL.md`: protocol version 1, frozen as tag `project-b-protocol-v1` before any training
- `PROJECT_B_DATA.md`: dataset source, license, fingerprints, and structural check
- `har_data.py`: fingerprint-checked loader for the provider's subject-wise split
- `har_preprocessing.py`: standardization fitted on training windows only
- `har_autoencoder.py`: the fixed convolutional autoencoder and deterministic CPU training
- `project_b_runs.py`: shared run checks, metadata, and fingerprinted CSV output
- `run_project_b_clustering.py`: RQ1/RQ4 clustering experiment (`results/project_b/clustering_results.csv`)
- `run_project_b_anomaly.py`: RQ2 leave-one-activity-out anomaly experiment (`results/project_b/anomaly_results.csv`)
- `run_project_b_edge.py`: RQ3 model size and ONNX Runtime latency (`results/project_b/edge_results.csv`)
- `test_project_b.py`: tests, including leakage checks (`python test_project_b.py`)
- `analyze_project_b.py`: predeclared analysis (`results/project_b/analysis/`)

The raw data is not in Git; download it to `data/raw/uci_har_240.zip` as described in `PROJECT_B_DATA.md`.

## Thesis Verification

- `THESIS_DIRECT_READING.md`: Chapters 4 and 5 read directly; confirmed items, unspecified parameters, new findings, and the decisions they require
- `ORIGINAL_THESIS_CHECK.md`: comparison with the Persian original and the MATLAB program
- `check_thesis_scaling.py`: shows that the thesis K-Means intra-cluster distances match unnormalized Iris and Wine
- `THESIS_FAITHFUL_DECISIONS.md`: decisions and documented assumptions for the thesis-faithful variants
- `thesis_common.py`, `bf_thesis.py`, `baselines_thesis.py`: thesis-faithful BF, CBF, and GA, PSO, GSA, BH baselines on raw or z-scored data; the Project A prototypes are unchanged
- `test_thesis_faithful.py`: tests for the thesis-faithful variants (`python test_thesis_faithful.py`)
- `THESIS_FAITHFUL_PROTOCOL.md`: protocol of experiment TF1 (1,680 runs), fixed before any run
- `run_thesis_faithful.py`, `analyze_thesis_faithful.py`: TF1 runner and its predeclared analysis (`results/thesis_faithful/`)
- `THESIS_FAITHFUL_ABLATION_PROTOCOL.md`, `run_ablation.py`, `TF2_RESULTS.md`: ablation TF2, which part of CBF brings the gain
- `check_thesis_minimum.py`: lowest possible intra-cluster distances against Table 5-3
- `TF1_RESULTS.md`: TF1 results. CBF beats BF and the metaheuristic baselines and is the most stable of them, but does not beat K-Means, and the improvements reported in Tables 5-3 and 5-5 were not reached

## Current Implementation

- K-Means baselines for Iris, Wine, Glass, and Cancer
- Manual verification of the within-cluster squared-distance calculation
- Reusable BF (`run_bf`) with tumble-and-swim movement, health accumulation, reproduction, and elimination-dispersal
- Reusable CBF prototype (`run_cbf`) with situational and normative knowledge and an archived best solution
- Temporary empty-cluster rejection policy
- Runtime and fitness-evaluation instrumentation
- External evaluation with optimal cluster-to-class mapping (`clustering_evaluation.py`)
- Validated CSV result records (`experiment_results.py`)
- Configurable experiment runner with clean-tree check and metadata sidecar (`run_prototype_experiments.py`)
- Predeclared statistical analysis (`analyze_prototype_results.py`)
- Jcc interaction term (`bacterial_interaction.py`), used by the thesis-faithful BF and CBF in `bf_thesis.py`, not by the prototypes

## Project Files

- `data_loader.py`: Loads and standardizes the four verified datasets
- `run_prototype_experiments.py`: Runs the protocol experiment and writes results plus `.metadata.json`
- `analyze_prototype_results.py`: Validates results and writes descriptive and paired-test CSVs
- `test_project.py`: Regression and behavior tests for the whole repository
- `iris_baseline.py`: K-Means baseline and manual distance verification
- `bf_iris.py`: Simplified BF prototype with tumble-and-swim, health accumulation, reproduction, and elimination-dispersal
- `cbf_iris.py`: Experimental CBF prototype with situational and normative knowledge
- `bf_reusable.py`: Reusable BF implementation with result validation for Iris and Wine
- `cbf_reusable.py`: Reusable CBF prototype with situational and normative knowledge
- `compare_iris.py`: Runs and compares the existing K-Means, BF, and CBF experiments
- `evaluate_wine_seeds.py`: Runs the verified five-seed Wine evaluation and creates the evaluation chart
- `iris_comparison.png`: Visual comparison of fitness and silhouette score
- `wine_baseline.py`: Loads and standardizes the Wine dataset, runs K-Means on all 13 standardized features, verifies the within-cluster squared-distance calculation, and creates a two-dimensional PCA visualization.
- `wine_clusters.png`: Displays the Wine K-Means clusters after projecting the 13 standardized features into two principal components.

## Wine K-Means Baseline

The Wine dataset contains 178 samples, 13 numerical features, and 3 known classes. The known class labels are loaded as reference information but are not used by K-Means during clustering.

| Metric | Result |
|---|---:|
| Samples | 178 |
| Features | 13 |
| Clusters | 3 |
| K-Means inertia | 1277.9285 |
| Silhouette score | 0.2849 |
| PCA variance represented by two components | 55.41% |

- K-Means was trained on all 13 standardized features.
- PCA was used only to create a two-dimensional visualization.
- The first two principal components represent approximately 55.41% of the original variance.
- Cluster identifiers do not automatically correspond to the known Wine class identifiers.
- The diagram does not prove that the clustering is correct.
- Wine inertia must not be compared directly with Iris inertia because the datasets have different sample counts, features, and distributions.
- Reusable BF and CBF runs use the standardized 13-feature Wine data directly.

## Wine Cluster Visualization

![Wine K-Means clusters](wine_clusters.png)

Each point represents one Wine sample. Colors represent K-Means cluster assignments. PCA is used only for visualization; clustering uses all 13 standardized features.

## Reusable BF and CBF Implementations

`bf_reusable.py` exposes `run_bf`, which initializes a bacterial population, evaluates within-cluster squared distance, performs tumble-and-swim movement, accumulates health, reproduces, and applies elimination-dispersal. `cbf_reusable.py` exposes `run_cbf`, extending this prototype with situational and normative knowledge. Both functions return fitness, silhouette, labels, centers, population state, and diagnostic counters.

These are reusable exploratory implementations. They are not a claim that the thesis has been fully reproduced, and the CBF implementation is not a complete Cultural Algorithm.

### Temporary Prototype Settings

Unless overridden, the reusable functions currently use these temporary prototype settings:

- 20 bacteria
- 50 iterations
- 3 clusters
- BF/CBF step size of 0.1
- At most 3 swim steps per movement
- CBF acceptance ratio of 0.35, cultural influence of 0.05, and reproduction and elimination intervals of 10 iterations

These settings are implementation defaults for repeatable experiments, not verified thesis parameters.

### Temporary Empty-Cluster Policy

The current temporary policy rejects any candidate whose nearest-center assignments do not contain every requested cluster. Rejected candidates receive infinite fitness and are not accepted into the optimization state. The policy is checked by the reusable regression tests, but its equivalence to the thesis policy is an **unverified interpretation**.

## Verified Reusable Results

Results below were generated with random seed 42, three clusters, and the reusable default settings. Lower fitness is better and higher silhouette is generally better.

| Dataset | Method | Fitness | Silhouette | Nonempty clusters |
|---|---|---:|---:|---:|
| Iris | Reusable BF | 176.8929 | 0.4483 | 3 |
| Iris | Reusable CBF | 152.6087 | 0.4566 | 3 |
| Wine | Reusable BF | 3366.1483 | 0.1528 | 3 |
| Wine | Reusable CBF | 2316.0097 | 0.1722 | 3 |

The seed-42 values are regression results for this prototype configuration. They do not establish that CBF is generally superior.

### Wine Five-Seed Evaluation

The verified Wine evaluation uses seeds 0 through 4. Each run produced 3 nonempty clusters.

| Method | Mean fitness | Fitness standard deviation | Mean silhouette | Silhouette standard deviation |
|---|---:|---:|---:|---:|
| BF | 3438.8466 | 135.5958 | 0.1169 | 0.0254 |
| CBF | 2336.5023 | 98.8359 | 0.1653 | 0.0503 |

The five-seed results are an initial stability check only. Five seeds are insufficient to establish statistical significance, and the results do not prove general CBF superiority.

![Wine reusable BF and CBF across five seeds](wine_seed_evaluation.png)

## Current Iris Results

| Method | Fitness | Silhouette |
|---|---:|---:|
| K-Means | 139.8205 | 0.4599 |
| BF prototype | 176.8929 | 0.4483 |
| CBF prototype | 157.4860 | 0.4571 |

- Lower fitness is better.
- Higher silhouette is generally better.
- K-Means currently has the strongest result.
- CBF performs better than BF in this fixed-seed experiment.
- These results are descriptive, not statistical.

## Comparison Chart

![Comparison of Iris clustering results](iris_comparison.png)

Comparison on standardized Iris data using three clusters and one fixed random seed.

## Dataset

Iris contains:

- 150 samples
- 4 numerical features
- 3 known classes

The known labels are not used during clustering optimization.

## Installation

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the Tests and Experiment

```powershell
python test_project.py
python run_prototype_experiments.py --dry-run
python run_prototype_experiments.py --output <new path>.csv
python analyze_prototype_results.py --output-dir <new folder>
```

A real experiment run refuses to start when tracked files have uncommitted changes. The committed V1 results must not be overwritten; write new runs to a new path.

## Docker

The image is built from a committed Git state, never from the working tree, and caches the OpenML datasets so it runs without network access.

```powershell
docker build --build-arg GIT_REF=project-a-v1 -t cultural-bfo-clustering:project-a-v1 .
docker run --rm --network none cultural-bfo-clustering:project-a-v1
docker run --rm --network none cultural-bfo-clustering:project-a-v1 python analyze_prototype_results.py --output-dir /tmp/out
```

Verified on 2026-11-02 (Linux container, Python 3.14.5, image `python:3.14.5-slim-bookworm`):

- `test_project.py` passes offline with the same seed-42 regression values and fitness-evaluation counts as on Windows.
- The V1 results CSV keeps its recorded SHA-256 fingerprint.
- Re-running the analysis gives identical paired-test output. In the descriptive output, 27 confidence-interval bounds differ from the Windows-generated file in the last floating-point digit (maximum relative difference 1.2e-15), from platform differences in floating-point libraries; all other values are identical.

## License and Citation

The code is released under the [MIT License](LICENSE). If you use the code or results, please cite them using [`CITATION.cff`](CITATION.cff); GitHub shows a "Cite this repository" button for it.
