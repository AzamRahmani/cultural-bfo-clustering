"""Run ablation TF2 (THESIS_FAITHFUL_ABLATION_PROTOCOL.md).

python run_ablation.py --output results/thesis_faithful/tf2_results.csv
"""
import argparse
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import bf_thesis
from clustering_evaluation import clustering_error_rate
from clustering_metrics import within_cluster_sum_euclidean_distance
from run_thesis_faithful import DATASETS, NUM_CLUSTERS, SCALINGS, in_data_space, load_dataset

VARIANTS = ("BF", "BLIND", "CULTURE", "RESTRUCTURE", "CBF")
COLUMNS = ("dataset", "scaling", "variant", "seed", "squared_distance", "intra_cluster_distance",
           "error_rate_percent", "objective_evaluations")


def blind_belief(X, seed):
    """A belief space without knowledge: full data ranges and a random bacterium as exemplar."""
    z = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    rng = np.random.default_rng([seed, 1])

    class BlindBelief(bf_thesis.BeliefSpace):
        def update(self, positions, objectives, exemplar):
            self.exemplar = np.array(positions[rng.integers(len(positions))], copy=True)
            self.lower = np.broadcast_to(z.min(axis=0), self.exemplar.shape)
            self.upper = np.broadcast_to(z.max(axis=0), self.exemplar.shape)
            self.updates += 1

    return BlindBelief


def run_variant(X, k, scaling, seed, variant):
    if variant == "BF":
        return bf_thesis.run_bf_thesis(X, k, scaling, seed)
    if variant == "CBF":
        return bf_thesis.run_cbf_thesis(X, k, scaling, seed)
    if variant == "CULTURE":
        return bf_thesis.run_cbf_thesis(X, k, scaling, seed, split_probability=0.0)
    if variant == "RESTRUCTURE":
        return bf_thesis.run_cbf_thesis(X, k, scaling, seed, replacement_probability=0.0)
    original = bf_thesis.BeliefSpace
    bf_thesis.BeliefSpace = blind_belief(X, seed)
    try:
        return bf_thesis.run_cbf_thesis(X, k, scaling, seed, split_probability=0.0)
    finally:
        bf_thesis.BeliefSpace = original


def unit(job):
    dataset, scaling, seed = job
    X, y = load_dataset(dataset)
    Xs = in_data_space(X, scaling)
    rows = []
    for variant in VARIANTS:
        r = run_variant(X, NUM_CLUSTERS[dataset], scaling, seed, variant)
        rows.append((dataset, scaling, variant, seed, r.objective,
                     within_cluster_sum_euclidean_distance(Xs, r.labels, r.centers),
                     clustering_error_rate(y, r.labels)["error_rate_percent"], r.evaluations))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=2)
    arguments = parser.parse_args()
    jobs = [(d, s, seed) for d in DATASETS for s in SCALINGS for seed in range(30)]
    with Pool(arguments.processes) as pool:
        rows = [row for part in pool.imap(unit, jobs, chunksize=2) for row in part]
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with open(arguments.output, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {arguments.output}")
