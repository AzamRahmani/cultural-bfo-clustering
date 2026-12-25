"""Show that several values of thesis Table 5-3 lie below the lowest intra-cluster distance found for the data.

For each dataset, the sum of Euclidean distances is minimized over the centers directly (geometric medians,
Weiszfeld iterations) from many random starts. No clustering with the same number of clusters should score lower
than this minimum. It is a numerical minimum, not a formal proof.

python check_thesis_minimum.py [--starts 400]
"""
import argparse

import numpy as np

from data_loader import load_standardized_dataset

TABLE_5_3 = {
    "iris": (3, {"K-Means": 97.33, "GA": 96.89, "PSO": 96.65, "BFOA": 96.41, "Proposed": 95.98}),
    "wine": (3, {"K-Means": 16555.7, "GA": 16401.2, "PSO": 16329.6, "BFOA": 16286.4, "Proposed": 16214.8}),
    "cancer": (2, {"K-Means": 2964.4, "GA": 2917.6, "PSO": 2891.3, "BFOA": 2864.7, "Proposed": 2836.2}),
}


def geometric_median(points, center):
    for _ in range(300):
        weights = 1.0 / np.maximum(np.linalg.norm(points - center, axis=1), 1e-9)
        moved = (points * weights[:, None]).sum(axis=0) / weights.sum()
        if np.abs(moved - center).max() < 1e-9:
            return moved
        center = moved
    return center


def local_minimum(X, k, rng):
    centers = X[rng.choice(len(X), k, replace=False)].copy()
    previous = None
    for _ in range(200):
        labels = ((X[:, None] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        if np.unique(labels).size < k:
            return np.inf
        if previous is not None and np.array_equal(labels, previous):
            break
        previous = labels
        centers = np.array([geometric_median(X[labels == j], X[labels == j].mean(axis=0)) for j in range(k)])
    return float(np.linalg.norm(X - centers[labels], axis=1).sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, default=400)
    starts = parser.parse_args().starts
    for name, (k, reported) in TABLE_5_3.items():
        X = np.asarray(load_standardized_dataset(name)[0], dtype=float)
        rng = np.random.default_rng(0)
        values = np.array([local_minimum(X, k, rng) for _ in range(starts)])
        lowest = values.min()
        print(f"{name}: lowest D found {lowest:.4f} ({int((values < lowest + 1e-3).sum())} of {starts} starts)")
        for method, value in reported.items():
            print(f"  {method:9s}{value:>10}  {'BELOW the minimum' if value < lowest - 0.05 else 'possible'}")
