"""Show that 11 of the 12 values of the proposed method in thesis Table 5-3 lie below the lowest intra-cluster distance found for the data.

For each dataset, the sum of Euclidean distances is minimized over the centers directly (geometric medians,
Weiszfeld iterations) from many random starts. No clustering with the same number of clusters should score lower
than this minimum. It is a numerical minimum, not a formal proof.

python check_thesis_minimum.py [--starts 400]
"""
import argparse

import numpy as np

from data_loader import load_standardized_dataset

# Table 5-3 of the Persian original: best, mean and worst of the proposed method (CBF).
TABLE_5_3 = {
    "iris": (3, {"best": 95.45632, "mean": 96.54812, "worst": 96.34207}),
    "wine": (3, {"best": 15291.33341, "mean": 15995.33781, "worst": 16101.32785}),
    "glass": (6, {"best": 198.7692, "mean": 204.56109, "worst": 204.33109}),
    "cancer": (2, {"best": 2963.55498, "mean": 2963.31206, "worst": 2963.23741}),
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
        for statistic, value in reported.items():
            print(f"  {statistic:9s}{value:>10}  {'BELOW the minimum' if value < lowest - 0.005 else 'possible'}")
