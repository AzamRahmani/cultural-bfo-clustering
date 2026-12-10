"""Check which feature scaling reproduces the thesis K-Means intra-cluster distances.

Thesis Table 5-3 reports K-Means intra-cluster distance (sum of ordinary
Euclidean distances to the assigned centroid) of 97.33 for Iris and 16,555.7
for Wine, while Section 5-3 states that features were normalized. This script
computes the same quantity on raw, z-scored, and min-max scaled data.

Uses scikit-learn's bundled Iris and Wine data; no network access is needed.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris, load_wine
from sklearn.preprocessing import MinMaxScaler, StandardScaler

THESIS_KMEANS = {"Iris": 97.33, "Wine": 16555.7}
SEEDS = range(20)


def best_intra_cluster_distance(X, k):
    """Lowest sum of Euclidean sample-to-centroid distances over SEEDS."""
    best = np.inf
    for seed in SEEDS:
        model = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(X)
        distance = np.linalg.norm(X - model.cluster_centers_[model.labels_], axis=1).sum()
        best = min(best, distance)
    return best


def main():
    print(f"{'Dataset':<6} {'Thesis':>10} {'Raw':>10} {'Z-score':>10} {'Min-max':>10}")
    for name, loader in (("Iris", load_iris), ("Wine", load_wine)):
        X = loader().data
        raw = best_intra_cluster_distance(X, 3)
        zscore = best_intra_cluster_distance(StandardScaler().fit_transform(X), 3)
        minmax = best_intra_cluster_distance(MinMaxScaler().fit_transform(X), 3)
        print(f"{name:<6} {THESIS_KMEANS[name]:>10.2f} {raw:>10.2f} {zscore:>10.2f} {minmax:>10.2f}")


if __name__ == "__main__":
    main()
