"""Shared pieces of the thesis-faithful clustering variants.

See THESIS_FAITHFUL_DECISIONS.md. Positions are k x d center matrices in
z-score units (assumption 4); the objective is the squared Euclidean
within-cluster distance in the chosen data space (raw or z-scored); empty
clusters are repaired rather than rejected (assumption 5).
"""

from dataclasses import dataclass, field

import numpy as np

from clustering_evaluation import clustering_error_rate
from clustering_metrics import within_cluster_sum_euclidean_distance

SCALINGS = ("raw", "zscore")


class SearchSpace:
    """Maps z-unit positions to centers in the data space and evaluates them."""

    def __init__(self, X, num_clusters, scaling):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")
        if scaling not in SCALINGS:
            raise ValueError(f"scaling must be one of {SCALINGS}.")
        if not 2 <= num_clusters <= X.shape[0]:
            raise ValueError("num_clusters must be between 2 and the number of samples.")

        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1.0
        self.scaling = scaling
        self.num_clusters = num_clusters
        self.X = X if scaling == "raw" else (X - self.mean) / self.std
        z = (X - self.mean) / self.std
        self.lower = z.min(axis=0)
        self.upper = z.max(axis=0)
        self.shape = (num_clusters, X.shape[1])
        self.evaluations = 0
        self.repairs = 0

    def to_data_space(self, position):
        if self.scaling == "raw":
            return self.mean + self.std * position
        return position

    def to_search_space(self, centers):
        if self.scaling == "raw":
            return (centers - self.mean) / self.std
        return centers

    def random_position(self, rng):
        return rng.uniform(self.lower, self.upper, size=self.shape)

    def assign(self, centers):
        distances = np.sum((self.X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        return np.argmin(distances, axis=1), distances

    def repair(self, position):
        """Move each empty cluster's center to the worst-served sample."""
        centers = self.to_data_space(np.array(position, dtype=float))
        labels, distances = self.assign(centers)
        repaired = False
        for _ in range(self.num_clusters):
            empty = np.setdiff1d(np.arange(self.num_clusters), labels)
            if empty.size == 0:
                break
            repaired = True
            own = distances[np.arange(len(labels)), labels]
            order = np.argsort(own)[::-1]
            for cluster, sample in zip(empty, order):
                centers[cluster] = self.X[sample]
            labels, distances = self.assign(centers)
        if repaired:
            self.repairs += 1
        if np.unique(labels).size < self.num_clusters:
            raise RuntimeError("Repair could not produce a solution without empty clusters.")
        return self.to_search_space(centers), centers, labels

    def evaluate(self, position):
        """Return (repaired position, squared-distance objective, labels)."""
        self.evaluations += 1
        position = np.clip(position, self.lower, self.upper)
        position, centers, labels = self.repair(position)
        objective = float(np.sum((self.X - centers[labels]) ** 2))
        return position, objective, labels


@dataclass
class ThesisRunResult:
    algorithm: str
    scaling: str
    seed: int
    objective: float
    position: np.ndarray
    centers: np.ndarray
    labels: np.ndarray
    evaluations: int
    repairs: int
    history: list = field(default_factory=list)

    def summary(self, X_data_space=None, y_true=None):
        """Objective, ordinary Euclidean D and, given labels, the error rate."""
        row = {
            "algorithm": self.algorithm,
            "scaling": self.scaling,
            "seed": self.seed,
            "squared_distance": self.objective,
            "evaluations": self.evaluations,
            "repairs": self.repairs,
        }
        if X_data_space is not None:
            row["intra_cluster_distance"] = within_cluster_sum_euclidean_distance(
                X_data_space, self.labels, self.centers
            )
        if y_true is not None:
            row["error_rate_percent"] = clustering_error_rate(y_true, self.labels)["error_rate_percent"]
        return row


class BestTracker:
    """Keeps the best evaluated position and a per-iteration history."""

    def __init__(self):
        self.objective = np.inf
        self.position = None
        self.labels = None
        self.history = []

    def offer(self, position, objective, labels):
        if objective < self.objective:
            self.objective = objective
            self.position = np.array(position, copy=True)
            self.labels = np.array(labels, copy=True)

    def record(self):
        self.history.append(self.objective)

    def result(self, algorithm, space, seed):
        return ThesisRunResult(
            algorithm=algorithm,
            scaling=space.scaling,
            seed=seed,
            objective=self.objective,
            position=self.position,
            centers=space.to_data_space(self.position),
            labels=self.labels,
            evaluations=space.evaluations,
            repairs=space.repairs,
            history=self.history,
        )
