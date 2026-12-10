"""Tests for the thesis-faithful variants (python test_thesis_faithful.py).

Uses scikit-learn's bundled Iris and Wine data; no network access needed.
"""

import numpy as np
from sklearn.datasets import load_iris, load_wine

from baselines_thesis import run_bh, run_ga, run_gsa, run_pso
from bf_thesis import (
    PASSINO_PARAMETERS,
    THESIS_PARAMETERS,
    align_to,
    run_bf_thesis,
    run_cbf_thesis,
)
from check_thesis_scaling import best_intra_cluster_distance
from clustering_metrics import within_cluster_sum_euclidean_distance
from thesis_common import SearchSpace

IRIS = load_iris()
ALGORITHMS = {
    "BF": run_bf_thesis,
    "CBF": run_cbf_thesis,
    "GA": run_ga,
    "PSO": run_pso,
    "GSA": run_gsa,
    "BH": run_bh,
}


def data_space(X, scaling):
    return X if scaling == "raw" else (X - X.mean(axis=0)) / X.std(axis=0)


def test_thesis_parameters_match_table_5_1():
    assert THESIS_PARAMETERS == {
        "population_size": 10,
        "max_iterations": 100,
        "reproduction_interval": 30,
        "replacement_probability": 0.60,
        "split_probability": 0.10,
        "merge_probability": 0.10,
        "acceptance_ratio": 0.20,
    }
    assert PASSINO_PARAMETERS["swim_length"] == 4
    assert PASSINO_PARAMETERS["elimination_probability"] == 0.25


def test_search_space_round_trip_and_identity():
    X = IRIS.data
    raw = SearchSpace(X, 3, "raw")
    centers = X[[0, 50, 100]]
    assert np.allclose(raw.to_data_space(raw.to_search_space(centers)), centers)
    zscore = SearchSpace(X, 3, "zscore")
    position = np.ones((3, 4))
    assert np.array_equal(zscore.to_data_space(position), position)
    assert np.allclose(zscore.X, data_space(X, "zscore"))


def test_repair_removes_empty_clusters():
    X = IRIS.data
    space = SearchSpace(X, 3, "raw")
    collapsed = np.repeat(space.to_search_space(X[[0]]), 3, axis=0)
    _, objective, labels = space.evaluate(collapsed)
    assert np.unique(labels).size == 3
    assert space.repairs == 1
    assert np.isfinite(objective)


def test_every_algorithm_is_seed_deterministic_and_consistent():
    X, y = IRIS.data, IRIS.target
    for name, run in ALGORITHMS.items():
        for scaling in ("raw", "zscore"):
            first = run(X, 3, scaling, 7)
            second = run(X, 3, scaling, 7)
            assert first.objective == second.objective, name
            assert np.array_equal(first.labels, second.labels), name
            assert first.algorithm == name
            assert np.unique(first.labels).size == 3, name
            assert len(first.history) == 100, name
            assert all(a >= b for a, b in zip(first.history, first.history[1:])), name

            Xs = data_space(X, scaling)
            recomputed = np.sum((Xs - first.centers[first.labels]) ** 2)
            assert np.isclose(first.objective, recomputed), name
            nearest = np.argmin(((Xs[:, None, :] - first.centers[None]) ** 2).sum(axis=2), axis=1)
            assert np.array_equal(nearest, first.labels), name

            row = first.summary(Xs, y)
            assert np.isclose(
                row["intra_cluster_distance"],
                within_cluster_sum_euclidean_distance(Xs, first.labels, first.centers),
            )
            assert 0.0 <= row["error_rate_percent"] <= 100.0


def test_bf_schedule_and_culture_counters():
    X = IRIS.data
    bf = run_bf_thesis(X, 3, "zscore", 1)
    assert bf.counters["reproductions"] == 3  # after iterations 30, 60 and 90
    cbf = run_cbf_thesis(X, 3, "zscore", 1)
    assert cbf.counters["belief_updates"] == 100
    assert cbf.counters["influence_accepted"] > 0
    assert bf.evaluations > 100 * 10


def test_align_to_reorders_centers():
    reference = np.array([[0.0, 0.0], [5.0, 5.0], [9.0, 0.0]])
    shuffled = reference[[2, 0, 1]] + 0.01
    assert np.allclose(align_to(reference, shuffled), reference + 0.01)


def test_thesis_kmeans_values_need_raw_data():
    wine = load_wine().data
    assert abs(best_intra_cluster_distance(wine, 3) - 16555.7) < 0.1
    assert best_intra_cluster_distance(data_space(wine, "zscore"), 3) < 1000


def test_runner_rows_are_complete_and_numeric():
    from run_thesis_faithful import COLUMNS, METHODS, run_experiment

    loader = lambda name: (IRIS.data, IRIS.target)
    rows = run_experiment(["iris"], ["raw"], METHODS, [0], log=lambda message: None, loader=loader)
    assert [row["method"] for row in rows] == list(METHODS)
    for row in rows:
        assert set(row) == set(COLUMNS)
        assert row["run_status"] == "success", row
        for column in ("squared_distance", "intra_cluster_distance", "error_rate_percent", "runtime_seconds"):
            assert type(row[column]) is float, (column, type(row[column]))
        for column in ("objective_evaluations", "repairs"):
            assert type(row[column]) is int, column


def test_analysis_plan_has_96_comparisons():
    from analyze_thesis_faithful import comparisons

    plan = comparisons()
    assert len(plan) == 96
    assert sum(entry[0] == "C" for entry in plan) == 8
    assert all(entry[5] == "CBF" for entry in plan)


if __name__ == "__main__":
    for test in [value for key, value in list(globals().items()) if key.startswith("test_")]:
        test()
    print("Thesis-faithful tests passed.")
