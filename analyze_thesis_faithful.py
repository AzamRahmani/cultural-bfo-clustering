"""Predeclared analysis of TF1 (THESIS_FAITHFUL_PROTOCOL.md Section 9).

python analyze_thesis_faithful.py [--results PATH] [--output-dir DIR]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from analyze_project_b import paired, write_rows
from analyze_prototype_results import describe, holm_adjust
from project_b_runs import metadata_path_for, read_results
from run_thesis_faithful import COLUMNS, DATASETS, DEFAULT_OUTPUT, METHODS, SCALINGS, SEEDS

PRIMARY = ("intra_cluster_distance", "error_rate_percent")
DESCRIBED = PRIMARY + ("squared_distance", "objective_evaluations", "runtime_seconds")

# Thesis Tables 5-3 (intra-cluster distance), 5-4 (standard deviation of it)
# and 5-5 (error rate, %). BFOA in Chapter 5 is BF here.
THESIS_DISTANCE = {
    "iris": {"KMEANS": 97.33, "GA": 96.89, "PSO": 96.65, "BF": 96.41, "CBF": 95.98},
    "wine": {"KMEANS": 16555.7, "GA": 16401.2, "PSO": 16329.6, "BF": 16286.4, "CBF": 16214.8},
    "cancer": {"KMEANS": 2964.4, "GA": 2917.6, "PSO": 2891.3, "BF": 2864.7, "CBF": 2836.2},
}
THESIS_STD = {
    "iris": {"GA": 0.84, "PSO": 0.67, "BF": 0.55, "CBF": 0.31},
    "wine": {"GA": 142.6, "PSO": 118.4, "BF": 101.7, "CBF": 76.2},
    "cancer": {"GA": 38.9, "PSO": 31.6, "BF": 27.4, "CBF": 18.8},
}
THESIS_ERROR = {
    "iris": {"KMEANS": 10.67, "GA": 8.67, "PSO": 7.33, "BF": 6.67, "CBF": 5.33},
    "wine": {"KMEANS": 16.85, "GA": 14.61, "PSO": 13.48, "BF": 12.36, "CBF": 10.67},
    "cancer": {"KMEANS": 5.86, "GA": 4.98, "PSO": 4.39, "BF": 3.95, "CBF": 3.37},
}

DESCRIPTIVE_COLUMNS = (
    "dataset", "scaling", "method", "metric", "successful_runs", "failed_runs", "mean",
    "std_population", "std_sample", "median", "minimum", "maximum", "q1", "q3", "iqr",
    "ci95_lower", "ci95_upper",
)
PAIRED_COLUMNS = (
    "family", "role", "dataset", "scaling", "metric", "method_a", "method_b", "pairs",
    "excluded_seeds", "median_difference_a_minus_b", "a_lower_count", "a_higher_count",
    "tie_count", "wilcoxon_statistic", "p_value", "p_holm", "rank_biserial",
)
THESIS_COLUMNS = (
    "dataset", "method", "measure", "thesis_value", "tf1_value", "difference_tf1_minus_thesis",
)
RANKING_COLUMNS = ("dataset", "scaling", "metric", "rank", "method", "mean")


def load_and_validate(path, require_full=True):
    rows = read_results(path)
    if not rows or tuple(rows[0]) != COLUMNS:
        raise ValueError(f"{path.name}: unexpected columns")
    sidecar = json.loads(metadata_path_for(path).read_text(encoding="utf-8"))
    keys = [(r["dataset"], r["scaling"], r["method"], int(r["seed"])) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path.name}: duplicate runs")
    if require_full:
        if not sidecar.get("full_protocol_design"):
            raise ValueError(f"{path.name}: the sidecar does not mark the full protocol design")
        expected = {(d, s, m, seed) for d in DATASETS for s in SCALINGS for m in METHODS for seed in SEEDS}
        if set(keys) != expected:
            raise ValueError(f"{path.name}: runs differ from the protocol design")
    return rows


def seed_values(rows, metric, **conditions):
    values = {}
    for row in rows:
        if row["run_status"] == "success" and all(row[k] == v for k, v in conditions.items()):
            values[int(row["seed"])] = float(row[metric])
    return values


def failures(rows, **conditions):
    return sum(
        row["run_status"] == "failed" and all(row[k] == v for k, v in conditions.items()) for row in rows
    )


def descriptive(rows):
    out = []
    for dataset in DATASETS:
        for scaling in SCALINGS:
            for method in METHODS:
                for metric in DESCRIBED:
                    values = list(seed_values(rows, metric, dataset=dataset, scaling=scaling, method=method).values())
                    summary = describe(values)
                    out.append({
                        "dataset": dataset, "scaling": scaling, "method": method, "metric": metric,
                        "successful_runs": len(values),
                        "failed_runs": failures(rows, dataset=dataset, scaling=scaling, method=method),
                        "std_sample": float(np.std(values, ddof=1)) if len(values) > 1 else None,
                        **summary,
                    })
    return out


def comparisons():
    plan = []
    for family, role, scaling, others in (
        ("C", "confirmatory", "raw", ("BF",)),
        ("E1", "exploratory", "zscore", ("BF",)),
        ("E2", "exploratory", None, ("KMEANS", "GA", "PSO", "GSA", "BH")),
    ):
        for dataset in DATASETS:
            for current in (SCALINGS if scaling is None else (scaling,)):
                for metric in PRIMARY:
                    for other in others:
                        plan.append((family, role, dataset, current, metric, "CBF", other))
    return plan


def paired_tests(rows):
    out = []
    for family, role, dataset, scaling, metric, a, b in comparisons():
        result = paired(
            seed_values(rows, metric, dataset=dataset, scaling=scaling, method=a),
            seed_values(rows, metric, dataset=dataset, scaling=scaling, method=b),
        )
        out.append({"family": family, "role": role, "dataset": dataset, "scaling": scaling, "metric": metric,
                    "method_a": a, "method_b": b, **result})
    for family in ("C", "E1", "E2"):
        members = [row for row in out if row["family"] == family]
        for row, adjusted in zip(members, holm_adjust([row["p_value"] for row in members])):
            row["p_holm"] = adjusted
    return out


def thesis_comparison(described):
    lookup = {(r["dataset"], r["scaling"], r["method"], r["metric"]): r for r in described}
    out = []

    def add(dataset, method, measure, thesis, value):
        if value is None:
            return
        out.append({"dataset": dataset, "method": method, "measure": measure, "thesis_value": thesis,
                    "tf1_value": value, "difference_tf1_minus_thesis": None if value is None else value - thesis})

    for dataset, table in THESIS_DISTANCE.items():
        for method, thesis in table.items():
            row = lookup.get((dataset, "raw", method, "intra_cluster_distance"), {})
            add(dataset, method, "intra_cluster_distance_minimum", thesis, row.get("minimum"))
            add(dataset, method, "intra_cluster_distance_mean", thesis, row.get("mean"))
    for dataset, table in THESIS_STD.items():
        for method, thesis in table.items():
            row = lookup.get((dataset, "raw", method, "intra_cluster_distance"), {})
            add(dataset, method, "intra_cluster_distance_std_sample", thesis, row.get("std_sample"))
    for dataset, table in THESIS_ERROR.items():
        for method, thesis in table.items():
            row = lookup.get((dataset, "raw", method, "error_rate_percent"), {})
            add(dataset, method, "error_rate_percent_mean", thesis, row.get("mean"))
            add(dataset, method, "error_rate_percent_minimum", thesis, row.get("minimum"))
    return out


def rankings(described):
    out = []
    for dataset in DATASETS:
        for scaling in SCALINGS:
            for metric in PRIMARY:
                rows = [r for r in described if r["dataset"] == dataset and r["scaling"] == scaling
                        and r["metric"] == metric and r["mean"] is not None]
                for rank, row in enumerate(sorted(rows, key=lambda r: r["mean"]), start=1):
                    out.append({"dataset": dataset, "scaling": scaling, "metric": metric, "rank": rank,
                                "method": row["method"], "mean": row["mean"]})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT.parent / "analysis")
    parser.add_argument("--allow-partial", action="store_true", help="for tests only")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        rows = load_and_validate(arguments.results, require_full=not arguments.allow_partial)
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    described = descriptive(rows)
    outputs = {
        "descriptive.csv": (described, DESCRIPTIVE_COLUMNS),
        "paired_tests.csv": (paired_tests(rows), PAIRED_COLUMNS),
        "thesis_comparison.csv": (thesis_comparison(described), THESIS_COLUMNS),
        "rankings.csv": (rankings(described), RANKING_COLUMNS),
    }
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for name, (data, columns) in outputs.items():
        write_rows(data, columns, arguments.output_dir / name, arguments.overwrite)
    print(f"Wrote {', '.join(outputs)} to {arguments.output_dir}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
