"""Run the thesis-faithful experiment TF1 (THESIS_FAITHFUL_PROTOCOL.md).

python run_thesis_faithful.py            # full design, protocol output path
python run_thesis_faithful.py --datasets iris --seeds 0 1 --output out.csv --allow-dirty-tree
"""

import argparse
import hashlib
import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from baselines_thesis import run_bh, run_ga, run_gsa, run_pso
from bf_thesis import run_bf_thesis, run_cbf_thesis
from clustering_evaluation import clustering_error_rate
from clustering_metrics import within_cluster_sum_euclidean_distance
from project_b_runs import (
    Checkpoint,
    CheckpointMismatch,
    _git,
    checkpoint_path_for,
    cpu_name,
    describe_failure,
    git_tree_is_clean,
    run_command,
    utc_timestamp,
    write_results,
)

REPOSITORY_ROOT = Path(__file__).resolve().parent
PROTOCOL_FILE = REPOSITORY_ROOT / "THESIS_FAITHFUL_PROTOCOL.md"
RESULTS_DIR = REPOSITORY_ROOT / "results" / "thesis_faithful"
DEFAULT_OUTPUT = RESULTS_DIR / "tf1_results.csv"

DATASETS = ("iris", "wine", "glass", "cancer")
NUM_CLUSTERS = {"iris": 3, "wine": 3, "glass": 6, "cancer": 2}
SCALINGS = ("raw", "zscore")
METHODS = ("KMEANS", "GA", "PSO", "BF", "GSA", "BH", "CBF")
SEEDS = tuple(range(30))
RUNNERS = {"GA": run_ga, "PSO": run_pso, "BF": run_bf_thesis, "GSA": run_gsa, "BH": run_bh, "CBF": run_cbf_thesis}

COLUMNS = (
    "dataset", "scaling", "method", "seed", "run_status", "failure_description",
    "squared_distance", "intra_cluster_distance", "error_rate_percent",
    "objective_evaluations", "repairs", "runtime_seconds",
)


def load_dataset(name):
    from data_loader import load_standardized_dataset

    X, y, _, _, _ = load_standardized_dataset(name)
    return np.asarray(X, dtype=float), np.asarray(y)


def in_data_space(X, scaling):
    if scaling == "raw":
        return X
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return (X - X.mean(axis=0)) / std


def run_one(X, y, dataset, scaling, method, seed):
    k = NUM_CLUSTERS[dataset]
    Xs = in_data_space(X, scaling)
    row = {column: None for column in COLUMNS}
    row.update(dataset=dataset, scaling=scaling, method=method, seed=seed)
    started = time.perf_counter()
    try:
        if method == "KMEANS":
            model = KMeans(n_clusters=k, init="k-means++", n_init=1, random_state=seed).fit(Xs)
            labels, centers = model.labels_, model.cluster_centers_
            squared = float(np.sum((Xs - centers[labels]) ** 2))
            evaluations, repairs = int(model.n_iter_), 0
        else:
            result = RUNNERS[method](X, k, scaling, seed)
            labels, centers = result.labels, result.centers
            squared, evaluations, repairs = result.objective, result.evaluations, result.repairs
        row.update(
            run_status="success",
            squared_distance=float(squared),
            intra_cluster_distance=float(within_cluster_sum_euclidean_distance(Xs, labels, centers)),
            error_rate_percent=float(clustering_error_rate(y, labels)["error_rate_percent"]),
            objective_evaluations=int(evaluations),
            repairs=int(repairs),
        )
    except Exception as error:  # Failure policy: record and keep (protocol Section 10).
        row.update(run_status="failed", failure_description=describe_failure(error))
    row["runtime_seconds"] = time.perf_counter() - started
    return row


def run_experiment(datasets, scalings, methods, seeds, log=print, checkpoint=None, loader=load_dataset):
    rows = []
    for dataset in datasets:
        X, y = loader(dataset)
        for scaling in scalings:
            for seed in seeds:
                unit = (dataset, scaling, seed)
                resumed = checkpoint.completed(unit) if checkpoint is not None else None
                if resumed is not None:
                    rows.extend(resumed)
                    continue
                unit_rows = [run_one(X, y, dataset, scaling, method, seed) for method in methods]
                for row in unit_rows:
                    detail = "" if row["run_status"] == "success" else f": {row['failure_description']}"
                    log(f"{row['run_status'].upper()} {dataset} {scaling} seed={seed} {row['method']}{detail}")
                if checkpoint is not None:
                    checkpoint.record(unit, unit_rows)
                rows.extend(unit_rows)
    return rows


def environment_metadata():
    import scipy
    import sklearn

    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "protocol_file": PROTOCOL_FILE.name,
        "protocol_sha256": hashlib.sha256(PROTOCOL_FILE.read_bytes()).hexdigest(),
        "operating_system": platform.platform(),
        "cpu": cpu_name(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "sklearn_version": sklearn.__version__,
        "scipy_version": scipy.__version__,
    }


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--scalings", nargs="+", choices=SCALINGS, default=SCALINGS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-dirty-tree", action="store_true")
    arguments = parser.parse_args(argv)
    for name in ("datasets", "scalings", "methods", "seeds"):
        values = getattr(arguments, name)
        if len(set(values)) != len(values):
            parser.error(f"{name} must not contain duplicates")
    arguments.full_design = (
        tuple(arguments.datasets) == DATASETS and tuple(arguments.scalings) == SCALINGS
        and tuple(arguments.methods) == METHODS and tuple(arguments.seeds) == SEEDS
    )
    if not arguments.full_design and arguments.output.resolve() == DEFAULT_OUTPUT.resolve():
        parser.error("a partial design must not write to the protocol output path")
    if arguments.full_design and arguments.allow_dirty_tree:
        parser.error("the full design must run on a clean tree")
    return arguments


def main(argv=None, loader=load_dataset):
    argv = list(sys.argv[1:] if argv is None else argv)
    arguments = parse_arguments(argv)
    tree_clean = git_tree_is_clean()
    if not tree_clean and not arguments.allow_dirty_tree:
        print("ERROR: Tracked files have uncommitted changes. Commit them first.", file=sys.stderr)
        return 1

    metadata = environment_metadata()
    header = {
        "experiment": "TF1",
        "git_commit": metadata["git_commit"],
        "git_tree_clean": tree_clean,
        "datasets": list(arguments.datasets),
        "scalings": list(arguments.scalings),
        "methods": list(arguments.methods),
        "seeds": list(arguments.seeds),
    }
    try:
        checkpoint = Checkpoint(checkpoint_path_for(arguments.output), header)
    except CheckpointMismatch as error:
        print(f"ERROR: {error}; delete it only if its runs are not needed.", file=sys.stderr)
        return 1

    started = utc_timestamp()
    rows = run_experiment(
        arguments.datasets, arguments.scalings, arguments.methods, arguments.seeds,
        log=lambda message: print(message, flush=True), checkpoint=checkpoint, loader=loader,
    )
    metadata.update(
        experiment="TF1",
        full_protocol_design=arguments.full_design,
        git_tree_clean=tree_clean,
        allow_dirty_tree=arguments.allow_dirty_tree,
        command=run_command(Path(__file__).name, argv),
        sessions_started_at_utc=checkpoint.sessions,
        started_at_utc=started,
        completed_at_utc=utc_timestamp(),
        datasets=list(arguments.datasets),
        scalings=list(arguments.scalings),
        methods=list(arguments.methods),
        seeds=list(arguments.seeds),
    )
    summary = write_results(rows, COLUMNS, arguments.output, metadata, arguments.overwrite)
    checkpoint.remove()
    print(f"Wrote {summary['row_count']} rows ({summary['failed_row_count']} failed) to {arguments.output}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
