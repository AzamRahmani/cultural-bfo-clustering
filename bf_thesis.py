"""Thesis-faithful BF (BFOA) and Cultural BF clustering.

Built to THESIS_FAITHFUL_DECISIONS.md. Thesis values from Table 5-1, missing
values from Passino (2002), every other choice documented there as an
assumption. The Project A prototypes in bf_reusable.py and cbf_reusable.py
are not changed by this module.
"""

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from bacterial_interaction import bacterial_interaction
from thesis_common import BestTracker, SearchSpace

THESIS_PARAMETERS = {
    "population_size": 10,
    "max_iterations": 100,
    "reproduction_interval": 30,
    "replacement_probability": 0.60,
    "split_probability": 0.10,
    "merge_probability": 0.10,
    "acceptance_ratio": 0.20,
}

PASSINO_PARAMETERS = {
    "swim_length": 4,
    "step_size": 0.1,
    "elimination_probability": 0.25,
    "attraction_depth": 0.1,
    "attraction_width": 0.2,
    "repulsion_height": 0.1,
    "repulsion_width": 10.0,
}

TRANSFER_PROBABILITY = 0.5


def _jcc(position, population, params):
    return bacterial_interaction(
        position.ravel(),
        population.reshape(len(population), -1),
        params["attraction_depth"],
        params["attraction_width"],
        params["repulsion_height"],
        params["repulsion_width"],
    )


def align_to(reference, position):
    """Reorder the centers of position to best match those of reference."""
    cost = np.sum((reference[:, None, :] - position[None, :, :]) ** 2, axis=2)
    _, columns = linear_sum_assignment(cost)
    return position[columns]


class BeliefSpace:
    """Situational exemplar and normative per-coordinate intervals."""

    def __init__(self, acceptance_ratio, population_size):
        self.accepted_count = max(1, math.ceil(acceptance_ratio * population_size))
        self.exemplar = None
        self.lower = None
        self.upper = None
        self.updates = 0

    def update(self, positions, objectives, exemplar):
        self.exemplar = np.array(exemplar, copy=True)
        best = np.argsort(objectives)[: self.accepted_count]
        aligned = np.stack([align_to(self.exemplar, positions[i]) for i in best])
        self.lower = aligned.min(axis=0)
        self.upper = aligned.max(axis=0)
        self.updates += 1


def _restructure(space, position, rng):
    """Merge the two closest centers, then split the worst cluster (k-preserving)."""
    centers = space.to_data_space(np.array(position, copy=True))
    k = len(centers)
    gaps = np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    gaps[np.diag_indices(k)] = np.inf
    a, b = np.unravel_index(np.argmin(gaps), gaps.shape)
    centers[a] = (centers[a] + centers[b]) / 2.0

    remaining = [i for i in range(k) if i != b]
    labels, _ = space.assign(centers[remaining])
    errors = [np.sum((space.X[labels == j] - centers[remaining][j]) ** 2) for j in range(len(remaining))]
    worst = remaining[int(np.argmax(errors))]
    members = space.X[labels == remaining.index(worst)]
    if len(members) < 2:
        return space.to_search_space(centers)
    spread = members.std(axis=0)
    feature = int(np.argmax(spread))
    offset = np.zeros(centers.shape[1])
    offset[feature] = spread[feature]
    centers[b] = centers[worst] + offset
    centers[worst] = centers[worst] - offset
    return space.to_search_space(centers)


def run_bf_thesis(X, num_clusters, scaling, seed, culture=False, **overrides):
    """Run thesis-faithful BFOA (culture=False) or Cultural BF (culture=True)."""
    params = {**THESIS_PARAMETERS, **PASSINO_PARAMETERS, **overrides}
    rng = np.random.default_rng(seed)
    space = SearchSpace(X, num_clusters, scaling)
    best = BestTracker()
    size = params["population_size"]

    positions = np.empty((size,) + space.shape)
    objectives = np.empty(size)
    for i in range(size):
        positions[i], objectives[i], labels = space.evaluate(space.random_position(rng))
        best.offer(positions[i], objectives[i], labels)

    health = np.zeros(size)
    belief = BeliefSpace(params["acceptance_ratio"], size) if culture else None
    counters = {"reproductions": 0, "dispersals": 0, "influence_accepted": 0, "restructure_accepted": 0}

    for iteration in range(1, params["max_iterations"] + 1):
        for i in range(size):
            last = objectives[i] + _jcc(positions[i], positions, params)
            direction = rng.normal(size=space.shape)
            direction /= np.linalg.norm(direction)
            for swim in range(params["swim_length"] + 1):
                moved, objective, labels = space.evaluate(positions[i] + params["step_size"] * direction)
                best.offer(moved, objective, labels)
                total = objective + _jcc(moved, positions, params)
                improved = total < last
                if swim == 0 or improved:
                    positions[i], objectives[i] = moved, objective
                if not improved:
                    break
                last = total
            health[i] += objectives[i] + _jcc(positions[i], positions, params)

        if culture:
            belief.update(positions, objectives, best.position)
            for i in range(size):
                if rng.random() < params["replacement_probability"]:
                    candidate = align_to(belief.exemplar, positions[i])
                    j = rng.integers(space.shape[0])
                    candidate[j] = rng.uniform(belief.lower[j], belief.upper[j])
                    if rng.random() < TRANSFER_PROBABILITY:
                        j = rng.integers(space.shape[0])
                        candidate[j] = belief.exemplar[j]
                    moved, objective, labels = space.evaluate(candidate)
                    best.offer(moved, objective, labels)
                    if objective < objectives[i]:
                        positions[i], objectives[i] = moved, objective
                        counters["influence_accepted"] += 1
                if rng.random() < params["split_probability"]:
                    moved, objective, labels = space.evaluate(_restructure(space, positions[i], rng))
                    best.offer(moved, objective, labels)
                    if objective < objectives[i]:
                        positions[i], objectives[i] = moved, objective
                        counters["restructure_accepted"] += 1

        if iteration % params["reproduction_interval"] == 0 and iteration < params["max_iterations"]:
            order = np.argsort(health, kind="stable")
            survivors = order[: size // 2]
            positions = np.concatenate([positions[survivors], positions[survivors]])
            objectives = np.concatenate([objectives[survivors], objectives[survivors]])
            health = np.zeros(size)
            counters["reproductions"] += 1
            for i in range(size):
                if rng.random() < params["elimination_probability"]:
                    positions[i], objectives[i], labels = space.evaluate(space.random_position(rng))
                    best.offer(positions[i], objectives[i], labels)
                    counters["dispersals"] += 1

        best.record()

    result = best.result("CBF" if culture else "BF", space, seed)
    result.counters = counters
    if culture:
        result.counters["belief_updates"] = belief.updates
    return result


def run_cbf_thesis(X, num_clusters, scaling, seed, **overrides):
    return run_bf_thesis(X, num_clusters, scaling, seed, culture=True, **overrides)
