"""Comparison metaheuristics for the thesis-faithful experiment.

Chapter 5 set: GA, PSO (BFOA is bf_thesis.run_bf_thesis). Chapter 6 set: GSA,
BH (BF is the same BFOA). Settings follow THESIS_FAITHFUL_DECISIONS.md
assumption 10; all share the encoding, objective, repair and S = 10,
100 iterations of the proposed method.
"""

import numpy as np

from thesis_common import BestTracker, SearchSpace

POPULATION_SIZE = 10
MAX_ITERATIONS = 100


def _start(X, num_clusters, scaling, seed, size):
    rng = np.random.default_rng(seed)
    space = SearchSpace(X, num_clusters, scaling)
    best = BestTracker()
    positions = np.empty((size,) + space.shape)
    objectives = np.empty(size)
    for i in range(size):
        positions[i], objectives[i], labels = space.evaluate(space.random_position(rng))
        best.offer(positions[i], objectives[i], labels)
    return rng, space, best, positions, objectives


def _clip(space, position):
    return np.clip(position, space.lower, space.upper)


def run_ga(X, num_clusters, scaling, seed, population_size=POPULATION_SIZE, max_iterations=MAX_ITERATIONS,
           crossover_probability=0.8, mutation_probability=0.1, mutation_scale=0.1):
    """Real-coded GA: tournament of 2, arithmetic crossover, Gaussian mutation, one elite."""
    rng, space, best, positions, objectives = _start(X, num_clusters, scaling, seed, population_size)

    def tournament():
        a, b = rng.integers(population_size, size=2)
        return positions[a] if objectives[a] <= objectives[b] else positions[b]

    for _ in range(max_iterations):
        elite = int(np.argmin(objectives))
        children = [positions[elite].copy()]
        child_objectives = [objectives[elite]]
        while len(children) < population_size:
            first, second = tournament(), tournament()
            if rng.random() < crossover_probability:
                weight = rng.random()
                child = weight * first + (1.0 - weight) * second
            else:
                child = first.copy()
            mask = rng.random(space.shape) < mutation_probability
            child = _clip(space, child + mask * rng.normal(0.0, mutation_scale, space.shape))
            child, objective, labels = space.evaluate(child)
            best.offer(child, objective, labels)
            children.append(child)
            child_objectives.append(objective)
        positions, objectives = np.stack(children), np.array(child_objectives)
        best.record()
    return best.result("GA", space, seed)


def run_pso(X, num_clusters, scaling, seed, population_size=POPULATION_SIZE, max_iterations=MAX_ITERATIONS,
            inertia=0.7298, cognitive=1.49618, social=1.49618):
    """Global-best PSO with constriction-equivalent coefficients."""
    rng, space, best, positions, objectives = _start(X, num_clusters, scaling, seed, population_size)
    velocities = np.zeros_like(positions)
    personal, personal_objectives = positions.copy(), objectives.copy()

    for _ in range(max_iterations):
        leader = personal[int(np.argmin(personal_objectives))]
        for i in range(population_size):
            r1, r2 = rng.random(space.shape), rng.random(space.shape)
            velocities[i] = (inertia * velocities[i] + cognitive * r1 * (personal[i] - positions[i])
                             + social * r2 * (leader - positions[i]))
            positions[i], objectives[i], labels = space.evaluate(_clip(space, positions[i] + velocities[i]))
            best.offer(positions[i], objectives[i], labels)
            if objectives[i] < personal_objectives[i]:
                personal[i], personal_objectives[i] = positions[i].copy(), objectives[i]
        best.record()
    return best.result("PSO", space, seed)


def run_gsa(X, num_clusters, scaling, seed, population_size=POPULATION_SIZE, max_iterations=MAX_ITERATIONS,
            initial_gravity=100.0, decay=20.0):
    """Gravitational Search Algorithm (Rashedi et al. 2009), minimization."""
    rng, space, best, positions, objectives = _start(X, num_clusters, scaling, seed, population_size)
    velocities = np.zeros_like(positions)
    flat = lambda p: p.reshape(population_size, -1)

    for t in range(max_iterations):
        gravity = initial_gravity * np.exp(-decay * t / max_iterations)
        worst, leader = objectives.max(), objectives.min()
        if worst == leader:
            masses = np.ones(population_size)
        else:
            masses = (objectives - worst) / (leader - worst)
        masses = masses / masses.sum()
        kbest = max(1, round(population_size - (population_size - 1) * t / max_iterations))
        heavy = np.argsort(objectives)[:kbest]
        current = flat(positions)
        for i in range(population_size):
            acceleration = np.zeros(current.shape[1])
            for j in heavy:
                if j == i:
                    continue
                gap = current[j] - current[i]
                distance = np.linalg.norm(gap)
                acceleration += rng.random() * gravity * masses[j] * gap / (distance + 1e-12)
            velocities[i] = rng.random(space.shape) * velocities[i] + acceleration.reshape(space.shape)
        for i in range(population_size):
            positions[i], objectives[i], labels = space.evaluate(_clip(space, positions[i] + velocities[i]))
            best.offer(positions[i], objectives[i], labels)
        best.record()
    return best.result("GSA", space, seed)


def run_bh(X, num_clusters, scaling, seed, population_size=POPULATION_SIZE, max_iterations=MAX_ITERATIONS):
    """Black Hole algorithm for clustering (Hatamlou 2013)."""
    rng, space, best, positions, objectives = _start(X, num_clusters, scaling, seed, population_size)
    hole = int(np.argmin(objectives))
    restarts = 0

    for _ in range(max_iterations):
        for i in range(population_size):
            if i == hole:
                continue
            step = rng.random(space.shape) * (positions[hole] - positions[i])
            positions[i], objectives[i], labels = space.evaluate(_clip(space, positions[i] + step))
            best.offer(positions[i], objectives[i], labels)
            if objectives[i] < objectives[hole]:
                hole = i
        radius = objectives[hole] / objectives.sum()
        for i in range(population_size):
            if i != hole and np.linalg.norm(positions[i] - positions[hole]) < radius:
                positions[i], objectives[i], labels = space.evaluate(space.random_position(rng))
                best.offer(positions[i], objectives[i], labels)
                restarts += 1
        best.record()
    result = best.result("BH", space, seed)
    result.counters = {"restarts": restarts}
    return result
