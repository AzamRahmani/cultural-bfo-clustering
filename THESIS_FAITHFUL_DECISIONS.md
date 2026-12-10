# Thesis-Faithful Implementation: Decisions and Assumptions

This document fixes how the thesis-faithful variants are built, before any of
them is run. It follows `THESIS_DIRECT_READING.md`. The Project A prototypes
(`bf_reusable.py`, `cbf_reusable.py`), their regression references, and all
committed results stay unchanged; the thesis-faithful code lives in separate
modules.

## 1. Decisions Taken by the Author (2026-12-10)

| Question | Decision |
|---|---|
| Feature scaling | Both, reported side by side: raw features (match the numbers of Table 5-3) and z-scored features (match the method stated in Section 5-3) |
| Optimization objective | Squared Euclidean within-cluster distance, as in the prototype. Ordinary Euclidean intra-cluster distance D (Section 5-2-1) is reported as an evaluation metric |
| Comparison methods | Both sets: Chapter 5 (GA, PSO, BFOA) and Chapter 6 (GSA, BF, BH), plus K-Means. BFOA and BF are the same algorithm |
| Parameters the thesis does not give | Standard BFOA values from Passino (2002), documented as assumptions |

## 2. Values from the Thesis (Table 5-1)

Population size S = 10, MaxIter = 100, reproduction interval Nre = 30,
replacement probability Pr = 0.60, split probability Ps = 0.10, merge
probability Pm = 0.10, maximum clusters Kmax = 10, acceptance ratio Pac = 0.20.

## 3. Assumed Values (Passino 2002)

Swim length Ns = 4, step size C = 0.1, elimination-dispersal probability
Ped = 0.25, Jcc coefficients dₐ = 0.1, wₐ = 0.2, hᵣ = 0.1, wᵣ = 10.

## 4. Assumptions Required to Build a Runnable Algorithm

Each item below is not determined by the thesis. It is chosen to be simple
and standard and may change if better evidence appears.

1. **Encoding.** A bacterium (and every baseline individual) is a k × d matrix
   of cluster centers, as in the prototype. The thesis wording "cluster
   assignments or cluster-related information" does not fix the encoding.
2. **Fixed k.** k equals the number of classes (Iris 3, Wine 3, Glass 6,
   Cancer 2), because the error rate and Table 5-3 compare against that
   count. Kmax = 10 is therefore not used.
3. **Split and merge under fixed k.** A split adds a cluster and a merge
   removes one, so with fixed k they are applied together as one
   k-preserving restructuring move: merge the two closest centers, then split
   the cluster with the largest squared error along its widest feature. The
   move is applied with probability Ps = 0.10. Pm is not used separately.
4. **Search space.** All algorithms move in z-score units, so step size,
   velocities and other constants do not depend on feature ranges. A
   position is mapped into the chosen data space (raw or z-scored) before
   the objective is computed. With z-scored data this mapping is the
   identity.
5. **Repair instead of rejection.** A candidate whose nearest-center
   assignment leaves a cluster empty is repaired: each empty center is moved
   to the sample farthest from its currently assigned center. Section 4-4
   names repair as part of the method; the prototype's rejection policy is
   not used here.
6. **BF schedule.** Table 5-1 gives one iteration budget and a reproduction
   interval. Each of the 100 iterations is one chemotactic step for every
   bacterium (tumble, then up to Ns swims while the objective improves).
   Reproduction happens after iterations 30, 60 and 90, followed by
   elimination-dispersal of each bacterium with probability Ped.
7. **Health and Jcc.** Health is the sum of J + Jcc over the chemotactic
   steps since the last reproduction (Section 4-2-1: "the interaction term
   is added to the objective function when the health of a bacterium is
   evaluated"). Jcc is computed on flattened z-unit positions. Movement
   decisions use J + Jcc; the retained best solution uses J alone.
8. **Cultural Algorithm.** Acceptance is static: the best ⌈Pac × S⌉ = 2
   bacteria update the belief space every iteration (Section 4-3-3 names the
   static form; Equation 4-2 is not given). Situational knowledge is the best
   solution found. Normative knowledge is the per-coordinate interval of
   the accepted bacteria.
9. **Influence.** After each chemotactic iteration, every bacterium receives
   a replacement mutation with probability Pr: one center is redrawn
   uniformly from its normative interval. Gene transfer copies one center
   from the situational exemplar into the mutated candidate with
   probability 0.5. A mutated candidate replaces the bacterium only if it
   has a lower objective ("superior bacteria are selected").
10. **Baseline settings.** GA, PSO, GSA and BH use S = 10 and 100 iterations
    like the proposed method:
    - GA: tournament selection (size 2), arithmetic crossover with
      probability 0.8, Gaussian mutation per coordinate with probability 0.1
      and standard deviation 0.1, one elite.
    - PSO: inertia 0.7298, c₁ = c₂ = 1.49618 (Clerc and Kennedy 2002).
    - GSA: G₀ = 100, α = 20, Kbest falling linearly from S to 1 (Rashedi et
      al. 2009).
    - BH: stars move toward the black hole; a star inside the event horizon
      R = f_BH / Σ fᵢ is re-initialized (Hatamlou 2013).
11. **Initialization.** Every algorithm initializes positions uniformly
    within the per-feature range of the data, in z-score units.
12. **Bounds.** Every evaluated position is clipped to the per-feature data
    range before repair, for all algorithms.
13. **Evaluation budget.** Iterations are equal across algorithms. BF and CBF
    use more objective evaluations per iteration because of swimming; every
    run records its evaluation count so this can be reported.

## 5. Out of Scope for This Step

Running the comparison experiment. As in Project A and Project B, a protocol
with seeds, run counts and analysis will be fixed before any run.
