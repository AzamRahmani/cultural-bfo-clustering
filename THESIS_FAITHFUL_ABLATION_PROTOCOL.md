# Ablation TF2: Protocol

Fixed before any TF2 run.

## Question

TF1 showed that Cultural BF (CBF) beats BF. CBF adds three things at once: cultural knowledge
(normative ranges and the best solution), a mutation that is kept only when it improves the
objective, and a split-and-merge move. TF1 cannot tell which of them brings the improvement.

## Variants

All use `bf_thesis.run_bf_thesis` with unchanged defaults, apart from the switch named here.

| Variant | Belief-guided mutation | Split-and-merge | Meaning |
|---|---|---|---|
| BF | no | no | plain bacterial foraging |
| BLIND | same mutation, no knowledge | no | control: ranges are the full data ranges, the exemplar is a random bacterium |
| CULTURE | yes | no | cultural knowledge only |
| RESTRUCTURE | no | yes | split-and-merge only |
| CBF | yes | yes | the full method (identical to TF1) |

BLIND mutates as often, and keeps a mutation under the same rule, as CULTURE. The only difference
is where the information comes from, so CULTURE against BLIND isolates the knowledge itself.

## Design

Iris, Wine, Glass, Cancer; raw and z-scored features; seeds 0-29; 4 x 2 x 5 x 30 = 1,200 runs.

## Analysis

Primary measure: intra-cluster distance D. Paired two-sided Wilcoxon tests over seeds, Holm
correction within each comparison over the 8 dataset-scaling cells, alpha 0.05:

1. CULTURE against BLIND (does the knowledge matter?)
2. CULTURE against BF
3. RESTRUCTURE against BF
4. CBF against CULTURE (does split-and-merge add anything?)

Error rate and evaluation counts are reported descriptively. BF and CBF must reproduce TF1 exactly.
