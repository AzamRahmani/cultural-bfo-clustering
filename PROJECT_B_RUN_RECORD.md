# Project B Run Record

Execution record for the full Project B experiment (protocol tag
`project-b-protocol-v1`, code at commit `15cc843`). Result files in
`results/project_b/` are stored byte for byte; their SHA-256 fingerprints are
in the metadata sidecars and are not to be edited.

## Execution

| Part | Rows | Failed | Environment |
|---|---:|---:|---|
| Clustering | 360 | 26 | Seeds 0–2: Windows PC (session 2026-11-08). Seeds 3–29: Linux x86_64 cloud container, Intel Xeon @ 2.30 GHz, Python 3.13.18 (sessions 2026-12-08/09) |
| Anomaly | 540 | 0 | Linux cloud container (as above) |
| Edge | 2 | 0 | Linux cloud container (as above) |

Library versions were identical to `requirements.txt` in both environments
(numpy 2.5.2, scikit-learn 1.9.0, scipy 1.18.0, torch 2.15.0+cpu,
onnxruntime 1.31.1).

## Mixed Environment for Clustering

The clustering run was interrupted on the Windows PC during seed 3 and resumed
from its checkpoint in the Linux container. The checkpoint keeps completed
seeds, so seeds 0–2 come from Windows and seeds 3–29 from Linux. The metadata
sidecar `clustering_results.metadata.json` records only the environment of the
final session; `sessions_started_at_utc` lists every session, the first being
the Windows one. Per-seed results are deterministic given the seed and library
versions, but floating-point differences between platforms (as observed in
Project A, see `README.md`) cannot be excluded for the AE16 rows.

`clustering.log` covers the Linux sessions only; the Windows log for seeds 0–3
remains on the original PC.

## Failures

All 26 clustering failures are BF or CBF on the HAND representation with
`RuntimeError: The initial population contains no valid clustering solution`
(empty-cluster rejection policy). They are retained, and the paired tests use
complete cases only, as fixed in `PROJECT_B_ANALYSIS_PLAN.md`.

## Runtimes

Runtime fields and edge latencies were measured in the Linux container (and,
for clustering seeds 0–2, on the Windows PC). They describe those machines,
not an edge device.

## Verification

- `python test_project_b.py` passes.
- `python analyze_project_b.py` validated all three result files against their
  sidecars and wrote `results/project_b/analysis/`.
