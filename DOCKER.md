# Running the Project in Docker

Docker packages Python 3.14.5 and every pinned library into one image, so every
test and experiment runs the same way on any computer. You need Docker Desktop
(Windows, macOS) or Docker Engine (Linux).

## How the Image Is Built

- The image is built from a **committed Git state**, not from your working
  folder: the build copies `.git`, clones it, and checks out `GIT_REF` (default
  `HEAD`). Uncommitted edits never reach the image, so a result produced in a
  container always belongs to a real commit.
- The four benchmark datasets (Iris, Wine, Glass, Breast Cancer) are cached in
  the image during the build, so the tests run without network access.
- The UCI HAR archive is not in Git. Project B reads it from `./data`, which is
  mounted into the container at run time.

## Quick Start

```powershell
docker compose build
docker compose run --rm tests
```

`tests` runs `run_all_tests.py`: the Project A, thesis-faithful and Project B
test suites. Without `data/raw/uci_har_240.zip`, the Project B real-data
checks are skipped and reported as `SKIPPED`.

## Rerunning the Experiments

New results go to `./docker-output` on your computer. The committed results in
`results/` are never overwritten.

| Command | What it does | Time (2-core CPU) |
| --- | --- | --- |
| `docker compose run --rm tf1` | Full TF1 experiment, 1,680 runs | about 15 minutes |
| `docker compose run --rm tf1-analysis` | Predeclared analysis of that new run | under 1 minute |
| `docker compose run --rm project-b` | Full Project B (clustering, anomaly, edge) and its analysis | about 7 to 9 hours |

To analyze the **committed** TF1 results instead of a new run:

```powershell
docker compose run --rm tf1-analysis python analyze_thesis_faithful.py --output-dir /out/committed_analysis
```

Project B needs `data/raw/uci_har_240.zip` (see `PROJECT_B_DATA.md`). Its
runners resume from a checkpoint in `./docker-output/project_b` if they are
interrupted; run the same command again.

## Reproducing a Frozen State

```powershell
docker build --build-arg GIT_REF=project-a-v1 -t cultural-bfo:project-a-v1 .
docker run --rm cultural-bfo:project-a-v1 python test_project.py
```

`run_all_tests.py` exists only from this commit on; for older tags, name the
test file directly as above.

## Without Compose

```powershell
docker build -t cultural-bfo-clustering .
docker run --rm cultural-bfo-clustering
docker run --rm -v "${PWD}/docker-output:/out" cultural-bfo-clustering python run_thesis_faithful.py --output /out/thesis_faithful/tf1_results.csv
```

## Basic Terms

- **Image:** a frozen package of the operating system, Python, the libraries
  and the code.
- **Container:** one running instance of an image; `--rm` deletes it when it
  stops.
- **Volume mount** (`-v host:container`): a folder shared between your computer
  and the container, used here for the HAR data and for new results.
