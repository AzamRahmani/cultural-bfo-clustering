"""Run every test suite of the repository and report one combined result.

python run_all_tests.py

Suites: Project A (test_project.py), the thesis-faithful variants and TF1
(test_thesis_faithful.py), and Project B (test_project_b.py; its real-data
checks are skipped when data/raw/uci_har_240.zip is absent).
"""

import subprocess
import sys
import time
from pathlib import Path

SUITES = ("test_project.py", "test_thesis_faithful.py", "test_project_b.py")
ROOT = Path(__file__).resolve().parent


def main():
    failed = []
    for suite in SUITES:
        print(f"=== {suite}", flush=True)
        started = time.perf_counter()
        result = subprocess.run([sys.executable, suite], cwd=ROOT)
        seconds = time.perf_counter() - started
        status = "passed" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
        print(f"=== {suite}: {status} in {seconds:.0f} s", flush=True)
        if result.returncode != 0:
            failed.append(suite)
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print(f"All {len(SUITES)} test suites passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
