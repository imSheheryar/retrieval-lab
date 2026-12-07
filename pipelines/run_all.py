"""Run every pipeline stage in order."""
from __future__ import annotations

import subprocess
import sys
import time

STAGES = [
    "pipelines.prepare_data",
    "pipelines.train_als",
    "pipelines.train_two_tower",
    "pipelines.build_index",
    "pipelines.evaluate",
    "pipelines.run_ope",
]


def main() -> None:
    t0 = time.time()
    for stage in STAGES:
        print(f"\n=== {stage} ===")
        started = time.time()
        proc = subprocess.run([sys.executable, "-m", stage], check=False)
        if proc.returncode != 0:
            raise SystemExit(f"{stage} failed with exit code {proc.returncode}")
        print(f"--- {stage} done in {time.time() - started:.1f}s")
    print(f"\nall stages finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
