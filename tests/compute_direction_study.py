"""
How much does the distance depend on which of the two curves is reparametrized? No file of a method is changed. Run from the repo root:

    python -m tests.compute_direction_study

For all 406 pairs (id1 < id2), DP (D = 5) and DL (L = M = 5, K = 1024, widths 41, 11, 3, 1) are run in both directions: first
with id1 fixed and id2 reparametrized, which is the direction of the main results, and then the other way round.
"""

import argparse
import multiprocessing as mp
import time
from itertools import combinations
from pathlib import Path

import pandas as pd

from dataset import ANIMATIONS
from deeplearning import study
from shapes import dp_study
from tests.compute_known_warp_study import DL_SETTINGS

RESULTS_FILE = "data/results/direction_study.csv"


def case(job):
    a, b = job
    return dict(id1=a, id2=b,
                dp_forward=float(dp_study.solve(5, a, b)["distance"]), dp_reverse=float(dp_study.solve(5, b, a)["distance"]),
                dl_forward=float(study.solve(DL_SETTINGS, a, b)["distance"]), dl_reverse=float(study.solve(DL_SETTINGS, b, a)["distance"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    out = Path(RESULTS_FILE)
    assert not out.exists(), f"{out} exists already"
    jobs = list(combinations(sorted(ANIMATIONS), 2))
    t0 = time.perf_counter()
    with mp.Pool(args.processes, initializer=study._init_worker) as pool:
        for n, row in enumerate(pool.imap_unordered(case, jobs), start=1):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            if n % 50 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
