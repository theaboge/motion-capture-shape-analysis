"""
Method: DP (dynamic programming).

The parameter study of DP (see experiments/dp_analysis.py). Run from the repository root:

    python -m experiments.compute_dp_study sweeps   # search depth D and grid refinement r, on the 16 study pairs
    python -m experiments.compute_dp_study depth    # distance against D for three pairs

The results are appended to CSV files in data/results. In `sweeps`, runs that are already in the file are skipped, so the
script can be stopped and started again. The figures are made in results.ipynb.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import pandas as pd

from experiments import dl_analysis, dp_analysis
from experiments.common import STUDY_PAIRS

SWEEPS_FILE = "data/results/dp_study_sweeps.csv"
DEPTH_FILE = "data/results/dp_study_depth_pairs.csv"

DEPTHS = [1, 2, 3, 4, 5, 6, 7, 9, 12, 15, 20, 25, 30, 40, 50]
REFINES = [1, 2, 3, 4, 6, 8]                   # with D = 9
# Both together, to see whether the best depth changes with the resolution. The largest combinations are too expensive.
JOINT = [(D, r) for D in [3, 5, 15, 30] for r in [2, 4]] + [(15, 8)]
SWEEP_SETTINGS = [(D, 1) for D in DEPTHS] + [(9, r) for r in REFINES if r > 1] + JOINT
# The sweeps were stopped when the results showed a clear trend towards convergence: (15, 8) was then finished on 15 pairs and
# (30, 4) on 5 pairs. Means over the study pairs must only use settings that are finished on all of them.
# Running `sweeps` again computes the missing runs, which takes very long.
DROP = ("phi", "warp", "warp_path")            # not written to the file

DEPTH_PAIRS = [(18, 21), (18, 13), (18, 4)]    # a forward jump against a forward jump, a walk and a run
PAIR_DEPTHS = range(1, 16)


def pair_row(job):
    (D, r), a, b = job
    out = dp_analysis.solve(D, a, b, refine=r)
    return dict(id1=a, id2=b, **{k: v for k, v in out.items() if k not in DROP})


def run_sweeps(processes):
    jobs = [(s, a, b) for s in sorted(SWEEP_SETTINGS, key=lambda s: s[0] ** 3 * s[1] ** 2) for a, b in STUDY_PAIRS]
    out = Path(SWEEPS_FILE)
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[["depth", "refine", "id1", "id2"]].values.tolist()))
    pending = [j for j in jobs if (j[0][0], j[0][1], j[1], j[2]) not in done]
    print(f"{len(pending)} runs to do ({len(done)} already in {out.name})", flush=True)
    t0 = time.perf_counter()
    with mp.Pool(processes, initializer=dl_analysis._init_worker) as pool:
        for n, row in enumerate(pool.imap_unordered(pair_row, pending), start=1):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            if n % 100 == 0 or n == len(pending):
                print(f"{out.stem}: {n}/{len(pending)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def depth_rows(a, b):
    pair = dl_analysis.load_pair(a, b)
    return [dict(id1=a, id2=b, depth=D, distance=dp_analysis.run_method(D, 1, *pair)[1]) for D in PAIR_DEPTHS]


def run_depth():
    rows = []
    for a, b in DEPTH_PAIRS:
        rows += depth_rows(a, b)
        print(f"depth: pair ({a}, {b}) done", flush=True)
    pd.DataFrame(rows).to_csv(DEPTH_FILE, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sweeps", "depth"])
    ap.add_argument("--processes", type=int, default=6)     # the finest grids need over 1 GB per process
    args = ap.parse_args()
    if args.what == "sweeps":
        run_sweeps(args.processes)
    else:
        dl_analysis._init_worker()
        run_depth()
