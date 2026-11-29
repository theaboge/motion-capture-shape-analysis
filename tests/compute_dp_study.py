"""
Runs the study of the DP method (see shapes/dp_study.py) and appends the results to CSV files in data/results. Runs that are
already in a file are skipped, so the script can be stopped and started again. The figures are made in notebooks/comparison.ipynb.

    python compute_dp_study.py sweeps      # the depth D and the grid resolution, on the 16 study pairs
    python compute_dp_study.py known       # the known warps, with equal and different numbers of frames
    python compute_dp_study.py all-pairs   # selected settings on all 406 pairs
    python compute_dp_study.py timing      # the time of the method, one run at a time in one process
"""

import argparse
import multiprocessing as mp
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from tests.compute_dl_study import STUDY_PAIRS, KNOWN_WARPS
from dataset import ANIMATIONS
from deeplearning import study
from shapes import dp_study

SWEEPS_FILE = "data/results/dp_study_sweeps.csv"
KNOWN_FILE = "data/results/dp_study_known.csv"
ALL_PAIRS_FILE = "data/results/dp_study_all_pairs.csv"
TIMING_FILE = "data/results/dp_study_timing.csv"

DEPTHS = [1, 2, 3, 4, 5, 6, 7, 9, 12, 15, 20, 25, 30, 40, 50]
REFINES = [1, 2, 3, 4, 6, 8]                   # with D = 9
# Both together, to see whether the best depth changes with the resolution. The largest combinations are too expensive.
JOINT = [(D, r) for D in [3, 5, 15, 30] for r in [2, 4]] + [(15, 8)]
SWEEP_SETTINGS = [(D, 1) for D in DEPTHS] + [(9, r) for r in REFINES if r > 1] + JOINT
# The sweeps were stopped when the results showed a clear trend towards convergence: (15, 8) was then finished on 15 pairs and
# (30, 4) on 5 pairs. Means over the study pairs must only use settings that are finished on all of them.
ALL_PAIRS_SETTINGS = [(3, 1), (5, 1), (9, 1), (15, 1), (9, 2)]
KNOWN_SETTINGS = [(D, 1) for D in [1, 2, 3, 4, 5, 7, 9, 12, 15, 20, 30]] + [(9, 2), (9, 4)]
FRAMES = [1.0, 0.8]                            # c1 with as many frames as c0, or 80 % as many
TIMING_SETTINGS = [(D, 1) for D in DEPTHS if D <= 30] + [(9, r) for r in (2, 3, 4)]
DROP = ("phi", "warp", "warp_path")


def cost_of(setting):
    D, r = setting
    return D ** 3 * r ** 2


def pair_row(job):
    (D, r), a, b = job
    out = dp_study.solve(D, a, b, refine=r)
    return dict(id1=a, id2=b, **{k: v for k, v in out.items() if k not in DROP})


def known_row(job):
    (D, r), anim, strength, frames = job
    return dp_study.known_warp(D, anim, strength, refine=r, frames=frames)


def run_resumable(function, jobs, key_of_job, keys, out_csv, processes):
    """Run `function` on the jobs that are not in the file yet and append every result as soon as it is done."""
    out_csv = Path(out_csv)
    done = set()
    if out_csv.exists():
        done = set(map(tuple, pd.read_csv(out_csv)[keys].values.tolist()))
    pending = [j for j in jobs if key_of_job(j) not in done]
    print(f"{len(pending)} runs to do ({len(done)} already in {out_csv.name})", flush=True)
    t0 = time.perf_counter()
    with mp.Pool(processes, initializer=study._init_worker) as pool:
        for n, row in enumerate(pool.imap_unordered(function, pending), start=1):
            pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            if n % 100 == 0 or n == len(pending):
                print(f"{out_csv.stem}: {n}/{len(pending)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def run_pairs(settings, pairs, out_csv, processes):
    jobs = [(s, a, b) for s in sorted(settings, key=cost_of) for a, b in pairs]
    run_resumable(pair_row, jobs, lambda j: (j[0][0], j[0][1], j[1], j[2]), ["depth", "refine", "id1", "id2"], out_csv, processes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sweeps", "known", "all-pairs", "timing"])
    ap.add_argument("--processes", type=int, default=6)     # the finest grids need over 1 GB per process
    args = ap.parse_args()

    if args.what == "sweeps":
        run_pairs(SWEEP_SETTINGS, STUDY_PAIRS, SWEEPS_FILE, args.processes)
    elif args.what == "all-pairs":
        run_pairs(ALL_PAIRS_SETTINGS, list(combinations(sorted(ANIMATIONS), 2)), ALL_PAIRS_FILE, args.processes)
    elif args.what == "known":
        jobs = [(s, a, b, f) for s in KNOWN_SETTINGS for a, b in KNOWN_WARPS for f in FRAMES]
        run_resumable(known_row, jobs, lambda j: (j[0][0], j[0][1], j[1], j[2], j[3]),
                      ["depth", "refine", "anim", "strength", "frames"], KNOWN_FILE, args.processes)
    else:
        study._init_worker()
        out = Path(TIMING_FILE)
        done = set()
        if out.exists():
            done = set(map(tuple, pd.read_csv(out)[["depth", "refine", "id1", "id2"]].values.tolist()))
        dp_study.solve(3, *STUDY_PAIRS[0])           # compile the numba functions before anything is timed
        # Every second study pair, as for DL.
        for a, b in STUDY_PAIRS[::2]:
            pair = study.load_pair(a, b)
            for D, r in TIMING_SETTINGS:
                if (D, r, a, b) not in done:
                    _, distance, seconds = dp_study.run_method(D, r, *pair)
                    row = dict(depth=D, refine=r, id1=a, id2=b, distance=distance, seconds=seconds)
                    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"timed pair ({a}, {b})", flush=True)
