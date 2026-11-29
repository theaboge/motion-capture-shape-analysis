"""
Runs for the figures in notebooks/comparison.ipynb that follow earlier figures. No file of a method is changed.

    python compute_paper_figures.py sizes   # DL: final error for every network size (Celledoni et al., Fig. 6.5)
    python compute_paper_figures.py depth   # DP: distance against the search depth for three pairs
    python compute_paper_figures.py known   # DP and DL on the warped motions that the signature study uses

The known problem is the one of Celledoni et al., eq. (6.1), applied to a recorded motion: their phi, c0 = c o phi sampled at
the frames and c1 = c. The exact answer is phi. Runs that are already in a file are skipped.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from tests.compute_dl_study import KNOWN_WARPS
from tests.compute_dp_study import FRAMES
from dataset import paths_for
from deeplearning import study
from shapes import curves, dp_study
from shapes.mocap_io import load_curve
from shapes.so3_math import interpolate, skew_to_vector, SRVT

SIZES_FILE = "data/results/dl_study_network_sizes.csv"
DEPTH_FILE = "data/results/dp_study_depth_pairs.csv"
KNOWN_ALL_FILE = "data/results/known_warps_dp_dl.csv"

# The motion of the known problem, a run. Of the motions tried with this phi, it is one where DL finds the answer (see the
# table in the notebook, which shows all of them).
MOTION = 10
MOTIONS = [10, 9, 2, 18, 20, 26]               # two runs and walks and three jumps: 10 run, 9 and 2 walk, 18, 20, 26 jump
FIXED_SIZES = [1, 3, 5, 10, 15, 24]            # the lines of the figure, as in the paper
RANGE = range(1, 25)                           # the horizontal axis
DEPTH_PAIRS = [(18, 21), (18, 13), (18, 4)]    # a forward jump against a forward jump, a walk and a run
DEPTHS = range(1, 16)


def paper_phi(t):
    """phi and phi' of eq. (6.1) in Celledoni et al."""
    y = np.log(20 * t + 1) / (2 * np.log(21)) + (1 + np.tanh(20 * (t - 0.5))) / (4 * np.tanh(10))
    dy = 20 / ((20 * t + 1) * 2 * np.log(21)) + 20 / np.cosh(20 * (t - 0.5)) ** 2 / (4 * np.tanh(10))
    return y, dy


def paper_problem(anim_id):
    """(c0, c1, I0, I1, q0, q1) with c1 the recorded motion and c0 = c1 o phi, both with the frame times of the recording."""
    c = load_curve(anim_id, *paths_for(anim_id))
    I = np.linspace(0, 1, c.shape[1])
    y = np.clip(paper_phi(I)[0], 0, 1)
    k = np.clip(np.searchsorted(I, y, side="right") - 1, 0, len(I) - 2)
    s = (y - I[k]) / (I[k + 1] - I[k])
    warped = np.array([[interpolate(joint[m], joint[m + 1], w) for m, w in zip(k, s)] for joint in c])
    return warped, c, I, I, skew_to_vector(SRVT(warped, I)), skew_to_vector(SRVT(c, I))


def max_error(warp):
    t = np.linspace(0, 1, 2001)
    return float(np.abs(warp(t)[0] - paper_phi(t)[0]).max())


def size_row(job):
    L, M = job
    pair = paper_problem(MOTION)
    r = study.solve(dict(layers=L, functions=M), MOTION, MOTION, pair=pair)
    _, _, I0, I1, q0, q1 = pair
    exact = study.checked_distances(paper_phi, q0, q1, I0, I1)[0]
    return dict(anim=MOTION, layers=L, functions=M, loss=r["E_checked"] / r["E_id"], loss_exact=exact / r["E_id"],
                max_error=max_error(study.network_warp(r["network"])), seconds=r["seconds"])


def run_sizes(processes):
    jobs = sorted({(L, M) for L in RANGE for M in FIXED_SIZES} | {(L, M) for L in FIXED_SIZES for M in RANGE},
                  key=lambda j: j[0] * j[1])
    out = Path(SIZES_FILE)
    done = set(map(tuple, pd.read_csv(out)[["layers", "functions"]].values.tolist())) if out.exists() else set()
    pending = [j for j in jobs if j not in done]
    print(f"{len(pending)} runs to do ({len(done)} already in {out.name})", flush=True)
    t0 = time.perf_counter()
    with mp.Pool(processes, initializer=study._init_worker) as pool:
        for n, row in enumerate(pool.imap_unordered(size_row, pending), start=1):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            if n % 50 == 0 or n == len(pending):
                print(f"sizes: {n}/{len(pending)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def known_row(job):
    """
    The distance that DP (D = 9) and DL (the baseline, with smoothing) leave between a motion and a warped copy of it. For the
    sine warps c1 = c0 o psi (as in the DP study), for the phi of the paper c0 = c1 o phi.
    """
    kind, anim, strength, frames = job
    pair = paper_problem(anim) if kind == "paper" else dp_study.known_warp_pair(anim, strength, frames)[0]
    rows = []
    for method, out in [("DP", dp_study.solve(9, anim, anim, pair=pair)), ("DL", study.solve({}, anim, anim, pair=pair))]:
        rows.append(dict(kind=kind, anim=anim, strength=strength, frames=frames, method=method, distance=out["distance"]))
    return rows


def run_known(processes):
    jobs = [("known", a, s, f) for a, s in KNOWN_WARPS for f in FRAMES] + [("paper", a, 0.0, 1.0) for a in MOTIONS]
    with mp.Pool(processes, initializer=study._init_worker) as pool:
        rows = [row for out in pool.map(known_row, jobs) for row in out]
    pd.DataFrame(rows).to_csv(KNOWN_ALL_FILE, index=False)
    print(f"known: {len(jobs)} problems done", flush=True)


def run_depth():
    rows = []
    for a, b in DEPTH_PAIRS:
        pair = study.load_pair(a, b)
        for D in DEPTHS:
            rows.append(dict(id1=a, id2=b, depth=D, distance=dp_study.run_method(D, 1, *pair)[1]))
        print(f"depth: pair ({a}, {b}) done", flush=True)
    pd.DataFrame(rows).to_csv(DEPTH_FILE, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sizes", "depth", "known"])
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    if args.what == "sizes":
        run_sizes(args.processes)
    elif args.what == "known":
        run_known(args.processes)
    else:
        study._init_worker()
        run_depth()
