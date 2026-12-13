"""
Tests another placement of the SRVT values in time for DL. No file of the method is changed.

    python compute_dl_midpoint_study.py pairs     # all 406 pairs
    python compute_dl_midpoint_study.py known     # the 18 warped motions with a known answer

q_k is computed from frames k and k + 1.

    "left"       as in the method: q_k is placed at t_k, and the last row (zero, it has no next frame) is used.
    "midpoint"   q_k is placed at (t_k + t_{k+1}) / 2, and the last row is removed. Linear in between, as before.

For "midpoint", `find_optimal_diffeomorphism_dl` is simply called with these rows and times, so the smoothing acts on the
rows without the zero row. phi is then evaluated at the frame times of the recording, as in the method. Everything else is
the method as it is: L = M = 10, K = 1024, at most 500 iterations per stage.

Every phi, also that of DP (depth 9), is measured in the same ways:

    distance     the distance used in the results. It does not depend on the placement.
    continuous   the distance over the whole curve, q constant between two frames (study.checked_distances). It does not
                 depend on the placement either.
    E_left       the unsmoothed loss with q placed as "left"
    E_midpoint   the unsmoothed loss with q placed as "midpoint"
"""

import argparse
import multiprocessing as mp
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tests.compute_dl_study import KNOWN_WARPS
from tests.compute_dp_study import FRAMES
from tests.compute_paper_figures import MOTIONS, paper_phi, paper_problem
from dataset import ANIMATIONS
from deeplearning import study
from deeplearning.optimal_phi import find_optimal_diffeomorphism_dl
from shapes import curves, dp_study

PAIRS_FILE = "data/results/dl_study_midpoint.csv"
KNOWN_FILE = "data/results/dl_study_midpoint_known.csv"
SMOOTHINGS = [(1,), (81, 21, 5, 1), (41, 11, 3, 1)]
PLACEMENTS = ["left", "midpoint"]


def midpoints(q, I):
    """The rows and times that DL is given for "midpoint"."""
    return q[:-1], (I[1:] + I[:-1]) / 2


def midpoint_table(q, I):
    """
    The same function as `QTable(*midpoints(q, I))` on [0, 1], with the constant ends written out as rows at 0 and 1, so that
    `study.checked_distances` integrates over all of [0, 1].
    """
    rows, times = midpoints(q, I)
    return np.vstack((rows[:1], rows, rows[-1:])), np.concatenate(([0.0], times, [1.0]))


def measure(warp, pair):
    c0, c1, I0, I1, q0, q1 = pair
    phi = np.clip(warp(I1)[0], 0.0, 1.0)
    distance = curves.distance(c0, curves.reparameterize(phi, I1, c1), I0=I0, I1=I1)
    E_left, continuous = study.checked_distances(warp, q0, q1, I0, I1)
    (a, J0), (b, J1) = midpoint_table(q0, I0), midpoint_table(q1, I1)
    E_midpoint = study.checked_distances(warp, a, b, J0, J1)[0]
    return dict(distance=float(distance), continuous=continuous, E_left=E_left, E_midpoint=E_midpoint)


def dl_warp(pair, smoothing, placement):
    _, _, I0, I1, q0, q1 = pair
    if placement == "midpoint":
        (q0, I0), (q1, I1) = midpoints(q0, I0), midpoints(q1, I1)
    network = find_optimal_diffeomorphism_dl(q0, q1, I0, I1, functions=10, smoothing=smoothing, return_network=True)[1]
    return study.network_warp(network)


def solutions(pair):
    """(method, smoothing, placement, phi) for DP and for DL with every smoothing and placement."""
    _, _, I0, I1, q0, q1 = pair
    yield "DP", "", "", study.dp_warp(q0, q1, I0, I1)
    for smoothing in SMOOTHINGS:
        for placement in PLACEMENTS:
            yield "DL", "-".join(map(str, smoothing)), placement, dl_warp(pair, smoothing, placement)


def pair_rows(ids):
    pair = study.load_pair(*ids)
    return [dict(id1=ids[0], id2=ids[1], method=method, smoothing=smoothing, placement=placement, **measure(warp, pair))
            for method, smoothing, placement, warp in solutions(pair)]


def known_rows(job):
    """The same warped motions as in the signature study. `max_error` is the largest error in phi."""
    kind, anim, strength, frames = job
    if kind == "paper":
        pair, exact = paper_problem(anim), paper_phi
    else:
        pair, exact = dp_study.known_warp_pair(anim, strength, frames)
    t = np.linspace(0, 1, 2001)
    return [dict(kind=kind, anim=anim, strength=strength, frames=frames, method=method, smoothing=smoothing, placement=placement,
                 max_error=float(np.abs(warp(t)[0] - exact(t)[0]).max()), **measure(warp, pair))
            for method, smoothing, placement, warp in solutions(pair)]


def run(function, jobs, out_csv, processes):
    out = Path(out_csv)
    assert not out.exists(), f"{out} exists already"
    t0 = time.perf_counter()
    with mp.Pool(processes, initializer=study._init_worker) as pool:
        for n, rows in enumerate(pool.imap_unordered(function, jobs), start=1):
            pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
            if n % 25 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["pairs", "known"])
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    if args.what == "pairs":
        run(pair_rows, list(combinations(sorted(ANIMATIONS), 2)), PAIRS_FILE, args.processes)
    else:
        jobs = [("known", a, s, f) for a, s in KNOWN_WARPS for f in FRAMES] + [("paper", a, 0.0, 1.0) for a in MOTIONS]
        run(known_rows, jobs, KNOWN_FILE, args.processes)
