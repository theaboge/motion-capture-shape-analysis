"""
Does smoothing help DL find a known warp? No file of the method is changed. Run from the repo root:

    python -m tests.compute_smoothing_known_study

The rules below were fixed before the first run.

    motions     all 29
    warps       sine, c1 = c0 o psi with psi(t) = t + a sin(2 pi t) / (2 pi), for a = 0.3, 0.5 and 0.8 (as in the other studies,
                with as many frames in c1 as in c0), and the phi of Celledoni et al. (eq. 6.1), c0 = c o phi and c1 = c
    settings    DL without smoothing and with widths 41, 11, 3, 1. Everything else as in the method (L = M = 10, K = 1024,
                at most 500 iterations per stage, q placed as in the method), one PyTorch thread per process
    success     the largest error in phi, at 2001 points, is below 0.03
    reported    all 232 cases: the number of successes and the spread of the errors for every warp and setting

For every case the unsmoothed loss of the result and of the exact phi are saved too (`study.checked_distances`).
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import ANIMATIONS
from deeplearning import study
from deeplearning.optimal_phi import find_optimal_diffeomorphism_dl
from shapes.dp_study import known_warp_pair
from tests.compute_paper_figures import paper_phi, paper_problem

RESULTS_FILE = "data/results/dl_study_smoothing_known.csv"
STRENGTHS = [0.3, 0.5, 0.8]
SMOOTHINGS = [(1,), (41, 11, 3, 1)]
LIMIT = 0.03


def case(job):
    """One motion with one warp and one setting."""
    kind, anim, strength, smoothing = job
    if kind == "paper":
        pair, exact = paper_problem(anim), paper_phi
    else:
        pair, exact = known_warp_pair(anim, strength, 1.0)
    _, _, I0, I1, q0, q1 = pair
    network = find_optimal_diffeomorphism_dl(q0, q1, I0, I1, functions=10, smoothing=smoothing, return_network=True)[1]
    warp = study.network_warp(network)
    t = np.linspace(0, 1, 2001)
    return dict(kind=kind, anim=anim, strength=strength, smoothing="-".join(map(str, smoothing)),
                max_error=float(np.abs(warp(t)[0] - exact(t)[0]).max()),
                E=study.checked_distances(warp, q0, q1, I0, I1)[0],
                E_exact=study.checked_distances(exact, q0, q1, I0, I1)[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()

    out = Path(RESULTS_FILE)
    assert not out.exists(), f"{out} exists already"
    warps = [("sine", a) for a in STRENGTHS] + [("paper", 0.0)]
    jobs = [(kind, anim, strength, s) for kind, strength in warps for anim in sorted(ANIMATIONS) for s in SMOOTHINGS]

    t0 = time.perf_counter()
    with mp.Pool(args.processes, initializer=study._init_worker) as pool:
        for n, row in enumerate(pool.imap_unordered(case, jobs), start=1):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            if n % 29 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
