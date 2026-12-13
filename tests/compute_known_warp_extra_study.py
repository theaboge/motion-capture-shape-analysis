"""
Two additions to the known-warp test of `compute_known_warp_study.py`. No file of a method is changed. Run from the repo root:

    python -m tests.compute_known_warp_extra_study smoothing   # DL without smoothing, on the warps of the main test
    python -m tests.compute_known_warp_extra_study strength    # all methods, for sine warps of increasing strength

smoothing   DL with L = M = 5 and K = 1024 but without the coarse-to-fine smoothing (widths (1,)), on the 203 cases of the main
            test, so that it can be compared with DL with smoothing there. Saved as the largest error of phi and the distance.
strength    the sine warp psi(t) = t + a sin(2 pi t) / (2 pi) for a = 0, 0.1, ..., 0.9, all 29 motions. Everything the main test
            computes is saved: the distance without alignment, DP, DL, and the signature with the paths x_c and q. The distance
            between a motion and its warped copy is zero in theory; how it grows with a shows how each method copes with a warp.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import ANIMATIONS
from deeplearning import study
from tests.compute_known_warp_study import DL_SETTINGS, TIMES, WARPS, case, problem

FILES = dict(smoothing="data/results/known_warps_dl_nosmoothing.csv", strength="data/results/known_warps_strength.csv")
STRENGTHS = [round(0.1 * i, 1) for i in range(10)]


def case_without_smoothing(job):
    """DL without smoothing on one motion and one warp."""
    kind, parameter, anim_id = job
    pair, exact = problem(kind, parameter, anim_id)
    r = study.solve(dict(DL_SETTINGS, smoothing=(1,)), anim_id, anim_id, pair=pair)
    error = float(np.abs(study.network_warp(r["network"])(TIMES)[0] - exact(TIMES)[0]).max())
    return dict(kind=kind, parameter=parameter, anim=anim_id, dl_error=error, dl_distance=float(r["distance"]),
                dl_seconds=r["seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=list(FILES))
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    out = Path(FILES[args.which])
    assert not out.exists(), f"{out} exists already"

    if args.which == "smoothing":
        function, warps = case_without_smoothing, WARPS
    else:
        function, warps = case, [("sine", a) for a in STRENGTHS]
    jobs = [(kind, parameter, anim) for kind, parameter in warps for anim in sorted(ANIMATIONS)]

    t0 = time.perf_counter()
    with mp.Pool(args.processes, initializer=study._init_worker) as pool:
        for n, row in enumerate(pool.imap_unordered(function, jobs), start=1):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            if n % 29 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
