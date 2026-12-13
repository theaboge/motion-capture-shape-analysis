"""
A test with known answers for all three methods. No file of a method is changed. Run from the repo root:

    python -m tests.compute_known_warp_study

A recorded motion c is compared with a copy of itself that has been reparametrized with a known diffeomorphism phi, c0 = c o phi
and c1 = c, both sampled at the frames of the recording. The shapes of c0 and c1 are the same, so the shape distance is zero
and the optimal reparametrization is phi. This is the test of Celledoni et al. (Section 6.1), who compare the recovered phi with
the true one, and the test of Bakken (Section 3.4.2), who does so for synthetic curves and parametrizations built from a sine
basis. Riseth (Section 4.2) uses a pair of curves with a known optimal parametrization and measures the difference between the
cost found and the cost of the exact solution. The three kinds of warps below follow them.

    sine        c0 = c1 o phi with the inverse of psi(t) = t + a sin(2 pi t) / (2 pi), a = 0.3, 0.5 and 0.8 (as in the other studies)
    random      phi(x) = x + sum_n w_n sin(n pi x) / (n pi), n = 1, ..., 4, with random weights w_n scaled so that the sum of |w_n|
                is 0.8, so that phi' lies between 0.2 and 1.8 (Bakken, eq. 3.34-3.40, but with a margin to zero), seeds 0, 1 and 2
    paper       the phi of Celledoni et al., eq. (6.1), which is much steeper

For DP and DL the recovered phi is compared with the exact one (the largest error at 2001 points), and the distances after
alignment are saved together with the distance without alignment and the distance with the exact phi. The signature method has
no phi. Its distance between c0 and c1 should be zero, since the signature does not change under reparametrization, and it is
saved for the path x_c and for the path q (Section A.3 of the thesis).

Settings are those of the results: DP with D = 5, DL with L = M = 5, K = 1024 and smoothing widths 41, 11, 3, 1, and the signature
with the log-signature truncated at level 3. All 29 motions are used.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import iisignature
import numpy as np
import pandas as pd

from dataset import ANIMATIONS
from deeplearning import study
from shapes import curves, dp_study
from shapes import log_signature_distance as ls
from shapes.mocap_io import load_curve
from shapes.so3_math import interpolate, skew_to_vector, SRVT
from dataset import paths_for
from tests.compute_paper_figures import paper_phi, paper_problem

RESULTS_FILE = "data/results/known_warps_all_methods.csv"
DEPTH = 5
DL_SETTINGS = dict(layers=5, functions=5, smoothing=(41, 11, 3, 1))
SINE_STRENGTHS = [0.3, 0.5, 0.8]
RANDOM_SEEDS = [0, 1, 2]
RANDOM_NORM = 0.8
LIMIT = 0.03                     # a recovered phi is counted as correct if the largest error is below this
TIMES = np.linspace(0, 1, 2001)


def random_phi(seed, functions=4, norm=RANDOM_NORM):
    """phi and phi' of x + sum_n w_n sin(n pi x) / (n pi) with random weights, as in Bakken, scaled so that sum |w_n| = norm."""
    w = np.random.default_rng(seed).normal(0, 2, functions)
    w = w * norm / np.abs(w).sum()
    n = np.arange(1, functions + 1)[:, None] * np.pi

    def phi(t):
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return t + (w[:, None] * np.sin(n * t) / n).sum(0), 1 + (w[:, None] * np.cos(n * t)).sum(0)
    return phi


def phi_problem(anim_id, phi):
    """(c0, c1, I0, I1, q0, q1) with c1 the recorded motion and c0 = c1 o phi, as `paper_problem`, for any phi."""
    c = load_curve(anim_id, *paths_for(anim_id))
    I = np.linspace(0, 1, c.shape[1])
    y = np.clip(phi(I)[0], 0, 1)
    k = np.clip(np.searchsorted(I, y, side="right") - 1, 0, len(I) - 2)
    s = (y - I[k]) / (I[k + 1] - I[k])
    warped = np.array([[interpolate(joint[m], joint[m + 1], w) for m, w in zip(k, s)] for joint in c])
    return (warped, c, I, I, skew_to_vector(SRVT(warped, I)), skew_to_vector(SRVT(c, I))), phi


def problem(kind, parameter, anim_id):
    """The pair of curves and the exact phi (a function t -> (phi(t), phi'(t))) of one test."""
    if kind == "sine":
        # c1 = c0 o psi, so the exact reparametrization of c1 is the inverse of psi
        return dp_study.known_warp_pair(anim_id, parameter, 1.0)
    if kind == "random":
        return phi_problem(anim_id, random_phi(int(parameter)))
    return paper_problem(anim_id), paper_phi


def case(job):
    """All three methods on one motion and one warp."""
    kind, parameter, anim_id = job
    pair, exact = problem(kind, parameter, anim_id)
    c0, c1, I0, I1, q0, q1 = pair
    phi_exact = exact(TIMES)[0]

    def distance_of(phi):
        return float(curves.distance(c0, curves.reparameterize(np.clip(phi, 0, 1), I1, c1), I0=I0, I1=I1))

    row = dict(kind=kind, parameter=parameter, anim=anim_id, frames=len(I0),
               d_identity=float(curves.distance(c0, c1, I0=I0, I1=I1)), d_exact=distance_of(exact(I1)[0]))

    r = dp_study.solve(DEPTH, anim_id, anim_id, pair=pair)
    row.update(dp_distance=float(r["distance"]), dp_error=float(np.abs(r["warp"](TIMES)[0] - phi_exact).max()),
               dp_seconds=r["seconds"])

    r = study.solve(DL_SETTINGS, anim_id, anim_id, pair=pair)
    row.update(dl_distance=float(r["distance"]), dl_error=float(np.abs(study.network_warp(r["network"])(TIMES)[0] - phi_exact).max()),
               dl_seconds=r["seconds"])

    prepared = iisignature.prepare(69, 3)
    for name, signature_of in (("xc", ls.curve_log_signature_integrated), ("q", ls.curve_log_signature)):
        row[f"sig_{name}_distance"] = float(ls.normalized_linear_distance(signature_of(c0, prepared), signature_of(c1, prepared)))
    return row


def example(kind, parameter, anim_id):
    """The exact phi and the phi found by DP and by DL on one test, at 2001 points, for plotting."""
    pair, exact = problem(kind, parameter, anim_id)
    dp = dp_study.solve(DEPTH, anim_id, anim_id, pair=pair)
    dl = study.solve(DL_SETTINGS, anim_id, anim_id, pair=pair)
    return dict(t=TIMES, exact=exact(TIMES)[0], dp=dp["warp"](TIMES)[0], dl=study.network_warp(dl["network"])(TIMES)[0],
                dp_distance=float(dp["distance"]), dl_distance=float(dl["distance"]))


WARPS = [("sine", a) for a in SINE_STRENGTHS] + [("random", s) for s in RANDOM_SEEDS] + [("paper", 0.0)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    out = Path(RESULTS_FILE)
    assert not out.exists(), f"{out} exists already"
    jobs = [(kind, parameter, anim) for kind, parameter in WARPS for anim in sorted(ANIMATIONS)]

    t0 = time.perf_counter()
    with mp.Pool(args.processes, initializer=study._init_worker) as pool:
        for n, row in enumerate(pool.imap_unordered(case, jobs), start=1):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            if n % 29 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
