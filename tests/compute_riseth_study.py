"""
DL on the test curves of Riseth (the `funcshape` repository), going step by step from his analytic setup towards the way the
motion data reach the method. No file of the method, and no file of funcshape, is changed.

    python compute_riseth_study.py

The problem is c0 = c1 o phi with phi = `LogStepDiff` from funcshape (practically eq. 6.1 in Celledoni et al.), so the exact
answer is phi. c1 is a circle or a figure eight ("infinity") in R^2, and q is the SRVT, as for the motions.

    step 0   the formulas go straight into the loss, once with the code of funcshape and once with ours
    step 1   the exact SRVT sampled at 4096 points, given to `find_optimal_diffeomorphism_dl` (linear between the points)
    step 2   the same with 135 points, the number of frames of the run (animation 10)
    step 3   the curves sampled at 135 points, the SRVT from frame differences, as `SRVT` in shapes/so3_math.py does
    step 4   as step 3, with independent noise added to every sample of both curves

All steps use L = M = 10, K = 1024, no smoothing and the L-BFGS settings of `find_optimal_diffeomorphism_dl`. "figure" is the
setup of funcshape's scripts/curve_reparametrization.py (figure eight, Q-map, L = M = 20), run with the code of funcshape.

funcshape is imported from the folder next to this repository.
"""

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.dont_write_bytecode = True                                       # nothing is written into the funcshape folder
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "funcshape" / "funcshape"))

from funcshape.curve import ComposedCurve
from funcshape.layers.sineseries import SineSeries as RisethSineSeries
from funcshape.logging import Silent as RisethSilent
from funcshape.loss import CurveDistance as RisethCurveDistance
from funcshape.networks import CurveReparametrizer as RisethCurveReparametrizer
from funcshape.reparametrize import reparametrize as riseth_reparametrize
from funcshape.testlib.curves import Circle, Infinity, LogStepDiff
from funcshape.transforms import Qmap1D, SRVT

from deeplearning import study
from deeplearning.layers import SineSeries
from deeplearning.logger import Silent
from deeplearning.loss import CurveDistance
from deeplearning.networks import CurveReparametrizer
from deeplearning.optimal_phi import find_optimal_diffeomorphism_dl
from deeplearning.reparametrize import reparametrize
from shapes.helpers import TOL

RESULTS_FILE = "data/results/dl_study_riseth.csv"
PHI_FILE = "data/results/dl_study_riseth_phi.csv"

CURVES = {"circle": Circle, "infinity": Infinity}
DENSE, FRAMES = 4096, 135
NOISE = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]        # standard deviation of the noise; the curves have coordinates between -1 and 1
SEEDS = range(10)
T_PHI = np.linspace(0, 1, 2001)


def curve_pair(name):
    c1 = CURVES[name]()
    return ComposedCurve(c1, LogStepDiff()), c1


def exact_warp(t):
    """phi and phi' of `LogStepDiff`."""
    x = torch.as_tensor(np.asarray(t), dtype=torch.float64)[:, None]
    g = LogStepDiff()
    return g(x).squeeze(1).numpy(), g.derivative(x).squeeze(1).numpy()


def values(function, t):
    """The formula `function` (a curve, or its transform) at the times t, as an array of shape (len(t), 2)."""
    return function(torch.as_tensor(t, dtype=torch.float64)[:, None], None).numpy()


def frame_difference_srvt(c, I):
    """The SRVT from frame differences: `SRVT` in shapes/so3_math.py, for a curve in R^2 instead of SO(3)."""
    q = np.zeros_like(c)
    for i in range(len(I) - 1):
        v = (c[i + 1] - c[i]) / (I[i + 1] - I[i])
        n = np.sqrt(np.linalg.norm(v))
        q[i] = v / (n if n >= TOL else 1)
    return q


def exact_curve_loss(name, warp):
    """
    The loss of `warp` on the analytic curves, divided by the loss without alignment. It is 0 for the exact phi, so it is one
    measure for all steps. Computed as `study.checked_distances`, which also holds where phi is very steep.
    """
    c0, c1 = curve_pair(name)
    t = (np.arange(study.K_CHECKED) + 0.5) / study.K_CHECKED
    y, dy = warp(t)
    q0, q1_at_t = values(SRVT(c0), t), values(SRVT(c1), t)
    norms = (q0 ** 2).sum(axis=1).mean() + (q1_at_t ** 2).sum(axis=1).mean()
    cross = (np.sqrt(np.maximum(dy, 0))[:, None] * q0 * values(SRVT(c1), y)).sum(axis=1).mean()
    return float((norms - 2 * cross) / (norms - 2 * (q0 * q1_at_t).sum(axis=1).mean()))


def formula_run(name, transform, size, parts, k=1024):
    """The formulas straight into the loss. `parts` is the code to use: (network, layer, loss, training, logger)."""
    Network, Layer, Loss, train, Logger = parts
    c0, c1 = curve_pair(name)
    network = Network([Layer(size) for _ in range(size)])
    loss = Loss(transform(c0), transform(c1), k=k, h=None)
    optimizer = torch.optim.LBFGS(network.parameters(), max_iter=500, max_eval=1500, history_size=500,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-10)
    history = train(network, loss, optimizer, None, Logger())
    network.detach()
    with torch.no_grad():
        final = float(loss(network))
    return network, final, len(history)


RISETH_CODE = (RisethCurveReparametrizer, RisethSineSeries, RisethCurveDistance, riseth_reparametrize, RisethSilent)
OUR_CODE = (CurveReparametrizer, SineSeries, CurveDistance, reparametrize, Silent)


def run(job):
    step, name, code, points, noise, seed = job
    torch.set_default_dtype(torch.float64)
    row = dict(step=step, curve=name, code=code, points=points, noise=noise, seed=seed)
    input_loss = exact_input_loss = np.nan

    if step in ("figure", "0"):
        transform, size = (Qmap1D, 20) if step == "figure" else (SRVT, 10)
        network, final, iterations = formula_run(name, transform, size, RISETH_CODE if code == "funcshape" else OUR_CODE)
    else:
        c0, c1 = curve_pair(name)
        I = np.linspace(0, 1, points)
        if step in ("1", "2"):
            q0, q1 = values(SRVT(c0), I), values(SRVT(c1), I)
        else:
            x = torch.as_tensor(I)[:, None]
            p0, p1 = c0(x).numpy(), c1(x).numpy()
            if noise > 0:
                rng = np.random.default_rng(seed)
                p0 = p0 + noise * rng.standard_normal(p0.shape)
                p1 = p1 + noise * rng.standard_normal(p1.shape)
            q0, q1 = frame_difference_srvt(p0, I), frame_difference_srvt(p1, I)
        _phi, final, history, network = find_optimal_diffeomorphism_dl(
            q0, q1, I, I, functions=10, smoothing=(1,), return_loss=True, return_history=True, return_network=True)
        iterations = len(history)
        # On the input that DL was given: the loss of the phi it found and of the exact phi. If the found one is higher, the
        # optimization stopped short; if it is lower, this input prefers another phi than the exact one.
        input_loss = study.checked_distances(study.network_warp(network), q0, q1, I, I)[0]
        exact_input_loss = study.checked_distances(exact_warp, q0, q1, I, I)[0]

    warp = study.network_warp(network)
    phi = warp(T_PHI)[0]
    row.update(iterations=iterations, final_loss=final,
               max_error=float(np.abs(phi - exact_warp(T_PHI)[0]).max()),
               input_loss=input_loss, exact_input_loss=exact_input_loss)
    if step != "figure":
        row["curve_loss"] = exact_curve_loss(name, warp)
    return row, phi


def jobs():
    out = [("figure", "infinity", "funcshape", 0, 0.0, 0)]
    for name in CURVES:
        out += [("0", name, "funcshape", 0, 0.0, 0), ("0", name, "ours", 0, 0.0, 0),
                ("1", name, "ours", DENSE, 0.0, 0), ("2", name, "ours", FRAMES, 0.0, 0),
                ("3", name, "ours", FRAMES, 0.0, 0)]
        out += [("4", name, "ours", FRAMES, noise, seed) for noise in NOISE for seed in SEEDS]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    todo = jobs()
    with mp.Pool(args.processes, initializer=study._init_worker) as pool:
        out = pool.map(run, todo, chunksize=1)
    pd.DataFrame([row for row, _ in out]).to_csv(RESULTS_FILE, index=False)
    # phi of every run without noise and of the first seed with noise, for the figure
    phis = {"t": T_PHI, "exact": exact_warp(T_PHI)[0]}
    for (step, name, code, _points, noise, seed), (_, phi) in zip(todo, out):
        if seed == 0:
            phis[f"{step}|{name}|{code}|{noise:g}"] = phi
    pd.DataFrame(phis).to_csv(PHI_FILE, index=False)
    print(f"{len(todo)} runs done", flush=True)
