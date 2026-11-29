"""
Analysis of the DL method: runs `find_optimal_diffeomorphism_dl` with chosen parameters and records why L-BFGS stopped,
how long it took, and what the final warp looks like.

No file of the method is changed. Parameters that `find_optimal_diffeomorphism_dl` does not take as arguments (the tolerances,
the L-BFGS history, the constant under the square root and the margin of the projection) are set by replacing, in this process only,
the optimizer class, the loss function and the projection with versions that are identical except for that number. With the default
values the results are the same as without this module (the distances of the setup of the thesis are identical to those in
data/results/dl_lbfgs_smooth.csv and dl_lbfgs_L10_M10.csv on all 406 pairs).
"""

import csv, json, time
from pathlib import Path
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch
import torch.optim.lbfgs as torch_lbfgs
from scipy.ndimage import uniform_filter1d

from shapes import curves
from shapes.dynamic_distance import create_shared_parameterization, dynamic_fast
from shapes.mocap_io import load_curve
from shapes.so3_math import skew_to_vector, SRVT
from dataset import ANIMATIONS, paths_for
from . import optimal_phi
from .loss import ShapeDistanceBase, CurveDistance
from .layers import SineSeries
from .qtable import QTable

# The setup of the thesis, with smoothing. Without smoothing is the same with smoothing=(1,).
BASE = dict(layers=10, functions=10, k=1024, max_iter=500, smoothing=(81, 21, 5, 1),
            tol=1e-10,        # L-BFGS tolerance on the gradient and on the change of the loss and of the step
            history=None,     # L-BFGS memory; None means max_iter, as in the method
            delta=1e-8,       # the constant in sqrt(phi' + delta)
            eps=1e-6)         # the margin of the projection, ||w_l||_1 <= 1 - eps

K_REF = 8192                  # every solution is evaluated with this many points, so that runs with different K can be compared

# The numbers that the replaced functions read, and what they record. One set per process.
_SET = dict(tol=1e-10, history=None, delta=1e-8, eps=1e-6)
_LOG = dict(stages=[], line_search=[], projections=0)

_ORIGINAL_LBFGS = torch.optim.LBFGS
_ORIGINAL_STRONG_WOLFE = torch_lbfgs._strong_wolfe
_ORIGINAL_PROJECT = SineSeries.project


def _loss_func(self, U, Y):
    """`ShapeDistanceBase.loss_func` with the constant under the square root as a setting."""
    return ((self.Q - torch.sqrt(U + _SET["delta"]) * self.r(Y, self.h)) ** 2).sum() / self.k


def _project(self, eps=None):
    """`SineSeries.project` with the margin as a setting. Counts how often the weights are outside the feasible set."""
    eps = _SET["eps"]
    with torch.no_grad():
        if self.weights.norm(p=1) > 1.0 - eps:
            _LOG["projections"] += 1
    _ORIGINAL_PROJECT(self, eps=eps)


def _strong_wolfe(*args, **kwargs):
    """PyTorch's line search, unchanged. Keeps what it returns, which is needed to tell why L-BFGS stopped."""
    loss, grad, t, evals = _ORIGINAL_STRONG_WOLFE(*args, **kwargs)
    _LOG["line_search"].append((float(loss), grad.clone(), float(t), int(evals)))
    if _LOG.get("trace") is not None:               # arguments: obj_func, x, t, d, ...
        _LOG["trace"](args[1], float(t), args[3], float(loss), int(evals))
    return loss, grad, t, evals


class _RecordingLBFGS(_ORIGINAL_LBFGS):
    """`torch.optim.LBFGS` that records how each call of `step` (one smoothing stage) ended."""

    def __init__(self, params, **kwargs):
        kwargs["tolerance_grad"] = _SET["tol"]
        kwargs["tolerance_change"] = _SET["tol"]
        if _SET["history"] is not None:
            kwargs["history_size"] = _SET["history"]
        super().__init__(params, **kwargs)

    def step(self, closure):
        _LOG["line_search"] = []
        t0 = time.perf_counter()
        out = super().step(closure)
        seconds = time.perf_counter() - t0
        _LOG["stages"].append(dict(self._why_stopped(float(out)), seconds=seconds))
        return out

    def _why_stopped(self, first_loss):
        """
        Repeat the stop tests of `torch.optim.LBFGS.step`, in the same order, on the values of the last iteration.
        """
        group = self.param_groups[0]
        state = self.state[self._params[0]]
        n_iter, n_eval = state.get("n_iter", 0), state.get("func_evals", 0)
        info = dict(first_loss=first_loss, n_iter=n_iter, n_eval=n_eval, last_step=None, grad_max=None, loss=first_loss)
        searches = _LOG["line_search"]
        if n_iter == 0:
            return dict(info, reason="gradient")
        if searches:
            loss, grad, t, _ = searches[-1]
            info.update(loss=loss, grad_max=float(grad.abs().max()), last_step=float(state["d"].mul(t).abs().max()))
        if len(searches) < n_iter:                      # the last iteration stopped before its line search
            reason = "no descent direction"
        elif n_iter >= group["max_iter"]:
            reason = "max iterations"
        elif n_eval >= group["max_eval"]:
            reason = "max evaluations"
        elif info["grad_max"] <= group["tolerance_grad"]:
            reason = "gradient"
        elif info["last_step"] <= group["tolerance_change"]:
            reason = "small step"
        elif abs(info["loss"] - state["prev_loss"]) < group["tolerance_change"]:
            reason = "small change in loss"
        else:
            reason = "unknown"
        return dict(info, reason=reason)


def install():
    """Replace the optimizer, line search, loss function and projection with the versions above, in this process."""
    torch.optim.LBFGS = _RecordingLBFGS
    torch_lbfgs._strong_wolfe = _strong_wolfe
    ShapeDistanceBase.loss_func = _loss_func
    SineSeries.project = _project


def full_config(cfg):
    """Fill in the keys that `cfg` does not set from BASE."""
    c = dict(BASE)
    c.update(cfg)
    c["smoothing"] = tuple(int(w) for w in c["smoothing"])
    return c


def config_key(cfg):
    """A unique text for a config, used to resume a run and to look results up."""
    c = full_config(cfg)
    return json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(c.items())})


def load_pair(id1, id2):
    """The two curves of a pair, their sample times and their SRVTs in vector form."""
    c0 = load_curve(id1, *paths_for(id1))
    c1 = load_curve(id2, *paths_for(id2))
    I0, I1 = np.linspace(0, 1, c0.shape[1]), np.linspace(0, 1, c1.shape[1])
    return c0, c1, I0, I1, skew_to_vector(SRVT(c0, I0)), skew_to_vector(SRVT(c1, I1))


K_CONTINUOUS = 2 ** 17
K_CHECKED = 2 ** 18


def continuous_distance(q0, q1, I0, I1, warp):
    """
    The SRVT distance between the curves c0 and c1 o phi, when both recordings are seen as continuous curves (geodesics between
    the frames), so that their SRVTs are constant between two frames.

    The distance in the results (`curves.distance`) keeps c1 o phi only at the frame times, so a warp that moves quickly past
    some frames removes their movement from the curve. This version integrates over the whole curve (midpoint rule with
    K_CONTINUOUS points). At the identity the two are equal.

    Parameters
    ----------
    q0, q1 : ndarray, shape (n0, d) and (n1, d)
        The SRVTs of the two recordings, row i belonging to the interval from frame i to frame i + 1.
    I0, I1 : ndarray, shape (n0,) and (n1,)
        The frame times.
    warp : callable
        Takes times t in (0, 1) and returns (phi(t), phi'(t)).
    """
    t = (np.arange(K_CONTINUOUS) + 0.5) / K_CONTINUOUS
    y, dy = warp(t)
    i = np.clip(np.searchsorted(I0, t, side="right") - 1, 0, len(I0) - 2)
    j = np.clip(np.searchsorted(I1, y, side="right") - 1, 0, len(I1) - 2)
    total = 0.0
    for a in range(0, K_CONTINUOUS, 8192):          # in blocks, to limit the memory
        b = slice(a, a + 8192)
        diff = q0[i[b]] - np.sqrt(np.maximum(dy[b], 0))[:, None] * q1[j[b]]
        total += (diff ** 2).sum()
    return float(np.sqrt(total / K_CONTINUOUS))


def checked_distances(warp, q0, q1, I0, I1):
    """
    The loss and the whole-curve distance in a form that also holds when phi rises almost vertically between the points.

    A change of variables gives, for every phi, int |sqrt(phi') q1(phi)|^2 dt = int |q1|^2 ds. So

        int |q0 - sqrt(phi') q1(phi)|^2 dt = int |q0|^2 + int |q1|^2 - 2 int <q0, sqrt(phi') q1(phi)> dt.

    The two norms are computed exactly. Only the last integral uses points (midpoint rule with K_CHECKED points), and there a
    narrow steep part of phi contributes little, whether a point hits it or not. A sum over points of the left side is wrong
    for such a phi: if no point hits the steep part, the part of q1 that phi passes there is left out.

    Returns
    -------
    E : float
        The unsmoothed loss, with q0 and q1 linear between the frames, as in the method.
    continuous : float
        What `continuous_distance` computes, with q0 and q1 constant between two frames.
    """
    t = (np.arange(K_CHECKED) + 0.5) / K_CHECKED
    y, dy = warp(t)
    root = np.sqrt(np.maximum(dy, 0))
    cross_linear = cross_constant = 0.0
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        table0, table1 = QTable(q0, I0), QTable(q1, I1)
        i = np.clip(np.searchsorted(I0, t, side="right") - 1, 0, len(I0) - 2)
        j = np.clip(np.searchsorted(I1, y, side="right") - 1, 0, len(I1) - 2)
        for a in range(0, K_CHECKED, 8192):             # in blocks, to limit the memory
            b = slice(a, a + 8192)
            linear = table0(torch.as_tensor(t[b])).numpy() * table1(torch.as_tensor(y[b])).numpy()
            cross_linear += (root[b] * linear.sum(axis=1)).sum()
            cross_constant += (root[b] * (q0[i[b]] * q1[j[b]]).sum(axis=1)).sum()
    finally:
        torch.set_default_dtype(old_dtype)

    def norm_linear(q, I):                              # exact for a function that is linear between the frames
        u, v = q[:-1], q[1:]
        return (np.diff(I) * ((u * u + u * v + v * v).sum(axis=1)) / 3).sum()

    def norm_constant(q, I):
        return (np.diff(I) * (q[:-1] ** 2).sum(axis=1)).sum()

    E = norm_linear(q0, I0) + norm_linear(q1, I1) - 2 * cross_linear / K_CHECKED
    squared = norm_constant(q0, I0) + norm_constant(q1, I1) - 2 * cross_constant / K_CHECKED
    return float(E), float(np.sqrt(max(squared, 0)))


def network_warp(network):
    """phi and phi' of a trained network, in the form that `continuous_distance` takes."""
    def warp(t):
        old_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            X = torch.as_tensor(t)[:, None]
            with torch.no_grad():
                return network(X).squeeze(1).numpy(), network.derivative(X, None).squeeze(1).numpy()
        finally:
            torch.set_default_dtype(old_dtype)
    return warp


def dp_warp(q0, q1, I0, I1, depth=9, on_shared_grid=False):
    """
    phi and phi' of the DP solution: the piecewise linear function through the whole optimal path.

    By default the path is turned into times as in `find_optimal_diffeomorphism`: grid index i becomes i / (M - 1), as if the
    grid points were evenly spaced, so that phi(I1) is what the method returns. The shared grid is the union of the frame times
    of both recordings and is not evenly spaced. With `on_shared_grid=True`, index i becomes the time I[i] that the cost of the
    DP was computed with.
    """
    I, a, b = create_shared_parameterization(q0, q1, I0, I1)
    _, pointers = dynamic_fast(a @ b.T, (a ** 2).sum(axis=1), (b ** 2).sum(axis=1), I, depth)
    path = [(len(I) - 1, len(I) - 1)]
    while path[-1][0] > 0 and path[-1][1] > 0:      # backtracking as in find_optimal_diffeomorphism
        k, l = pointers[path[-1]]
        path.append((int(k), int(l)))
    path = np.array(path[::-1])
    times = I if on_shared_grid else np.arange(len(I)) / (len(I) - 1)
    x, y = times[path[:, 0]], times[path[:, 1]]
    slopes = np.diff(y) / np.diff(x)

    def warp(t):
        n = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(slopes) - 1)
        return np.interp(t, x, y), slopes[n]
    return warp


def solve(cfg, id1, id2, pair=None):
    """
    Run the DL method with the settings `cfg` on one pair.

    Parameters
    ----------
    cfg : dict
        Settings that differ from BASE.
    id1, id2 : int
        Animation ids. `id1` is held fixed and `id2` is reparametrized.
    pair : tuple, optional
        (c0, c1, I0, I1, q0, q1) to use instead of the two animations, as returned by `load_pair`.

    Returns
    -------
    dict
        The distance on the rotation curves, the unsmoothed loss with K_REF points (`E`) and at the identity (`E_id`), how every
        stage of L-BFGS stopped, statistics of the derivative of phi, how many layers end on the boundary of the feasible set,
        and the time. `phi` and `network` are also returned.
    """
    install()
    c = full_config(cfg)
    c0, c1, I0, I1, q0, q1 = load_pair(id1, id2) if pair is None else pair
    _SET.update(tol=c["tol"], history=c["history"], delta=c["delta"], eps=c["eps"])
    _LOG.update(stages=[], line_search=[], projections=0)

    t0 = time.perf_counter()
    phi, network = optimal_phi.find_optimal_diffeomorphism_dl(
        q0, q1, I0, I1, layers=c["layers"], functions=c["functions"], k=c["k"], max_iter=c["max_iter"],
        smoothing=c["smoothing"], return_network=True)
    search_seconds = time.perf_counter() - t0
    distance = curves.distance(c0, curves.reparameterize(phi, I1, c1), I0=I0, I1=I1)
    seconds = time.perf_counter() - t0
    stages, projections = _LOG["stages"], _LOG["projections"]

    # Evaluate the solution in the same way for every config.
    _SET["delta"] = BASE["delta"]
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        fine = CurveDistance(QTable(q0, I0), QTable(q1, I1), k=K_REF, h=None)
        with torch.no_grad():
            dphi = network.derivative(fine.X, None)
            E = float(fine.loss_func(dphi, network(fine.X)))
            E_id = float(fine.loss_func(torch.ones_like(fine.X), fine.X))
            norms = [float(layer.weights.norm(p=1)) for layer in network.layerlist]
            # The mean of phi' over a set of points. The integral of phi' is phi(1) - phi(0) = 1, so a mean far from 1 means
            # that the points miss (or overweight) steep parts of phi.
            mass_k = float(network.derivative(torch.linspace(0, 1, c["k"])[:, None], None).mean())
            mass_ref = float(dphi.mean())
    finally:
        torch.set_default_dtype(old_dtype)

    E_checked, continuous_checked = checked_distances(network_warp(network), q0, q1, I0, I1)

    return dict(distance=float(distance), E=E, E_id=E_id, stages=stages,
                E_checked=E_checked, continuous_checked=continuous_checked, mass_k=mass_k, mass_ref=mass_ref,
                n_iter=sum(s["n_iter"] for s in stages), n_eval=sum(s["n_eval"] for s in stages),
                min_dphi=float(dphi.min()), max_dphi=float(dphi.max()),
                frac_flat=float((dphi < 0.01).double().mean()),
                layers_on_bound=int(sum(n >= (1 - c["eps"]) * (1 - 1e-9) for n in norms)),
                projections=projections, seconds=seconds, search_seconds=search_seconds, phi=phi, network=network)


def trace(cfg, id1, id2, pair=None):
    """
    Run `solve` and evaluate the unsmoothed loss (K_REF points) after every L-BFGS iteration, so that the stages of the smoothing
    can be compared on the same problem.

    Returns
    -------
    result : dict
        What `solve` returns.
    log : pandas.DataFrame
        One row per iteration: the stage, the loss that L-BFGS saw (smoothed, with the K of `cfg`), the unsmoothed loss `E`
        divided by its value at the identity, and the number of loss evaluations so far. The first row is the identity.

    `pair` can be used instead of the two animations, as in `solve`.
    """
    c = full_config(cfg)
    _, _, I0, I1, q0, q1 = load_pair(id1, id2) if pair is None else pair
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    fine = CurveDistance(QTable(q0, I0), QTable(q1, I1), k=K_REF, h=None)
    torch.set_default_dtype(old_dtype)
    networks, rows = [], []

    class Network(optimal_phi.CurveReparametrizer):     # only keeps a reference to the network
        def __init__(self, layers):
            super().__init__(layers)
            networks.append(self)

    def unsmoothed(network):
        dphi = network.derivative(fine.X, None)
        return float(((fine.Q - torch.sqrt(dphi + BASE["delta"]) * fine.r(network(fine.X), None)) ** 2).sum() / fine.k)

    def callback(x, t, d, loss, evals):
        """Set the weights to the accepted point x + t d (projected, as in the evaluation of the loss), evaluate E, set back."""
        network = networks[-1]
        params = list(network.parameters())
        with torch.no_grad():
            saved = [p.clone() for p in params]
            offset = 0
            for p, start in zip(params, x):
                p.copy_(start + t * d[offset:offset + p.numel()].view_as(p))
                offset += p.numel()
            for layer in network.layerlist:
                _ORIGINAL_PROJECT(layer, eps=c["eps"])
            E = unsmoothed(network)
            for p, w in zip(params, saved):
                p.copy_(w)
        rows.append(dict(stage=len(_LOG["stages"]) + 1, loss=loss, E=E, evals=rows[-1]["evals"] + evals if rows else evals))

    original = optimal_phi.CurveReparametrizer
    optimal_phi.CurveReparametrizer = Network
    _LOG["trace"] = callback
    try:
        result = solve(cfg, id1, id2, pair=pair)
    finally:
        optimal_phi.CurveReparametrizer = original
        _LOG["trace"] = None
    log = pd.DataFrame([dict(stage=1, loss=np.nan, E=result["E_id"], evals=0)] + rows)
    log["E"] /= result["E_id"]
    return result, log


def stop_point_test(cfg, id1, id2, steps=tuple(10.0 ** -n for n in range(3, 12))):
    """
    Examine the point where L-BFGS stopped, on the loss of the last smoothing stage, along the direction of steepest descent -g
    (g the gradient from automatic differentiation, scaled to length 1, so a step h moves the weights a distance h).

    1. Is the gradient right? (change of the loss) / (change that g predicts), without projection. 1 means right.
    2. Is the point a local minimum? Whether some step along -g, followed by the projection, lowers the loss.
    3. Where is the loss not smooth? The error of the linear model for the whole loss, for the loss where only phi inside q1
       changes, and where only sqrt(phi' + delta) changes, and how many of the K points move to another frame interval of q1.

    Returns a dict with one row of results. `gradient_ratio`, `error_*` and `crossings` are lists with one value per step.
    """
    r = solve(cfg, id1, id2)
    c = full_config(cfg)
    _, _, I0, I1, q0, q1 = load_pair(id1, id2)
    network, width = r["network"], c["smoothing"][-1]
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        a = uniform_filter1d(q0, size=width, axis=0, mode="nearest") if width > 1 else q0
        b = uniform_filter1d(q1, size=width, axis=0, mode="nearest") if width > 1 else q1
        loss = CurveDistance(QTable(a, I0), QTable(b, I1), k=c["k"], h=None)
        params = list(network.parameters())
        w0 = [p.detach().clone() for p in params]
        for p in params:
            p.requires_grad_(True)
        network.zero_grad()
        value0 = loss(network)
        value0.backward()
        value0 = float(value0)
        grad = [p.grad.detach().clone() for p in params]
        norm = float(torch.cat([g.reshape(-1) for g in grad]).norm())
        direction = [-g / norm for g in grad]

        with torch.no_grad():
            Y0, U0 = network(loss.X), network.derivative(loss.X, None)
            R0 = loss.r(Y0)
            frame0 = torch.searchsorted(loss.r.t, Y0.reshape(-1), right=True)

            def at(h, moves="both", project=False):
                """The loss after a step h, and the number of points that changed frame interval."""
                for p, w, v in zip(params, w0, direction):
                    p.copy_(w + h * v)
                if project:
                    for layer in network.layerlist:
                        _ORIGINAL_PROJECT(layer, eps=c["eps"])
                Y, U = network(loss.X), network.derivative(loss.X, None)
                for p, w in zip(params, w0):
                    p.copy_(w)
                if U.min() < 0:
                    return np.nan, 0
                root = torch.sqrt((U if moves != "interpolation" else U0) + c["delta"])
                R = loss.r(Y) if moves != "root" else R0
                crossings = int((torch.searchsorted(loss.r.t, Y.reshape(-1), right=True) != frame0).sum())
                return float(((loss.Q - root * R) ** 2).sum() / loss.k), crossings

            ratio = [(at(h)[0] - value0) / (-norm * h) for h in steps]
            decrease = np.array([at(h, project=True)[0] - value0 for h in steps])
            errors = {}
            for moves in ("both", "interpolation", "root"):
                base = at(0.0, moves)[0]
                slope = (at(1e-10, moves)[0] - base) / 1e-10         # the slope at the point itself
                errors[moves] = [abs((at(h, moves)[0] - base) / h - slope) / norm for h in steps]
            crossings = [at(h)[1] for h in steps]
    finally:
        torch.set_default_dtype(old_dtype)
    last = r["stages"][-1]
    return dict(smoothing="-".join(map(str, c["smoothing"])), id1=id1, id2=id2, reason=last["reason"], last_step=last["last_step"],
                gradient_norm=norm, steps=json.dumps(list(steps)), gradient_ratio=json.dumps(ratio),
                best_decrease_percent=100 * float(np.nanmin(decrease)) / value0, error_whole=json.dumps(errors["both"]),
                error_interpolation=json.dumps(errors["interpolation"]), error_root=json.dumps(errors["root"]),
                crossings=json.dumps(crossings))


def known_warp_pair(anim_id, strength):
    """
    A problem with a known answer: c1 = c0 o psi, with psi(t) = t + strength * sin(2 pi t) / (2 pi), 0 < strength < 1.

    Returns
    -------
    pair : tuple
        (c0, c1, I, I, q0, q1), in the form that `solve` and `trace` take.
    exact_warp : callable
        Takes times t and returns (phi(t), phi'(t)) for the exact answer, phi = the inverse of psi.
    """
    c0 = load_curve(anim_id, *paths_for(anim_id))
    I = np.linspace(0, 1, c0.shape[1])
    psi = lambda t: t + strength * np.sin(2 * np.pi * t) / (2 * np.pi)
    c1 = curves.reparameterize(np.clip(psi(I), 0, 1), I, c0)
    q0, q1 = skew_to_vector(SRVT(c0, I)), skew_to_vector(SRVT(c1, I))
    table = np.linspace(0, 1, 200001)

    def exact_warp(t):
        y = np.interp(t, psi(table), table)
        return y, 1.0 / (1.0 + strength * np.cos(2 * np.pi * y))
    return (c0, c1, I, I, q0, q1), exact_warp


def known_warp(cfg, anim_id, strength):
    """
    Run the method on the problem of `known_warp_pair`. The distance would be zero for the exact phi if the curves were known
    between the frames; here it is not, so the values at the exact phi are the reference.

    Returns a dict with the largest error of phi, the distance of the method and with the exact phi (in the two versions of the
    distance), the unsmoothed loss of the method and at the exact phi, both divided by the value at the identity (`loss` and
    `loss_exact`), and how the stages of L-BFGS ended.
    """
    pair, exact_warp = known_warp_pair(anim_id, strength)
    c0, c1, I, _, q0, q1 = pair

    def distance_of(phi):
        return float(curves.distance(c0, curves.reparameterize(np.clip(phi, 0, 1), I, c1), I0=I, I1=I))

    r = solve(cfg, anim_id, anim_id, pair=pair)

    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        fine = CurveDistance(QTable(q0, I), QTable(q1, I), k=K_REF, h=None)
        y, dy = exact_warp(fine.X.numpy().ravel())
        loss_exact = float(fine.loss_func(torch.as_tensor(dy)[:, None], torch.as_tensor(y)[:, None])) / r["E_id"]
    finally:
        torch.set_default_dtype(old_dtype)

    t = np.linspace(0, 1, 2001)
    phi_t = network_warp(r["network"])(t)[0]
    phi_exact = exact_warp(t)[0]
    return dict(anim=anim_id, strength=strength, smoothing="-".join(map(str, full_config(cfg)["smoothing"])),
                max_error=float(np.abs(phi_t - phi_exact).max()),
                distance_identity=distance_of(I), distance=r["distance"], distance_exact=distance_of(exact_warp(I)[0]),
                continuous=continuous_distance(q0, q1, I, I, network_warp(r["network"])),
                continuous_exact=continuous_distance(q0, q1, I, I, exact_warp),
                loss=r["E"] / r["E_id"], loss_exact=loss_exact, loss_checked=r["E_checked"] / r["E_id"],
                continuous_checked=r["continuous_checked"], mass_k=r["mass_k"], mass_ref=r["mass_ref"], stages=r["stages"], n_eval=r["n_eval"], seconds=r["seconds"],
                t=t, phi=phi_t, phi_exact=phi_exact)


COLUMNS = ["config", "layers", "functions", "k", "max_iter", "smoothing", "tol", "history", "delta", "eps", "id1", "id2",
           "distance", "E", "E_id", "n_iter", "n_eval", "last_reason", "stages", "min_dphi", "max_dphi", "frac_flat",
           "layers_on_bound", "projections", "seconds", "search_seconds"]
# Extra columns for runs that also save the checked loss and distance (see `checked_distances`).
CHECKED_COLUMNS = COLUMNS + ["E_checked", "continuous_checked", "mass_k", "mass_ref", "loss_k"]


def run_job(job):
    """One config on one pair, as one row of the results file (or a row with an "error")."""
    cfg, id1, id2 = job
    c = full_config(cfg)
    try:
        r = solve(cfg, id1, id2)
    except Exception as e:
        return {"config": config_key(cfg), "id1": id1, "id2": id2, "error": repr(e)}
    row = {k: c[k] for k in ("layers", "functions", "k", "max_iter", "tol", "history", "delta", "eps")}
    row.update({k: r[k] for k in CHECKED_COLUMNS if k in r})
    row["loss_k"] = r["stages"][-1]["loss"]           # the loss that L-BFGS saw at the end, with the k points
    row.update(config=config_key(cfg), smoothing="-".join(str(w) for w in c["smoothing"]), id1=id1, id2=id2,
               last_reason=r["stages"][-1]["reason"], stages=json.dumps(r["stages"]))
    return row


def _init_worker():
    """One PyTorch thread per worker, so that the processes do not slow each other down."""
    torch.set_num_threads(1)


def run_jobs(jobs, out_csv, processes=8, columns=COLUMNS):
    """
    Run a list of (config, id1, id2) jobs in parallel and append the results to a CSV.

    Resumable: jobs that are already in the file are skipped, and every result is written as soon as it is done.
    Failed jobs are written to a file ending in `.errors.txt` and are tried again on the next run.
    """
    out_csv = Path(out_csv)
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv, usecols=["config", "id1", "id2"])
        done = set(zip(prev.config, prev.id1, prev.id2))
    pending, seen = [], set(done)
    for cfg, id1, id2 in jobs:
        key = (config_key(cfg), id1, id2)
        if key not in seen:
            seen.add(key)
            pending.append((cfg, id1, id2))
    print(f"{len(pending)} runs to do ({len(done)} already in {out_csv.name})", flush=True)
    write_header = not out_csv.exists()
    errors = out_csv.with_suffix(".errors.txt")
    t0 = time.perf_counter()
    with open(out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if write_header:
            writer.writeheader()
        if processes == 1:
            _init_worker()
            results = map(run_job, pending)
        else:
            pool = mp.Pool(processes, initializer=_init_worker)
            results = pool.imap_unordered(run_job, pending)
        for n, row in enumerate(results, start=1):
            if "error" in row:
                with open(errors, "a") as e:
                    e.write(f"{row['config']} {row['id1']},{row['id2']}: {row['error']}\n")
                continue
            writer.writerow({k: row.get(k) for k in columns})
            f.flush()
            if n % 100 == 0 or n == len(pending):
                print(f"{n}/{len(pending)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        if processes != 1:
            pool.close()
            pool.join()
