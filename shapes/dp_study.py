"""
Analysis of the DP method: runs `find_optimal_diffeomorphism` with a chosen search depth and evaluates the result in the same
way as the DL results (see deeplearning/study.py).

No file of the method is changed. Besides the depth D, the only thing that is varied is the resolution of the grid: every frame
interval can be split into `refine` equal parts. The SRVT is constant on a frame interval, so this gives the same curves on a
finer grid, and the method itself is run unchanged on that input.

Some frame times of the two recordings differ only by rounding, so the shared grid can have intervals of length 1e-17. They are
left in, as in the method, but not counted in the statistics of the slopes.

The method makes two approximations because the shared grid (all frame times of both recordings) is not evenly spaced:
the cost of a step places the breakpoints of q1 evenly inside the step, and a path index i is turned into the time i / (M - 1).
Three costs of one solution show what they do:

    cost_dp      the value that the DP minimizes
    cost_path    the exact cost of the same path, with grid index i at its actual time I[i]
    whole ** 2   the exact cost of the phi that the method returns
"""

import time

import numpy as np

from shapes import curves, dynamic_distance
from shapes.dynamic_distance import create_shared_parameterization, find_optimal_diffeomorphism
from shapes.mocap_io import load_curve
from shapes.so3_math import interpolate, skew_to_vector, SRVT
from dataset import paths_for
from deeplearning.study import checked_distances, load_pair


def identity(t):
    return t, np.ones_like(t)


def refine_srvt(q, I, parts):
    """The same piecewise constant SRVT on a grid where every frame interval is split into `parts` equal parts."""
    if parts == 1:
        return q, I
    I_fine = np.linspace(0, 1, (len(I) - 1) * parts + 1)        # I is evenly spaced, so every parts-th point is a frame
    return np.concatenate((np.repeat(q[:-1], parts, axis=0), q[-1:])), I_fine


def backtrack(pointers):
    """The optimal path as grid indices, as in `find_optimal_diffeomorphism`."""
    path = [(pointers.shape[0] - 1, pointers.shape[0] - 1)]
    while path[-1][0] > 0 and path[-1][1] > 0:
        k, l = pointers[path[-1]]
        path.append((int(k), int(l)))
    return np.array(path[::-1])


def piecewise_linear(x, y):
    """phi and phi' for the piecewise linear function through the points (x, y), in the form `checked_distances` takes."""
    slopes = np.diff(y) / np.diff(x)

    def warp(t):
        n = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(slopes) - 1)
        return np.interp(t, x, y), slopes[n]
    return warp


def run_method(depth, refine, c0, c1, I0, I1, q0, q1):
    """
    The method itself, timed: the search for phi and the distance, as in the results.

    Returns phi at the frame times I1, the distance and the time in seconds.
    """
    t0 = time.perf_counter()
    (a, Ia), (b, Ib) = refine_srvt(q0, I0, refine), refine_srvt(q1, I1, refine)
    phi = find_optimal_diffeomorphism(a, b, Ia, Ib, depth)[::refine]
    distance = curves.distance(c0, curves.reparameterize(np.clip(phi, 0, 1), I1, c1), I0=I0, I1=I1)
    return phi, float(distance), time.perf_counter() - t0


def solve(depth, id1, id2, refine=1, pair=None):
    """
    Run DP with search depth `depth` on one pair and evaluate the result.

    Parameters
    ----------
    depth : int
        The search depth D.
    id1, id2 : int
        Animation ids. `id1` is held fixed and `id2` is reparametrized.
    refine : int, optional
        Number of parts every frame interval is split into. 1 is the method as it is used in the results.
    pair : tuple, optional
        (c0, c1, I0, I1, q0, q1) to use instead of the two animations, as returned by `load_pair`.

    Returns
    -------
    dict
        The distance; the loss `E_checked` (the same as for DL, with q linear between frames) and the whole-curve distance of
        the returned phi; the three costs described at the top of the module; statistics of the optimal path; the time; and
        the two versions of phi as functions (`warp`, returned by the method, and `warp_path`, with the actual grid times).
    """
    c0, c1, I0, I1, q0, q1 = load_pair(id1, id2) if pair is None else pair
    # The method returns only phi. To get its cost matrix and predecessors as well, the compiled DP that it calls is wrapped
    # here, so that what it computes is kept.
    kept = []
    original = dynamic_distance.dynamic_fast

    def keeping(*args):
        out = original(*args)
        kept.append(out)
        return out
    dynamic_distance.dynamic_fast = keeping
    try:
        phi, distance, seconds = run_method(depth, refine, c0, c1, I0, I1, q0, q1)
    finally:
        dynamic_distance.dynamic_fast = original
    (A, pointers), = kept

    (a, Ia), (b, Ib) = refine_srvt(q0, I0, refine), refine_srvt(q1, I1, refine)
    I = create_shared_parameterization(a, b, Ia, Ib)[0]
    path = backtrack(pointers)
    M = len(I)
    uniform = np.arange(M) / (M - 1)
    warp = piecewise_linear(uniform[path[:, 0]], uniform[path[:, 1]])
    warp_path = piecewise_linear(I[path[:, 0]], I[path[:, 1]])
    assert np.allclose(warp(Ib)[0][::refine], phi, atol=1e-9), "the repeated steps do not give the phi of the method"

    E, whole = checked_distances(warp, q0, q1, I0, I1)
    _, whole_path = checked_distances(warp_path, q0, q1, I0, I1)
    E_id, whole_id = checked_distances(identity, q0, q1, I0, I1)

    di, dj = np.diff(path[:, 0]), np.diff(path[:, 1])
    dx, dy = np.diff(I[path[:, 0]]), np.diff(I[path[:, 1]])
    real = (dx > 1e-12) & (dy > 1e-12)                             # not a step across a rounding interval
    slopes = dy[real] / dx[real]                                   # the slopes in time
    outside = (slopes > depth * (1 + 1e-9)) | (slopes < (1 - 1e-9) / depth)

    return dict(depth=depth, refine=refine, distance=distance, E_id=E_id, E_checked=E, continuous_checked=whole,
                cost_dp=float(A[-1, -1]), cost_path=whole_path ** 2, cost_identity=whole_id ** 2,
                n_grid=M, min_spacing=float(np.diff(I).min()),
                slope_min=float(slopes.min()), slope_max=float(slopes.max()),
                time_outside_D=float((dx[real] * outside).sum()),
                share_steepest=float(np.mean((np.maximum(di, dj) == depth * np.minimum(di, dj)))) if depth > 1 else np.nan,
                path_steps=len(di), seconds=seconds, phi=phi, warp=warp, warp_path=warp_path)


def known_warp_pair(anim_id, strength, frames=1.0):
    """
    A problem with a known answer, as `deeplearning.study.known_warp_pair`: c1 = c0 o psi with
    psi(t) = t + strength * sin(2 pi t) / (2 pi). Here c1 can get another number of frames than c0, `frames` times as many.
    With frames = 1 the two recordings share one evenly spaced grid; otherwise the shared grid is uneven, as for real pairs.

    Returns the pair (c0, c1, I0, I1, q0, q1) and the exact answer as a function t -> (phi(t), phi'(t)).
    """
    c0 = load_curve(anim_id, *paths_for(anim_id))
    I0 = np.linspace(0, 1, c0.shape[1])
    I1 = np.linspace(0, 1, int(round(frames * len(I0))))
    psi = lambda t: t + strength * np.sin(2 * np.pi * t) / (2 * np.pi)
    y = np.clip(psi(I1), 0, 1)
    k = np.clip(np.searchsorted(I0, y, side="right") - 1, 0, len(I0) - 2)
    s = (y - I0[k]) / (I0[k + 1] - I0[k])
    c1 = np.array([[interpolate(joint[m], joint[m + 1], w) for m, w in zip(k, s)] for joint in c0])
    q0, q1 = skew_to_vector(SRVT(c0, I0)), skew_to_vector(SRVT(c1, I1))
    table = np.linspace(0, 1, 200001)

    def exact_warp(t):
        phi = np.interp(t, psi(table), table)
        return phi, 1.0 / (1.0 + strength * np.cos(2 * np.pi * phi))
    return (c0, c1, I0, I1, q0, q1), exact_warp


def known_warp(depth, anim_id, strength, refine=1, frames=1.0):
    """
    Run DP on the problem of `known_warp_pair`. Returns the largest error of phi (for the returned phi, and for the path with
    the actual grid times), and the distance and loss next to those of the exact phi.
    """
    pair, exact_warp = known_warp_pair(anim_id, strength, frames)
    c0, c1, I0, I1, q0, q1 = pair
    r = solve(depth, anim_id, anim_id, refine=refine, pair=pair)
    t = np.linspace(0, 1, 2001)
    exact = exact_warp(t)[0]
    phi_exact_frames = np.clip(exact_warp(I1)[0], 0, 1)
    E_exact, whole_exact = checked_distances(exact_warp, q0, q1, I0, I1)
    return dict(anim=anim_id, strength=strength, frames=frames, depth=depth, refine=refine,
                max_error=float(np.abs(r["warp"](t)[0] - exact).max()),
                max_error_path=float(np.abs(r["warp_path"](t)[0] - exact).max()),
                distance=r["distance"],
                distance_exact=float(curves.distance(c0, curves.reparameterize(phi_exact_frames, I1, c1), I0=I0, I1=I1)),
                loss=r["E_checked"] / r["E_id"], loss_exact=E_exact / r["E_id"],
                continuous_checked=r["continuous_checked"], continuous_exact=whole_exact)
