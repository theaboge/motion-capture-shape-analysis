"""
Method: DP and DLD.

Compiled (Numba) versions of the two operations on whole curves in SO(3)^d that DP and DL have in common:

    srvt_vector       : the SRVT of a multi-joint curve, directly in vector form (n x 3d). Same result as
                        `skew_to_vector(SRVT(c, I))` from `so3_math`.
    reparameterize_fast : the curve c o phi on the grid I_new. Same result as `curves.reparameterize_reference`.

The Python versions in `so3_math` and `curves` are kept as the reference. Both compiled functions follow them step by step (same tolerance, same fall-back when the angle is zero or NaN),
only the norm of an so(3) element is computed as the Euclidean norm of its vector, which equals the spectral norm used by the Python version.

Shapes:
    c      : d x n x 3 x 3  (d joints, n frames)
    I, I_new : n
"""

import numpy as np
from numba import njit

TOL = 0.000000000001


@njit(cache=True)
def _log_skew(R):
    """so(3) logarithm of a rotation R, as a 3 x 3 skew-symmetric matrix (see `so3_math.rot_log`)."""
    theta = np.arccos(0.5 * (np.trace(R) - 1.0))
    if abs(theta) < TOL or np.isnan(theta):
        return 0.5 * (R - R.T)
    return (theta / np.sin(theta)) * 0.5 * (R - R.T)


@njit(cache=True)
def _exp_skew(r):
    """SO(3) exponential of a 3 x 3 skew-symmetric matrix r (see `so3_math.rot_exp`)."""
    theta = np.linalg.norm(r, 2)
    if abs(theta) < TOL or np.isnan(theta):
        return np.eye(3)
    return np.eye(3) + (np.sin(theta) / theta) * r + ((1 - np.cos(theta)) / (theta ** 2)) * np.dot(r, r)


@njit(cache=True)
def srvt_vector(c, I):
    """SRVT of a curve in SO(3)^d in vector form, one row per frame (the last row is zero)."""
    d = c.shape[0]
    n = c.shape[1]
    q = np.zeros((n, 3 * d))
    for j in range(d):
        for i in range(n - 1):
            v = _log_skew(np.dot(c[j, i + 1], c[j, i].T)) / (I[i + 1] - I[i])
            nv = np.sqrt(np.linalg.norm(v, 2))
            if nv < TOL:
                nv = 1
            w = v / nv
            q[i, 3 * j] = -w[1, 2]
            q[i, 3 * j + 1] = w[0, 2]
            q[i, 3 * j + 2] = -w[0, 1]
    return q


@njit(cache=True)
def reparameterize_fast(I_new, I, c):
    """The curve c o phi on the new grid, with geodesic interpolation between frames (see `curves.reparameterize_reference`)."""
    d = c.shape[0]
    N = c.shape[1]
    c_new = np.zeros(c.shape)
    for jt in range(d):
        j = 0
        for i in range(N):
            phi = I_new[i]
            while not (I[j % N] <= phi <= I[(j + 1) % N]):
                j += 1
                if j > 5 * N:
                    raise Exception("Could not place t_0 <= phi < t_1 in reparameterize")
            s = (phi - I[j % N]) / (I[(j + 1) % N] - I[j % N])
            R0 = c[jt, j % N]
            R1 = c[jt, (j + 1) % N]
            c_new[jt, i] = np.dot(_exp_skew(s * _log_skew(np.dot(R1, R0.T))), R0)
    return c_new
