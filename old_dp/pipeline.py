"""
Method: old DP.

The whole old pipeline for one pair of curves: SRVT, search, reparametrization and distance, all in pure Python.

The steps are the same as in the compiled pipeline (`shapes.curves.dynamic_distance`):

                        old DP                                  DP
    SRVT                shapes.so3_math.SRVT                    shapes.fast_rotations.srvt_vector
    search              old_dp.dynamic_programming              shapes.dynamic_distance
    reparametrization   shapes.curves.reparameterize_reference  shapes.fast_rotations.reparameterize_fast
    distance            shapes.dynamic_distance.L2_metric       shapes.dynamic_distance.L2_metric
"""

from numpy import clip, linspace

from shapes import curves
from shapes.dynamic_distance import L2_metric
from shapes.so3_math import SRVT, skew_to_vector
from old_dp.dynamic_programming import find_optimal_diffeomorphism_reference


def old_dp_distance(c0, c1, depth=9, published_init=False):
    """
    The DP distance between two curves in SO(3)^d, computed with the old code. c0 is held fixed and c1 is reparametrized.

    Parameters
    ----------
    c0, c1 : ndarray, shape (d, n, 3, 3)
        Multi-joint curves of rotation matrices.
    depth : int, optional
        The search depth D. Default is 9.
    published_init : bool, optional
        If True, the table of the search is initialized with zeros, as in the published code. Default is False.

    Returns
    -------
    float
        The distance. Very slow: minutes to an hour for one pair at depth 9.
    """
    I0, I1 = linspace(0, 1, c0.shape[1]), linspace(0, 1, c1.shape[1])
    q0, q1 = skew_to_vector(SRVT(c0, I0)), skew_to_vector(SRVT(c1, I1))
    phi = find_optimal_diffeomorphism_reference(q0, q1, I0, I1, depth, published_init)
    c1_new = curves.reparameterize_reference(clip(phi, 0, 1), I1, c1)
    return float(L2_metric(q0, skew_to_vector(SRVT(c1_new, I1)), I0, I1))
