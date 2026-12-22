"""
Method: old DP.

The original dynamic programming search in pure Python, without Numba (based on Lystad's code).

It is kept as the reference that the compiled search in shapes/dynamic_distance.py is tested against, and as the baseline for
the running time. The one correction to the published code is the initialization of the table; `published_init=True` gives the
published behaviour.
"""

from functools import partial

from numpy import zeros, inf, array, interp, sqrt, linspace

from shapes.dynamic_distance import create_shared_parameterization, L2_metric


def dynamic(local_cost, M, depth, published_init=False):
    """
    Fill the dynamic programming cost matrix for two curves in flat vector form, using a given local cost function and search depth.
    
    Parameters
    ----------
    local_cost : callable       
        A function that computes the local cost of a DP step from (k, l) to (i, j).
    M : int
        The size of the DP grid (the number of sample points in the shared parameterization).
    depth : int
        The search-window size for the DP algorithm, limiting how far back along each axis to consider predecessors.
    published_init : bool, optional
        If True, the table is initialized as in the published code, with zeros everywhere. Every point on the first row and
        column then costs nothing, so a path can start there and skip the beginning of one curve. Default is False.

    Returns
    -------
    pointers : dict
        Maps each grid point (i, j) to its optimal predecessor (k, l).
    A : ndarray, shape (M, M)
        The filled DP cost matrix, where A[i, j] is the minimum cost to reach (i, j) from (0, 0).
        With the corrected initialization, (0, 0) is the only point with a built-in zero cost, and every
        other point on the first row and column is infinite.
    """
    A = zeros((M, M))
    if not published_init:
        A[:, :] = inf
        A[0, 0] = 0.0
    pointers = dict()

    for i in range(1, M):
        for j in range(1, M):
            min_cost = inf
            best_pred = None
            for pred in predecessors(i, j, depth):
                k, l = pred
                cost = local_cost(k, l, i, j) + A[k, l]
                if min_cost > cost:
                    min_cost = cost
                    best_pred = pred
            A[i, j] = min_cost
            pointers[(i, j)] = best_pred

    return pointers, A


def local_cost(k, l, i, j, q0, q1, I):
    """
    Compute the local cost of a DP step from (k, l) to (i, j) for two curves in flat vector form, 
    using the L2 metric between the corresponding segments of the curves.

    Expensive to call, so this is the hottest function in the whole DP run. 
    It is called O(M^2 * depth^2) times, where M is the number of sample points in the shared parameterization and depth is the search-window size.

    Parameters
    ----------
    k, l : int
        The predecessor grid point (k, l).
    i, j : int
        The current grid point (i, j).
    q0, q1 : ndarray, shape (n0, k) and (n1, k)
        The two curves in flat vector form (k-dimensional, piecewise constant between consecutive sample times).
    I : ndarray, shape (m,)
        The shared sample times for `q0`/`q1`, as returned by `create_shared_parameterization`.

    Returns
    -------
    float
        The local cost of the DP step from (k, l) to (i, j), computed as the L2 metric between the segments of `q0` and `q1` 
        corresponding to the intervals [I[k], I[i]] and [I[l], I[j]].
    """
    return L2_metric(
        q0[k:i + 1],
        sqrt((I[j] - I[l]) / (I[i] - I[k])) * q1[l:j + 1],
        I[k:i + 1],
        linspace(I[k], I[i], (j - l + 1))
    ) ** 2


def reconstruct(pointers, M, N):
    """
    Backtrack through the DP `pointers` to recover the optimal path from (0, 0) to (M, N).

    Parameters
    ----------
    pointers : dict
        Maps each grid point to its optimal predecessor, as returned by
        `dynamic`.
    M, N : int
        The grid point to backtrack from (typically the last point of the
        grid, i.e. `M == N == grid size - 1`).

    Returns
    -------
    list of (int, int)
        The optimal path through the grid, from (0, 0) to (M, N), in
        forward order.

    Raises
    ------
    ValueError
        If no finite-cost path reaches some point on the way back to
        (0, 0) -- `depth` was too small for how much the two curves need
        to be stretched relative to each other near that point.
    """
    path = [(M, N)]
    while path[-1] in pointers:
        pred = pointers[path[-1]]
        if pred is None:
            raise ValueError(
                f"No finite-cost alignment reaches grid point {path[-1]} -- "
                "depth is too small for how much these two curves need to "
                "be stretched here. Try a larger depth."
            )
        path.append(pred)

    path.reverse()
    return path


def predecessors(i, j, depth):
    """
    Generate all candidate predecessor grid points (k, l) for a given grid point (i, j), within a specified search depth.

    Parameters
    ----------
    i, j : int
        The current grid point.
    depth : int
        How far back along each axis to search for predecessors.

    Yields
    ------
    (int, int)
        Each candidate predecessor grid point (k, l).
    """
    for k in range(max(0, i - depth), i):
        for l in range(max(0, j - depth), j):
            yield (k, l)


def find_optimal_diffeomorphism_reference(q0, q1, I0, I1, depth, published_init=False):
    """
    The original pure-Python version of `shapes.dynamic_distance.find_optimal_diffeomorphism`. Very slow (minutes to an hour per pair at
    depth 9); kept as the reference that `find_optimal_diffeomorphism` is tested against.

    Find the optimal reparameterization of one curve onto another, using
    dynamic programming to minimize the L2 metric between the two curves in flat vector form.

    Parameters
    ----------
    q0, q1 : ndarray, shape (n0, k) and (n1, k)
        The two curves in flat vector form to align. `q0` is held fixed;
        the returned reparameterization applies to `q1`.
    I0, I1 : ndarray, shape (n0,) and (n1,)
        The corresponding sample times for `q0`/`q1`.
    depth : int
        Search-window size passed to `dynamic`/`predecessors`.
    published_init : bool, optional
        Passed to `dynamic`.

    Returns
    -------
    ndarray, shape (n1,)
        `I1_new`: the new sample times phi(I1), i.e. the optimal
        reparameterization of `q1`'s original timestamps.
    """
    I, q0_new, q1_new = create_shared_parameterization(q0, q1, I0, I1)
    M = I.shape[0]
    local_cost_partial = partial(local_cost, q0=q0_new, q1=q1_new, I=I)

    pointers, A = dynamic(local_cost_partial, M, depth, published_init)
    path = reconstruct(pointers, M - 1, M - 1)

    # Construct reparametrization
    x = array([p[0] for p in path]) / float(M - 1)
    y = array([p[1] for p in path]) / float(M - 1)

    return interp(I1, x, y)
