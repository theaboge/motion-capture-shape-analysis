"""Two checks: (1) the published zero initialisation of the DP table, (2) one common norm in the SRVT. Writes results/variants.csv."""
import os, sys
for v in ["OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
from common import *
import multiprocessing as mp
from itertools import combinations
from numba import njit
from numpy import zeros, full, inf, int32, array, interp, linspace, sqrt
from shapes import curves, dynamic_distance as dd
from shapes.mocap_io import load_curve
from shapes.so3_math import SRVT, skew_to_vector, right_log
from dataset import paths_for

@njit
def dynamic_zero(G, n0, n1, I, depth):
    M = I.shape[0]
    A = zeros((M, M)); P = full((M, M, 2), -1, dtype=int32)
    for i in range(1, M):
        for j in range(1, M):
            best = inf; bk = -1; bl = -1
            for k in range(max(0, i - depth), i):
                for l in range(max(0, j - depth), j):
                    c = dd.segment_cost(G, n0, n1, I, k, l, i, j) + A[k, l]
                    if best > c:
                        best = c; bk = k; bl = l
            A[i, j] = best; P[i, j, 0] = bk; P[i, j, 1] = bl
    return A, P

def phi_zero(q0, q1, I0, I1, depth):
    I, a, b = dd.create_shared_parameterization(q0, q1, I0, I1); M = len(I)
    A, P = dynamic_zero(a @ b.T, (a ** 2).sum(1), (b ** 2).sum(1), I, depth)
    path = [(M - 1, M - 1)]
    while path[-1][0] > 0 and path[-1][1] > 0:
        k, l = P[path[-1]]; path.append((int(k), int(l)))
    path = path[::-1]
    return interp(I1, array([p[0] for p in path]) / (M - 1), array([p[1] for p in path]) / (M - 1)), path[0]

def q_joint(c, I):
    return skew_to_vector(SRVT(c, I))

def q_whole(c, I):
    q = skew_to_vector(right_log(c, I))
    nr = np.linalg.norm(q, axis=1); nr = np.where(nr < 1e-12, 1.0, nr)
    return q / np.sqrt(nr)[:, None]

cache = {}
def curve(i):
    if i not in cache: cache[i] = load_curve(i, *paths_for(i))
    return cache[i]

def job(args):
    kind, a, b, D = args
    c0, c1 = curve(a), curve(b)
    I0 = linspace(0, 1, c0.shape[1]); I1 = linspace(0, 1, c1.shape[1])
    if kind == "zero":
        q0, q1 = q_joint(c0, I0), q_joint(c1, I1)
        phi, start = phi_zero(q0, q1, I0, I1, D)
        d = curves.distance(c0, curves.reparameterize(np.clip(phi, 0, 1), I1, c1), I0=I0, I1=I1)
        return dict(kind=kind, D=D, id1=a, id2=b, distance=d, start_i=I0[0] if False else start[0], start_j=start[1], phi0=float(phi[0]))
    q0, q1 = q_whole(c0, I0), q_whole(c1, I1)
    phi = dd.find_optimal_diffeomorphism(q0, q1, I0, I1, D)
    c1n = curves.reparameterize(phi, I1, c1)
    d = dd.L2_metric(q0, q_whole(c1n, I1), I0, I1)
    return dict(kind=kind, D=D, id1=a, id2=b, distance=d, srvt_only=dd.L2_metric(q0, q1, I0, I1))

if __name__ == "__main__":
    OUT_FILE = DRAFT_RESULTS / "variants.csv"
    assert not OUT_FILE.exists(), f"{OUT_FILE} exists already; move it first"
    pairs = list(combinations(ids, 2))
    jobs = [(k, a, b, D) for k, D in [("zero", 9), ("zero", 5), ("whole", 5)] for a, b in pairs]
    with mp.Pool(8) as pool:
        rows = pool.map(job, jobs, chunksize=4)
    pd.DataFrame(rows).to_csv(OUT_FILE, index=False)
    print("written", len(rows))
