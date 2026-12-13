"""How the time of one DP distance divides between the search and the rest (SRVT, resampling, distance). One process, one thread."""
import os, sys, time
for v in ["OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
from common import *
from itertools import combinations
from shapes import curves, dynamic_distance as dd
from shapes.mocap_io import load_curve
from shapes.so3_math import SRVT, skew_to_vector
from dataset import paths_for
pairs = list(combinations(ids, 2))[::14]
rows = []
for k, (a, b) in enumerate([pairs[0]] + pairs):
    c0, c1 = load_curve(a, *paths_for(a)), load_curve(b, *paths_for(b))
    I0, I1 = np.linspace(0, 1, c0.shape[1]), np.linspace(0, 1, c1.shape[1])
    t0 = time.perf_counter(); q0, q1 = skew_to_vector(SRVT(c0, I0)), skew_to_vector(SRVT(c1, I1))
    t1 = time.perf_counter(); phi = dd.find_optimal_diffeomorphism(q0, q1, I0, I1, 5)
    t2 = time.perf_counter(); c1n = curves.reparameterize(phi, I1, c1); d = curves.distance(c0, c1n, I0=I0, I1=I1)
    t3 = time.perf_counter()
    if k: rows.append((t1 - t0, t2 - t1, t3 - t2))
r = np.array(rows); tot = r.sum()
print(len(r), "pairs; shares: srvt %.2f search %.2f resample+distance %.2f; median per pair srvt %.3f search %.3f rest %.3f total %.3f" % (*(r.sum(0) / tot), *np.median(r, 0), np.median(r.sum(1))))
