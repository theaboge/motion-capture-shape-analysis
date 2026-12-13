"""Reference (pure Python) against compiled DP, D=5, same pairs, one process, one thread. Writes results/bench_dp.csv."""
import os, sys, time
for v in ["OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
from common import DRAFT_RESULTS
import numpy as np, pandas as pd
from itertools import combinations
from shapes import dynamic_distance as dd, curves
from shapes.mocap_io import load_curve
from shapes.so3_math import SRVT, skew_to_vector
from dataset import ANIMATIONS, paths_for

D = 5
OUT_FILE = DRAFT_RESULTS / "bench_dp.csv"
assert not OUT_FILE.exists(), f"{OUT_FILE} exists already; move it first"
cur = {i: load_curve(i, *paths_for(i)) for i in sorted(ANIMATIONS)}
def qI(i):
    I = np.linspace(0, 1, cur[i].shape[1]); return skew_to_vector(SRVT(cur[i], I)), I
n = {i: cur[i].shape[1] for i in cur}
pairs = sorted(combinations(sorted(ANIMATIONS), 2), key=lambda p: len(np.unique(np.r_[np.linspace(0,1,n[p[0]]), np.linspace(0,1,n[p[1]])])))
M = np.array([len(np.unique(np.r_[np.linspace(0,1,n[a]), np.linspace(0,1,n[b])])) for a, b in pairs])
chosen = [pairs[int(round(f * (len(pairs) - 1)))] for f in (0.1, 0.3, 0.5, 0.7, 0.9)]
print("grid sizes: min", M.min(), "median", int(np.median(M)), "max", M.max(), flush=True)
# compile once, outside the timings
q0, I0 = qI(chosen[0][0]); q1, I1 = qI(chosen[0][1])
dd.find_optimal_diffeomorphism(q0, q1, I0, I1, D)
rows = []
for a, b in chosen:
    q0, I0 = qI(a); q1, I1 = qI(b)
    t = time.perf_counter(); fast = dd.find_optimal_diffeomorphism(q0, q1, I0, I1, D); tf = time.perf_counter() - t
    fasts = []
    for _ in range(3):
        t = time.perf_counter(); dd.find_optimal_diffeomorphism(q0, q1, I0, I1, D); fasts.append(time.perf_counter() - t)
    tf = float(np.median(fasts))
    t = time.perf_counter(); ref = dd.find_optimal_diffeomorphism_reference(q0, q1, I0, I1, D); tr = time.perf_counter() - t
    d = lambda phi: curves.distance(cur[a], curves.reparameterize(phi, I1, cur[b]), I0=I0, I1=I1)
    m = len(np.unique(np.r_[I0, I1]))
    rows.append(dict(id1=a, id2=b, n0=n[a], n1=n[b], M=m, t_ref=tr, t_fast=tf, ratio=tr / tf, d_ref=d(ref), d_fast=d(fast), max_dphi=float(np.abs(ref - fast).max())))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT_FILE, index=False)
print("done", flush=True)
