"""Known-solution test at the settings used in the results: 29 motions, four warps; DP D=5 and 9, DL with and without smoothing."""
import os, sys, time
for v in ["OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
from common import *
os.chdir(REPO)
import multiprocessing as mp
import torch
from shapes import curves
from shapes.dynamic_distance import find_optimal_diffeomorphism
from shapes.dp_study import known_warp_pair, piecewise_linear
from deeplearning import study
from deeplearning.optimal_phi import find_optimal_diffeomorphism_dl
from tests.compute_paper_figures import paper_phi, paper_problem

def job(args):
    kind, anim, a, method = args
    if kind == "paper": pair, exact = paper_problem(anim), paper_phi
    else: pair, exact = known_warp_pair(anim, a, 1.0)
    c0, c1, I0, I1, q0, q1 = pair
    t = np.linspace(0, 1, 2001)
    t0 = time.perf_counter()
    if method.startswith("DP"):
        D = int(method[2:])
        phi = find_optimal_diffeomorphism(q0, q1, I0, I1, D)
        secs = time.perf_counter() - t0
        val = np.interp(t, I1, phi)
    else:
        sm = (41, 11, 3, 1) if method == "DL" else (1,)
        phi, net = find_optimal_diffeomorphism_dl(q0, q1, I0, I1, smoothing=sm, return_network=True)
        secs = time.perf_counter() - t0
        val = study.network_warp(net)(t)[0]
        phi = np.clip(phi, 0, 1)
    ex = np.clip(exact(I1)[0], 0, 1)
    dist = lambda p: float(curves.distance(c0, curves.reparameterize(np.clip(p, 0, 1), I1, c1), I0=I0, I1=I1))
    return dict(kind=kind, anim=anim, strength=a, method=method, max_error=float(np.abs(val - exact(t)[0]).max()),
                max_error_frames=float(np.abs(phi - exact(I1)[0]).max()), distance=dist(phi), distance_exact=dist(ex), identity=dist(I1), seconds=secs)

def init():
    torch.set_num_threads(1)

if __name__ == "__main__":
    warps = [("sine", 0.3), ("sine", 0.5), ("sine", 0.8), ("paper", 0.0)]
    jobs = [(k, i, a, m) for k, a in warps for i in ids for m in ["DP5", "DP9", "DL", "DLnone"]]
    OUT_FILE = DRAFT_RESULTS / "known.csv"
    assert not OUT_FILE.exists(), f"{OUT_FILE} exists already; move it first"
    with mp.Pool(8, initializer=init) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    pd.DataFrame(rows).to_csv(OUT_FILE, index=False)
    print("written", len(rows))
