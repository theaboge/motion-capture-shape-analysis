"""DL at the settings of the results, all 406 pairs with logging, and an L/M sweep on the 16 study pairs with widths 41-11-3-1."""
import os, sys, json
for v in ["OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
from common import *
os.chdir(REPO)
import multiprocessing as mp
from itertools import combinations
from deeplearning import study
OUT = DRAFT_RESULTS
SIZES = [1, 3, 5, 10, 15, 20]

def job(args):
    tag, L, M, a, b = args
    r = study.solve(dict(layers=L, functions=M, smoothing=(1,) if tag == "nosmooth" else (41, 11, 3, 1)), a, b)
    reasons = [s["reason"] for s in r["stages"]]
    return dict(tag=tag, L=L, M=M, id1=a, id2=b, distance=r["distance"], E=r["E"], E_id=r["E_id"], E_checked=r["E_checked"],
                n_iter=r["n_iter"], n_eval=r["n_eval"], reasons=json.dumps(reasons), stage_iter=json.dumps([s["n_iter"] for s in r["stages"]]),
                projections=r["projections"], layers_on_bound=r["layers_on_bound"], frac_flat=r["frac_flat"], max_dphi=r["max_dphi"],
                mass_k=r["mass_k"], search_seconds=r["search_seconds"], seconds=r["seconds"])

if __name__ == "__main__":
    assert not (OUT / "dlruns.csv").exists(), f"{OUT / 'dlruns.csv'} exists already; move it first"
    sw = pd.read_csv(RES / "dl_study_sweeps.csv")
    study_pairs = sorted(set(zip(sw.id1, sw.id2)))
    jobs = [("main", 10, 15, a, b) for a, b in combinations(ids, 2)]
    jobs += [("nosmooth", 10, 15, a, b) for a, b in combinations(ids, 2)]
    jobs += [("sweep", L, M, int(a), int(b)) for L in SIZES for M in SIZES for a, b in study_pairs]
    with mp.Pool(8, initializer=study._init_worker) as pool:
        rows = []
        for n, row in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
            rows.append(row)
            if n % 100 == 0 or n == len(jobs):
                pd.DataFrame(rows).to_csv(OUT / "dlruns.csv", index=False); print(n, "of", len(jobs), flush=True)
