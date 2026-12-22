"""
Method: DLD (deep learning of diffeomorphisms; `dl` in the names).

The parameter study of DL (see experiments/dl_analysis.py), on the 16 study pairs. Run from the repository root:

    python -m experiments.compute_dl_study loss-lines    # loss against L and M, and against K, with widths 41, 11, 3, 1
    python -m experiments.compute_dl_study convergence   # L and M up to 50, with K = 1024 and 4096, widths 81, 21, 5, 1
    python -m experiments.compute_dl_study points        # K from 128 to 16384 with L = M = 10, widths 81, 21, 5, 1

The results are appended to CSV files in data/results. Runs that are already in a file are skipped, so the script can be
stopped and started again. The figures are made in results.ipynb.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import pandas as pd

from experiments import dl_analysis
from experiments.common import STUDY_PAIRS

LOSS_LINES_FILE = "data/results/dl_study_loss_lines.csv"
CONVERGENCE_FILE = "data/results/dl_study_convergence.csv"
POINTS_FILE = "data/results/dl_study_parameters.csv"

WIDTHS = (41, 11, 3, 1)                 # as in the main results
EARLIER_WIDTHS = (81, 21, 5, 1)         # the widths of the two earlier studies
SIZES = [1, 3, 5, 10, 15, 20]
CONVERGENCE_SIZES = [1, 3, 5, 10, 15, 20, 30, 40, 50]
CONVERGENCE_KS = [1024, 4096]
KS = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]


def loss_lines_configs():
    """Every combination of L and M in SIZES, and K from 256 to 4096 with L = M = 5."""
    configs = [dict(smoothing=WIDTHS, layers=L, functions=M) for L in SIZES for M in SIZES]
    return configs + [dict(smoothing=WIDTHS, layers=5, functions=5, k=k) for k in [256, 512, 2048, 4096]]


def points_configs():
    return [dict(smoothing=EARLIER_WIDTHS, k=k) for k in KS]


def convergence_configs():
    """L alone, M alone and both together, the cheapest first. So many iterations are allowed that the limit should not stop
    the larger networks."""
    sizes = {(n, 10) for n in CONVERGENCE_SIZES} | {(10, n) for n in CONVERGENCE_SIZES} | {(n, n) for n in CONVERGENCE_SIZES}
    configs = [dict(smoothing=EARLIER_WIDTHS, max_iter=2000, layers=L, functions=M, k=k)
               for k in CONVERGENCE_KS for L, M in sizes]
    return sorted(configs, key=lambda c: c["layers"] * (c["functions"] + 10) * c["k"])


def convergence_row(job):
    """One config on one study pair."""
    cfg, a, b = job
    _, _, I0, I1, q0, q1 = dl_analysis.load_pair(a, b)
    r = dl_analysis.solve(cfg, a, b)
    stages = r["stages"]
    return dict(layers=cfg["layers"], functions=cfg["functions"], k=cfg["k"], max_iter=cfg["max_iter"],
                id1=a, id2=b, E=r["E"], E_id=r["E_id"], distance=r["distance"],
                continuous=dl_analysis.continuous_distance(q0, q1, I0, I1, dl_analysis.network_warp(r["network"])),
                min_dphi=r["min_dphi"], layers_on_bound=r["layers_on_bound"],
                **{key: r[key] for key in ["E_checked", "continuous_checked", "mass_k", "mass_ref"]},
                loss_k=stages[-1]["loss"],          # the loss that L-BFGS saw at the end: unsmoothed, with the K points
                n_eval=r["n_eval"], seconds=r["seconds"], last_reason=stages[-1]["reason"],
                stages_at_limit=sum(s["reason"] in ("max iterations", "max evaluations") for s in stages))


def run_convergence(processes):
    out = Path(CONVERGENCE_FILE)
    done = set()
    if out.exists():
        done = set(map(tuple, pd.read_csv(out)[["layers", "functions", "k", "id1", "id2"]].values.tolist()))
    jobs = [(cfg, a, b) for cfg in convergence_configs() for a, b in STUDY_PAIRS]
    pending = [j for j in jobs if (j[0]["layers"], j[0]["functions"], j[0]["k"], j[1], j[2]) not in done]
    print(f"{len(pending)} runs to do ({len(done)} already in {out.name})", flush=True)
    t0 = time.perf_counter()
    with mp.Pool(processes, initializer=dl_analysis._init_worker) as pool:
        for n, row in enumerate(pool.imap_unordered(convergence_row, pending), start=1):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            if n % 25 == 0 or n == len(pending):
                print(f"{out.stem}: {n}/{len(pending)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["loss-lines", "convergence", "points"])
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()

    if args.what == "loss-lines":
        jobs = [(cfg, a, b) for cfg in loss_lines_configs() for a, b in STUDY_PAIRS]
        dl_analysis.run_jobs(jobs, LOSS_LINES_FILE, processes=args.processes)
    elif args.what == "points":
        jobs = [(cfg, a, b) for cfg in points_configs() for a, b in STUDY_PAIRS]
        dl_analysis.run_jobs(jobs, POINTS_FILE, processes=args.processes, columns=dl_analysis.CHECKED_COLUMNS)
    else:
        run_convergence(args.processes)
