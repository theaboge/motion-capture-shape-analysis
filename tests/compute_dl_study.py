"""
Runs the parameter study of the DL method (see deeplearning/study.py) and appends the results to CSV files. Runs that are already
in the file are skipped, so the script can be stopped and started again. The figures are made in notebooks/comparison.ipynb.

    python compute_dl_study.py sweeps      # every parameter, one at a time (and L x M), on the 16 study pairs
    python compute_dl_study.py all-pairs   # the setup of the thesis on all 406 pairs, with the stopping information
    python compute_dl_study.py validate    # the most promising settings on all 406 pairs
    python compute_dl_study.py continuous  # the distance over the whole curve (see study.continuous_distance), also for DP
    python compute_dl_study.py stop-points # what the loss looks like where L-BFGS stopped, on the 16 study pairs
    python compute_dl_study.py convergence # large L and M, with K = 1024 and 4096, on the study pairs and the known warps
    python compute_dl_study.py checked     # all 406 pairs with the loss and distance of study.checked_distances
    python compute_dl_study.py parameters  # the sweeps used in the notebook again, with the checked loss, and K up to 16384
    python compute_dl_study.py timing      # selected settings one at a time in one process, for reliable run times
"""

import argparse
import multiprocessing as mp
import time
from itertools import combinations
from pathlib import Path

import pandas as pd

from deeplearning import study
from dataset import ANIMATIONS

SWEEPS_FILE = "data/results/dl_study_sweeps.csv"
ALL_PAIRS_FILE = "data/results/dl_study_all_pairs.csv"
TIMING_FILE = "data/results/dl_study_timing.csv"
VALIDATION_FILE = "data/results/dl_study_validation.csv"
CONTINUOUS_FILE = "data/results/dl_study_continuous.csv"
STOP_POINTS_FILE = "data/results/dl_study_stop_points.csv"
CONVERGENCE_FILE = "data/results/dl_study_convergence.csv"
CONVERGENCE_KNOWN_FILE = "data/results/dl_study_convergence_known.csv"
CHECKED_FILE = "data/results/dl_study_checked.csv"
PARAMETERS_FILE = "data/results/dl_study_parameters.csv"
KS_LARGE = [8192, 16384]

# The 16 pairs of the tuning in explore.ipynb. They were chosen to include the pairs where DL without smoothing does worst,
# so they are harder than the data set as a whole.
STUDY_PAIRS = [(3, 6), (3, 24), (4, 6), (4, 10), (6, 8), (6, 10), (7, 13), (8, 17), (8, 25), (9, 16), (11, 13), (13, 15),
               (13, 23), (15, 16), (16, 25), (23, 24)]

VARIANTS = {"without smoothing": (1,), "with smoothing": (81, 21, 5, 1)}

TOLERANCES = [1e-6, 1e-8, 1e-12, 0.0]
MAX_ITERS = [50, 100, 250, 1000, 2000]
SIZES = [1, 3, 5, 10, 15, 20]
KS = [128, 256, 512, 2048, 4096]
DELTAS = [1e-4, 1e-6, 1e-10, 1e-12]
MARGINS = [1e-4, 1e-3, 1e-2, 1e-1]
HISTORIES = [10, 50, 100]
WIDTHS = [(5, 1), (11, 1), (21, 1), (41, 1), (81, 1), (161, 1), (21, 5, 1), (41, 11, 3, 1), (161, 41, 11, 3, 1),
          (81, 61, 41, 21, 11, 5, 3, 1)]

# The most promising settings of the sweeps. They are tested on all 406 pairs, most of which were not used to choose them.
CANDIDATES = {
    "S: widths 41-11-3-1":                dict(smoothing=(41, 11, 3, 1)),
    "S: L=M=20":                          dict(smoothing=(81, 21, 5, 1), layers=20, functions=20),
    "S: L=M=20, widths 41-11-3-1":        dict(smoothing=(41, 11, 3, 1), layers=20, functions=20),
    "S: widths 41-11-3-1 with restarts":  dict(smoothing=(41, 11, 3, 1, 1, 1, 1)),
    "N: L=10, M=3":                       dict(smoothing=(1,), layers=10, functions=3),
    "N: L=20, M=3":                       dict(smoothing=(1,), layers=20, functions=3),
}


# The settings that are also compared with the distance over the whole curve.
CONTINUOUS = {"thesis setup": dict(smoothing=(81, 21, 5, 1)),
              **{n: CANDIDATES[n] for n in ["S: widths 41-11-3-1", "S: L=M=20", "S: L=M=20, widths 41-11-3-1"]},
              "no smoothing": dict(smoothing=(1,))}


def dp_rows(c0, c1, I0, I1, q0, q1):
    """The rows of DP: the method as it is, and with the path placed on the times of the shared grid (see study.dp_warp)."""
    rows = []
    for name, on_shared_grid in [("DP", False), ("DP, path on the shared grid", True)]:
        warp = study.dp_warp(q0, q1, I0, I1, on_shared_grid=on_shared_grid)
        d = study.curves.distance(c0, study.curves.reparameterize(warp(I1)[0], I1, c1), I0=I0, I1=I1)
        rows.append(dict(setting=name, distance=d, continuous=study.continuous_distance(q0, q1, I0, I1, warp)))
    return rows


def continuous_pair(pair):
    """Both distances for DP (depth 9) and for every setting in CONTINUOUS, on one pair."""
    c0, c1, I0, I1, q0, q1 = study.load_pair(*pair)
    rows = dp_rows(c0, c1, I0, I1, q0, q1)
    for name, cfg in CONTINUOUS.items():
        r = study.solve(cfg, *pair)
        rows.append(dict(setting=name, distance=r["distance"],
                         continuous=study.continuous_distance(q0, q1, I0, I1, study.network_warp(r["network"]))))
    return [dict(id1=pair[0], id2=pair[1], **row) for row in rows]


def run_continuous(out_csv, processes):
    """`continuous_pair` for all 406 pairs. Resumable, like study.run_jobs."""
    out_csv = Path(out_csv)
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(zip(prev.id1, prev.id2))
    pending = [p for p in combinations(sorted(ANIMATIONS), 2) if p not in done]
    print(f"{len(pending)} pairs to do ({len(done)} already in {out_csv.name})", flush=True)
    with mp.Pool(processes, initializer=study._init_worker) as pool:
        for n, rows in enumerate(pool.imap_unordered(continuous_pair, pending), start=1):
            pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            if n % 50 == 0 or n == len(pending):
                print(f"{n}/{len(pending)} pairs done", flush=True)


# The convergence test in L and M: L alone, M alone and both together, up to 50. With smoothing, and with so many iterations
# allowed that the limit should not stop the larger networks.
CONVERGENCE_SIZES = [1, 3, 5, 10, 15, 20, 30, 40, 50]
CONVERGENCE_KS = [1024, 4096]
KNOWN_WARPS = [(a, s) for a in [9, 10, 20] for s in [0.3, 0.8]]       # as in the notebook


def convergence_configs():
    """Every config of the convergence test, the cheapest first."""
    sizes = {(n, 10) for n in CONVERGENCE_SIZES} | {(10, n) for n in CONVERGENCE_SIZES} | {(n, n) for n in CONVERGENCE_SIZES}
    configs = [dict(smoothing=(81, 21, 5, 1), max_iter=2000, layers=L, functions=M, k=k) for k in CONVERGENCE_KS for L, M in sizes]
    return sorted(configs, key=lambda c: c["layers"] * (c["functions"] + 10) * c["k"])


def convergence_row(job):
    """One config on one pair of the study, or on one known warp."""
    cfg, kind, a, b = job
    row = dict(layers=cfg["layers"], functions=cfg["functions"], k=cfg["k"], max_iter=cfg["max_iter"])
    if kind == "known":
        r = study.known_warp(cfg, a, b)
        row.update(anim=a, strength=b, **{key: r[key] for key in ["max_error", "loss", "loss_exact", "distance",
                                                                  "distance_exact", "continuous", "continuous_exact",
                                                                  "loss_checked", "continuous_checked", "mass_k", "mass_ref"]})
        stages = r["stages"]
    else:
        _, _, I0, I1, q0, q1 = study.load_pair(a, b)
        r = study.solve(cfg, a, b)
        row.update(id1=a, id2=b, E=r["E"], E_id=r["E_id"], distance=r["distance"],
                   continuous=study.continuous_distance(q0, q1, I0, I1, study.network_warp(r["network"])),
                   min_dphi=r["min_dphi"], layers_on_bound=r["layers_on_bound"],
                   **{key: r[key] for key in ["E_checked", "continuous_checked", "mass_k", "mass_ref"]})
        stages = r["stages"]
    row.update(loss_k=stages[-1]["loss"],          # the loss that L-BFGS saw at the end: unsmoothed, with the K points
               n_eval=r["n_eval"], seconds=r["seconds"], last_reason=stages[-1]["reason"],
               stages_at_limit=sum(s["reason"] in ("max iterations", "max evaluations") for s in stages))
    return row


def run_resumable(jobs, out_csv, keys, processes):
    """Run `convergence_row` on the jobs that are not in the file yet, and append every result as soon as it is done."""
    out_csv = Path(out_csv)
    done = set()
    if out_csv.exists():
        done = set(map(tuple, pd.read_csv(out_csv)[["layers", "functions", "k"] + keys].values.tolist()))
    pending = [j for j in jobs if (j[0]["layers"], j[0]["functions"], j[0]["k"], j[2], j[3]) not in done]
    print(f"{len(pending)} runs to do ({len(done)} already in {out_csv.name})", flush=True)
    t0 = time.perf_counter()
    with mp.Pool(processes, initializer=study._init_worker) as pool:
        for n, row in enumerate(pool.imap_unordered(convergence_row, pending), start=1):
            pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            if n % 25 == 0 or n == len(pending):
                print(f"{out_csv.stem}: {n}/{len(pending)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def checked_pair(pair):
    """The checked loss and distances (study.checked_distances) for DP and for every setting in CONTINUOUS, on one pair."""
    c0, c1, I0, I1, q0, q1 = study.load_pair(*pair)
    warp = study.dp_warp(q0, q1, I0, I1)
    E, continuous = study.checked_distances(warp, q0, q1, I0, I1)
    rows = [dict(setting="DP", distance=study.curves.distance(c0, study.curves.reparameterize(warp(I1)[0], I1, c1), I0=I0, I1=I1),
                 E_checked=E, continuous_checked=continuous)]
    for name, cfg in CONTINUOUS.items():
        r = study.solve(cfg, *pair)
        rows.append(dict(setting=name, **{key: r[key] for key in ["distance", "E", "E_id", "E_checked", "continuous_checked",
                                                                  "mass_k", "mass_ref"]}))
    return [dict(id1=pair[0], id2=pair[1], **row) for row in rows]


def run_checked(out_csv, processes):
    """`checked_pair` for all 406 pairs. Resumable."""
    out_csv = Path(out_csv)
    done = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done = set(zip(prev.id1, prev.id2))
    pending = [p for p in combinations(sorted(ANIMATIONS), 2) if p not in done]
    print(f"{len(pending)} pairs to do ({len(done)} already in {out_csv.name})", flush=True)
    columns = ["id1", "id2", "setting", "distance", "E", "E_id", "E_checked", "continuous_checked", "mass_k", "mass_ref"]
    with mp.Pool(processes, initializer=study._init_worker) as pool:
        for n, rows in enumerate(pool.imap_unordered(checked_pair, pending), start=1):
            pd.DataFrame(rows, columns=columns).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)
            if n % 50 == 0 or n == len(pending):
                print(f"{n}/{len(pending)} pairs done", flush=True)


def one_at_a_time(smoothing):
    """The configs where one parameter differs from the setup of the thesis, for one variant."""
    base = dict(smoothing=smoothing)
    configs = [base]
    configs += [dict(base, tol=t) for t in TOLERANCES]
    configs += [dict(base, max_iter=n) for n in MAX_ITERS]
    configs += [dict(base, tol=0.0, max_iter=2000)]
    # Restart: L-BFGS is started again, with an empty memory, from where it stopped, on the unsmoothed loss.
    configs += [dict(smoothing=smoothing + (1, 1, 1))]
    configs += [dict(base, k=k) for k in KS]
    configs += [dict(base, delta=d) for d in DELTAS]
    configs += [dict(base, eps=e) for e in MARGINS]
    configs += [dict(base, history=h) for h in HISTORIES]
    return configs


def sweep_configs():
    configs = []
    for smoothing in VARIANTS.values():
        configs += one_at_a_time(smoothing)
        configs += [dict(smoothing=smoothing, layers=L, functions=M) for L in SIZES for M in SIZES]
    configs += [dict(smoothing=w) for w in WIDTHS]
    return configs


def parameter_configs():
    """
    The configs of the sweeps where L = 10, M = 10 or L = M (so not the rest of the L x M grid), and K = 8192 and 16384 to see
    whether the results level off in K.
    """
    configs = [c for c in sweep_configs()
               if 10 in (c.get("layers", 10), c.get("functions", 10)) or c.get("layers", 10) == c.get("functions", 10)]
    return configs + [dict(smoothing=s, k=k) for s in VARIANTS.values() for k in KS_LARGE]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["sweeps", "all-pairs", "validate", "continuous", "stop-points", "convergence", "checked",
                                     "parameters", "timing"])
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()

    if args.what == "sweeps":
        jobs = [(cfg, a, b) for cfg in sweep_configs() for a, b in STUDY_PAIRS]
        study.run_jobs(jobs, SWEEPS_FILE, processes=args.processes)
    elif args.what == "all-pairs":
        jobs = [(dict(smoothing=s), a, b) for s in VARIANTS.values() for a, b in combinations(sorted(ANIMATIONS), 2)]
        study.run_jobs(jobs, ALL_PAIRS_FILE, processes=args.processes)
    elif args.what == "validate":
        jobs = [(cfg, a, b) for cfg in CANDIDATES.values() for a, b in combinations(sorted(ANIMATIONS), 2)]
        study.run_jobs(jobs, VALIDATION_FILE, processes=args.processes)
    elif args.what == "continuous":
        run_continuous(CONTINUOUS_FILE, args.processes)
    elif args.what == "checked":
        run_checked(CHECKED_FILE, args.processes)
    elif args.what == "parameters":
        jobs = [(cfg, a, b) for cfg in parameter_configs() for a, b in STUDY_PAIRS]
        study.run_jobs(jobs, PARAMETERS_FILE, processes=args.processes, columns=study.CHECKED_COLUMNS)
    elif args.what == "convergence":
        known = [(cfg, "known", a, s) for cfg in convergence_configs() for a, s in KNOWN_WARPS]
        run_resumable(known, CONVERGENCE_KNOWN_FILE, ["anim", "strength"], args.processes)
        pairs = [(cfg, "pair", a, b) for cfg in convergence_configs() for a, b in STUDY_PAIRS]
        run_resumable(pairs, CONVERGENCE_FILE, ["id1", "id2"], args.processes)
    elif args.what == "stop-points":
        study._init_worker()      # one thread, as in the other runs; the number of threads changes the rounding, and so the path
        rows = [study.stop_point_test(dict(smoothing=s), a, b) for s in VARIANTS.values() for a, b in STUDY_PAIRS]
        pd.DataFrame(rows).to_csv(STOP_POINTS_FILE, index=False)
    else:
        configs = []
        for smoothing in VARIANTS.values():
            base = dict(smoothing=smoothing)
            configs += [base]
            configs += [dict(base, tol=t) for t in [1e-6, 1e-8, 1e-12]]
            configs += [dict(base, max_iter=n) for n in [50, 100, 250, 2000]]
            configs += [dict(base, k=k) for k in KS]
            configs += [dict(base, layers=n) for n in SIZES if n != 10]
            configs += [dict(base, functions=n) for n in SIZES if n != 10]
            configs += [dict(base, history=h) for h in HISTORIES]
        configs += [dict(smoothing=w) for w in WIDTHS]
        configs += list(CANDIDATES.values())
        configs += [dict(smoothing=(81, 21, 5, 1, 1, 1, 1)), dict(smoothing=(1, 1, 1, 1))]
        # Every second study pair, in one process.
        jobs = [(cfg, a, b) for a, b in STUDY_PAIRS[::2] for cfg in configs]
        study.run_jobs(jobs, TIMING_FILE, processes=1)
