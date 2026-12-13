"""
Times DP, DL and the signature method under the same conditions. No file of the methods is changed. Run from the repo root:

    python -m tests.compute_timing_study quick      # the 7 quick configurations, three times each
    python -m tests.compute_timing_study slow       # the 3 slow configurations, once each
    python -m tests.compute_timing_study python     # DP D=5 with the original pure-Python code, once

The rules, fixed before the first run:

    data         all 406 pairs of the 29 animations, in the same order and direction for every method
    processes    8 worker processes, each limited to one thread
    run          every run (one configuration, once) is a fresh Python process, and runs are made one at a time,
                 with a pause of two minutes between them. In each round of the quick set the order is rotated, so that
                 DP, DL and the signature method each start one round.
    compute      from the moment all workers are ready until the last of the 406 distances is there. It includes everything
                 from the rotation curves to the distances. DP: SRVT, search, reparametrization, distance. DL: the same with
                 `dl_distance`. Signature: the 29 log-signatures on the 8 workers, then the 406 distances in the main process.
    setup        the rest of the time of the process: starting Python and the workers, imports, loading the curves from the
                 cache, warming up the compiled code (DP) and PyTorch (DL), and preparing iisignature (once, shared by the
                 forked workers)
    total        setup + compute, the time of the whole process, measured from outside it

"dp_D5_r1_python" is DP with D=5 and the original pure-Python code, without Numba in any step: the SRVT
(`so3_math.SRVT`), the search (`find_optimal_diffeomorphism_reference`), the reparametrization (`reparameterize_reference`)
and the distance. It is the baseline for the speed-up of the compiled DP ("dp_D5_r1").

DP with a refinement r > 1 splits every frame interval into r equal parts, as in shapes/dp_study.py.
The level-4 signature uses the option "S" of iisignature, as in tests/compute_sig_study.py.

Results: data/results/timing_runs.csv (one row per run) and timing_units.csv (every pair or log-signature, with the distances).
A run that is already in timing_runs.csv is not made again.
"""

import os

for _name in ["OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[_name] = "1"          # one thread per process; set before numpy is imported, and inherited by the workers

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import ANIMATIONS, paths_for
from shapes.mocap_io import load_curve

PROCESSES = 8
PAUSE = 120
RUNS_FILE = "data/results/timing_runs.csv"
UNITS_FILE = "data/results/timing_units.csv"
DL_SMOOTHING = (41, 11, 3, 1)

CONFIGS = {
    "dp_D5_r1": dict(method="DP", D=5, r=1),
    "dp_D5_r1_python": dict(method="DP-python", D=5, r=1),
    "dp_D9_r1": dict(method="DP", D=9, r=1),
    "dp_D15_r1": dict(method="DP", D=15, r=1),
    "dp_D5_r4": dict(method="DP", D=5, r=4),
    "dp_D9_r4": dict(method="DP", D=9, r=4),
    "dp_D15_r4": dict(method="DP", D=15, r=4),
    "dl_K1024": dict(method="DL", L=10, M=15, K=1024),
    "dl_K4096": dict(method="DL", L=10, M=15, K=4096),
    "dl_L3_M3": dict(method="DL", L=3, M=3, K=1024),
    "dl_L5_M5": dict(method="DL", L=5, M=5, K=1024),
    "sig_k3": dict(method="Signature", level=3),
    "sig_k4": dict(method="Signature", level=4),
}
# the order of the three rounds: the same cycle, started with DP, with DL and with the signature method
_CYCLE = ["dp_D5_r1", "dl_K1024", "sig_k3", "dp_D9_r1", "dl_K4096", "dp_D15_r1", "dp_D5_r4"]
QUICK_ROUNDS = [_CYCLE[start:] + _CYCLE[:start] for start in (0, 1, 2)]
SLOW = ["dp_D9_r4", "sig_k4", "dp_D15_r4"]          # the one most likely to run out of memory last

_STATE = {}


def all_curves():
    return {a: load_curve(a, *paths_for(a)) for a in sorted(ANIMATIONS)}


def refine_srvt(q, I, parts):
    """The same as `shapes.dp_study.refine_srvt` (not imported from there, since that module also loads PyTorch)."""
    if parts == 1:
        return q, I
    I_fine = np.linspace(0, 1, (len(I) - 1) * parts + 1)
    return np.concatenate((np.repeat(q[:-1], parts, axis=0), q[-1:])), I_fine


def dp_distance(c0, c1, D, r):
    """As `curves.dynamic_distance`, with the SRVTs on a grid refined r times for the search."""
    from shapes import curves
    from shapes.dynamic_distance import find_optimal_diffeomorphism
    I0, I1 = np.linspace(0, 1, c0.shape[1]), np.linspace(0, 1, c1.shape[1])
    q0, q1 = curves.srvt_vectors(c0, I0), curves.srvt_vectors(c1, I1)
    (a, J0), (b, J1) = refine_srvt(q0, I0, r), refine_srvt(q1, I1, r)
    phi = find_optimal_diffeomorphism(a, b, J0, J1, D)[::r]
    return float(curves.distance(c0, curves.reparameterize(np.clip(phi, 0, 1), I1, c1), I0=I0, I1=I1))


def dp_distance_python(c0, c1, D):
    """As `dp_distance` with r = 1, but every step uses the original pure-Python code (no Numba)."""
    from shapes import curves
    from shapes.so3_math import SRVT, skew_to_vector
    from shapes.dynamic_distance import find_optimal_diffeomorphism_reference, L2_metric
    I0, I1 = np.linspace(0, 1, c0.shape[1]), np.linspace(0, 1, c1.shape[1])
    q0, q1 = skew_to_vector(SRVT(c0, I0)), skew_to_vector(SRVT(c1, I1))
    phi = find_optimal_diffeomorphism_reference(q0, q1, I0, I1, D)
    c1_new = curves.reparameterize_reference(np.clip(phi, 0, 1), I1, c1)
    return float(L2_metric(q0, skew_to_vector(SRVT(c1_new, I1)), I0, I1))


def pair_distance(config, c0, c1):
    if config["method"] == "DP":
        return dp_distance(c0, c1, config["D"], config["r"])
    if config["method"] == "DP-python":
        return dp_distance_python(c0, c1, config["D"])
    from deeplearning.distance import dl_distance
    return float(dl_distance(c0, c1, layers=config["L"], functions=config["M"], k=config["K"], max_iter=500,
                             smoothing=DL_SMOOTHING))


def init_pair_worker(config, ready):
    """Loads the curves and runs a small problem, so that nothing is compiled or loaded for the first time while timed."""
    import warnings
    warnings.filterwarnings("ignore", message="Converting a tensor with requires_grad")
    warnings.filterwarnings("ignore", message="invalid value encountered in arccos")
    if config["method"] == "DL":
        import torch
        torch.set_num_threads(1)
    _STATE.update(config=config, curves=all_curves())
    ids = sorted(ANIMATIONS)
    small = [np.ascontiguousarray(_STATE["curves"][i][:, :20]) for i in ids[:2]]     # contiguous, like the full curves
    pair_distance(config, *small)
    ready.wait()


def pair_job(ids):
    t0 = time.perf_counter()
    distance = pair_distance(_STATE["config"], _STATE["curves"][ids[0]], _STATE["curves"][ids[1]])
    return dict(unit="pair", id1=ids[0], id2=ids[1], seconds=time.perf_counter() - t0, distance=distance)


def init_signature_worker(ready):
    ready.wait()


def signature_job(anim):
    import iisignature
    from shapes.log_signature_distance import integrated_path
    t0 = time.perf_counter()
    vector = iisignature.logsig(integrated_path(_STATE["curves"][anim]), _STATE["prepared"], *_STATE["options"])
    np.save(_STATE["cache"] / f"{anim}.npy", vector)      # level 4 is too large to send back through a pipe comfortably
    return dict(unit="signature", id1=anim, id2=anim, seconds=time.perf_counter() - t0, distance=np.nan)


def run_pairs(config, pairs):
    context = mp.get_context("spawn")
    ready = context.Barrier(PROCESSES + 1)
    with context.Pool(PROCESSES, initializer=init_pair_worker, initargs=(config, ready)) as pool:
        ready.wait(timeout=900)
        t0 = time.perf_counter()
        rows = list(pool.imap_unordered(pair_job, pairs, chunksize=1))
        compute = time.perf_counter() - t0
    return rows, compute


def run_signature(config, pairs):
    import iisignature
    from shapes.log_signature_distance import normalized_linear_distance
    level = config["level"]
    options = ("S",) if level >= 4 else ()
    with tempfile.TemporaryDirectory() as cache:
        _STATE.update(curves=all_curves(), options=options, cache=Path(cache),
                      prepared=iisignature.prepare(23 * 3, level, *options))
        context = mp.get_context("fork")            # the workers share what iisignature has prepared
        ready = context.Barrier(PROCESSES + 1)
        with context.Pool(PROCESSES, initializer=init_signature_worker, initargs=(ready,)) as pool:
            ready.wait(timeout=900)
            t0 = time.perf_counter()
            rows = list(pool.imap_unordered(signature_job, sorted(ANIMATIONS), chunksize=1))
            vectors = {a: np.load(Path(cache) / f"{a}.npy") for a in sorted(ANIMATIONS)}
            for id1, id2 in pairs:
                t1 = time.perf_counter()
                distance = float(normalized_linear_distance(vectors[id1], vectors[id2]))
                rows.append(dict(unit="distance", id1=id1, id2=id2, seconds=time.perf_counter() - t1, distance=distance))
            compute = time.perf_counter() - t0
    return rows, compute


def single_run(name, n_pairs, out_json):
    """One configuration, once, in this process. Writes what `orchestrate` needs to `out_json`."""
    config = CONFIGS[name]
    pairs = list(combinations(sorted(ANIMATIONS), 2))[:n_pairs]
    runner = run_signature if config["method"] == "Signature" else run_pairs
    rows, compute = runner(config, pairs)
    Path(out_json).write_text(json.dumps(dict(compute=compute, rows=rows)))


def timed_subprocess(name, n_pairs):
    """Runs `single_run` in a fresh Python process and times the whole process."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "run.json"
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-m", "tests.compute_timing_study", "single", name,
                        "--pairs", str(n_pairs), "--json", str(out)], check=True)
        total = time.perf_counter() - t0
        result = json.loads(out.read_text())
    return total, result["compute"], result["rows"]


def append(rows, file):
    pd.DataFrame(rows).to_csv(file, mode="a", header=not Path(file).exists(), index=False)


def orchestrate(rounds):
    """`rounds` is a list of (repeat number, list of configuration names)."""
    done = set()
    if Path(RUNS_FILE).exists():
        previous = pd.read_csv(RUNS_FILE)
        done = set(zip(previous.config, previous.repeat))
    jobs = [(repeat, name) for repeat, names in rounds for name in names if (name, repeat) not in done]
    print(f"{len(jobs)} runs to make", flush=True)
    for n, (repeat, name) in enumerate(jobs, start=1):
        if n > 1:
            time.sleep(PAUSE)
        load = os.getloadavg()[0]
        started = datetime.now().isoformat(timespec="seconds")
        print(f"[{n}/{len(jobs)}] {name}, repeat {repeat}, started {started}, load {load:.1f}", flush=True)
        total, compute, units = timed_subprocess(name, 406)
        # the units are written first, so that a run in timing_runs.csv always has its units
        append([dict(config=name, repeat=repeat, **u) for u in units], UNITS_FILE)
        empty = {k: "" for k in ["D", "r", "L", "M", "K", "level"]}     # so that every row has the same columns
        append([{**empty, "config": name, "repeat": repeat, **CONFIGS[name], "processes": PROCESSES,
                 "compute_seconds": compute, "setup_seconds": total - compute, "total_seconds": total,
                 "started": started, "load_before": load}], RUNS_FILE)
        print(f"      compute {compute:.1f} s, setup {total - compute:.1f} s", flush=True)
    print("all runs done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["quick", "slow", "single", "python"])
    ap.add_argument("config", nargs="?")
    ap.add_argument("--pairs", type=int, default=406)
    ap.add_argument("--json")
    args = ap.parse_args()
    if args.what == "single":
        single_run(args.config, args.pairs, args.json)
    elif args.what == "python":
        orchestrate([(1, ["dp_D5_r1_python"])])
    elif args.what == "quick":
        orchestrate([(i + 1, names) for i, names in enumerate(QUICK_ROUNDS)])
    else:
        orchestrate([(1, SLOW)])
