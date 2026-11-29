"""
Runs the study of the signature method and saves the results in data/results/sig_study_*.csv. No file of the method is changed:
the log-signatures and distances are computed as in shapes/log_signature_distance.py, and only the level N and the input
curves are varied. The tests use the same pairs, grid refinements and known warps as the DP and DL studies. The figures are
made in notebooks/comparison.ipynb.

    python compute_sig_study.py 3                 # levels 1-3, with the grid refinement test
    python compute_sig_study.py 4 --cache DIR     # levels 1-4 (slow to set up; the vectors need about 2.5 GB in DIR)
    python compute_sig_study.py 3 --path xc       # the same tests with the signature of x_c, saved in sig_study_xc_*.csv

--path chooses what the log-signature is taken of, as in compute_signatures.py: "q" (the default), the right-logarithmic
derivative, or "xc", its integral x_c. The two need separate cache directories.

A truncated log-signature starts with all lower levels, so one run at level N gives every level up to N. Level 4 uses the
option 'S' of iisignature (log-signature through the signature), which gives the same numbers as the default at level 3.
"""

import argparse
import multiprocessing as mp
import os
import tempfile
import time
from itertools import combinations
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")     # one thread per process, as in the DL study

import iisignature
import numpy as np
import pandas as pd

from tests.compute_dl_study import STUDY_PAIRS, KNOWN_WARPS
from tests.compute_dp_study import REFINES, FRAMES
from tests.compute_paper_figures import MOTIONS, paper_problem
from dataset import ANIMATIONS, paths_for
from shapes.dp_study import known_warp_pair
from shapes.log_signature_distance import normalized_linear_distance, integrated_path
from shapes.mocap_io import load_curve
from shapes.so3_math import interpolate, right_log, skew_to_vector

DISTANCES_FILE = "data/results/sig_study{}_distances_level{}.csv"
NORMS_FILE = "data/results/sig_study{}_norms_level{}.csv"
# for each choice of path: the end of the file names, and the results of the method that level 3 must reproduce
VERSIONS = {"q": ("", "data/results/signatures.csv"), "xc": ("_xc", "data/results/signatures_xc.csv")}
DIM = 23 * 3

_SHARED = {}          # set in the main process before the workers are forked, so that they share it


def level_sizes(N, d=DIM):
    """Number of log-signature coordinates of each level 1..N (Witt's formula, for N <= 4)."""
    return [d, (d ** 2 - d) // 2, (d ** 3 - d) // 3, (d ** 4 - d ** 2) // 4][:N]


def path_of(curve, path="q"):
    """
    The points that the method gives to iisignature, as in `curve_log_signature` (path="q") or in
    `curve_log_signature_integrated` (path="xc").
    """
    if path == "xc":
        return integrated_path(curve)
    return skew_to_vector(right_log(curve, np.linspace(0, 1, curve.shape[1])))


def refine_curve(curve, parts):
    """The same piecewise geodesic curve with every frame interval split into `parts` equal parts."""
    n = curve.shape[1]
    out = [[interpolate(joint[k], joint[k + 1], s / parts) for k in range(n - 1) for s in range(parts)] + [joint[-1]]
           for joint in curve]
    return np.array(out)


def curve_paths(N, path="q"):
    """The path of every curve in the study, by key."""
    animation = {a: load_curve(a, *paths_for(a)) for a in sorted(ANIMATIONS)}
    paths = {("animation", a): path_of(c, path) for a, c in animation.items()}
    for a, strength in KNOWN_WARPS:
        for frames in FRAMES:                       # c1 = c0 o psi, as in the DP study
            paths[("known", a, strength, frames)] = path_of(known_warp_pair(a, strength, frames)[0][1], path)
    for a in MOTIONS:                               # the phi of Celledoni et al., as in the figures for DL and DP
        paths[("paper", a)] = path_of(paper_problem(a)[0], path)
    if N <= 3:                                      # the grid refinement of the DP study
        for a in sorted({i for pair in STUDY_PAIRS for i in pair}):
            for r in REFINES[1:]:
                paths[("fine", a, r)] = path_of(refine_curve(animation[a], r), path)
    return paths


def file_of(key):
    return _SHARED["cache"] / ("_".join(map(str, key)) + ".npy")


def log_signature_worker(key):
    path = _SHARED["paths"][key]
    s, options = _SHARED["prepared"], _SHARED["options"]
    np.save(file_of(key), iisignature.logsig(path, s, *options))
    return key


def distance_rows(kind, key_a, key_b, N, vectors, **info):
    """The distance with every truncation level k <= N, and with level k alone."""
    a, b = vectors(key_a), vectors(key_b)
    ends = np.cumsum(level_sizes(N))
    rows = []
    for k, end in enumerate(ends, start=1):
        start = 0 if k == 1 else ends[k - 2]
        rows.append(dict(kind=kind, **info, k=k, d=float(normalized_linear_distance(a[:end], b[:end])),
                         d_level=float(normalized_linear_distance(a[start:end], b[start:end]))))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("level", type=int, choices=[2, 3, 4])
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--cache", help="directory for the log-signatures (default: a temporary one)")
    ap.add_argument("--path", choices=list(VERSIONS), default="q", help="what the signature is taken of")
    args = ap.parse_args()
    N = args.level
    suffix, results_file = VERSIONS[args.path]

    cache = Path(args.cache or tempfile.mkdtemp())
    cache.mkdir(parents=True, exist_ok=True)
    paths = curve_paths(N, args.path)
    print(f"{len(paths)} curves", flush=True)

    t0 = time.perf_counter()
    options = ("S",) if N == 4 else ()
    prepared = iisignature.prepare(DIM, N, *options)
    print(f"iisignature prepared for level {N} after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    _SHARED.update(paths=paths, prepared=prepared, options=options, cache=cache)

    pending = [k for k in paths if not file_of(k).exists()]
    with mp.get_context("fork").Pool(args.processes) as pool:
        for n, _ in enumerate(pool.imap_unordered(log_signature_worker, pending), start=1):
            if n % 20 == 0 or n == len(pending):
                print(f"log-signatures: {n}/{len(pending)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    kept = {}

    def vectors(key):
        if key[0] != "animation":
            return np.load(file_of(key))
        if key not in kept:
            kept[key] = np.load(file_of(key))
        return kept[key]

    ids = sorted(ANIMATIONS)
    sizes = level_sizes(N)
    norms = []
    for a in ids:
        v = vectors(("animation", a))
        assert len(v) == sum(sizes)
        for k, part in enumerate(np.split(v, np.cumsum(sizes)[:-1]), start=1):
            norms.append(dict(anim=a, level=k, coordinates=len(part), norm=float(np.linalg.norm(part))))
    pd.DataFrame(norms).to_csv(NORMS_FILE.format(suffix, N), index=False)

    rows = []
    for a, b in combinations(ids, 2):
        rows += distance_rows("pair", ("animation", a), ("animation", b), N, vectors, id1=a, id2=b, r=1)
    print("all pairs done", flush=True)
    for a, strength in KNOWN_WARPS:
        for frames in FRAMES:
            rows += distance_rows("known", ("animation", a), ("known", a, strength, frames), N, vectors,
                                  id1=a, id2=a, strength=strength, frames=frames, r=1)
    for a in MOTIONS:
        rows += distance_rows("paper", ("animation", a), ("paper", a), N, vectors, id1=a, id2=a, r=1)
    if N <= 3:
        for a, b in STUDY_PAIRS:
            for r in REFINES[1:]:
                rows += distance_rows("fine", ("fine", a, r), ("fine", b, r), N, vectors, id1=a, id2=b, r=r)
    out = pd.DataFrame(rows)
    out.to_csv(DISTANCES_FILE.format(suffix, N), index=False)

    # The level used in the results must be reproduced.
    if N >= 3:
        saved = pd.read_csv(results_file)
        both = out[(out.kind == "pair") & (out.k == 3)].merge(saved, on=["id1", "id2"])
        difference = (both.d - both.signature_distance).abs().max()
        print(f"level 3 against {Path(results_file).name}: {len(both)} pairs, largest difference {difference:.1e}", flush=True)
    print(f"done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
