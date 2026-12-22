"""
Method: signature.

The signature distance against the truncation level, for all 406 pairs. Run from the repository root:

    python -m experiments.compute_sig_study                  # levels 1-4 (slow to set up; needs about 2.5 GB in the cache)
    python -m experiments.compute_sig_study --cache DIR      # keep the log-signatures in DIR

The log-signature is taken of the path x_c, as in the results. A truncated log-signature starts with all lower levels, so one
run at level N gives every level up to N. Level 4 uses the option 'S' of iisignature (log-signature through the signature),
which gives the same numbers as the default at level 3. Writes data/results/sig_study_xc_{distances,norms}_level<N>.csv,
which are read by results.ipynb.
"""

import argparse
import multiprocessing as mp
import os
import tempfile
import time
from itertools import combinations
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")     # one thread per process

import iisignature
import numpy as np
import pandas as pd

from dataset import ANIMATIONS, paths_for
from shapes.log_signature_distance import normalized_linear_distance, integrated_path
from shapes.mocap_io import load_curve

DISTANCES_FILE = "data/results/sig_study_xc_distances_level{}.csv"
NORMS_FILE = "data/results/sig_study_xc_norms_level{}.csv"
RESULTS_FILE = "data/results/signatures_xc.csv"       # level 3 of the method, which this study must reproduce
DIM = 23 * 3

_SHARED = {}          # set in the main process before the workers are forked, so that they share it


def level_sizes(N, d=DIM):
    """Number of log-signature coordinates of each level 1..N (Witt's formula, for N <= 4)."""
    return [d, (d ** 2 - d) // 2, (d ** 3 - d) // 3, (d ** 4 - d ** 2) // 4][:N]


def log_signature_worker(anim):
    path = integrated_path(load_curve(anim, *paths_for(anim)))
    np.save(_SHARED["cache"] / f"animation_{anim}.npy", iisignature.logsig(path, _SHARED["prepared"], *_SHARED["options"]))
    return anim


def distance_rows(a, b, va, vb, N):
    """The distance with every truncation level k <= N, and with level k alone."""
    ends = np.cumsum(level_sizes(N))
    rows = []
    for k, end in enumerate(ends, start=1):
        start = 0 if k == 1 else ends[k - 2]
        rows.append(dict(kind="pair", id1=a, id2=b, r=1, k=k, d=float(normalized_linear_distance(va[:end], vb[:end])),
                         d_level=float(normalized_linear_distance(va[start:end], vb[start:end]))))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, choices=[2, 3, 4], default=4)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--cache", help="directory for the log-signatures (default: a temporary one)")
    args = ap.parse_args()
    N = args.level

    cache = Path(args.cache or tempfile.mkdtemp())
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    options = ("S",) if N == 4 else ()
    _SHARED.update(prepared=iisignature.prepare(DIM, N, *options), options=options, cache=cache)
    print(f"iisignature prepared for level {N} after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    ids = sorted(ANIMATIONS)
    pending = [a for a in ids if not (cache / f"animation_{a}.npy").exists()]
    with mp.get_context("fork").Pool(args.processes) as pool:
        for n, _ in enumerate(pool.imap_unordered(log_signature_worker, pending), start=1):
            print(f"log-signatures: {n}/{len(pending)} done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    vectors = {a: np.load(cache / f"animation_{a}.npy") for a in ids}
    sizes = level_sizes(N)
    norms = []
    for a in ids:
        assert len(vectors[a]) == sum(sizes)
        for k, part in enumerate(np.split(vectors[a], np.cumsum(sizes)[:-1]), start=1):
            norms.append(dict(anim=a, level=k, coordinates=len(part), norm=float(np.linalg.norm(part))))
    pd.DataFrame(norms).to_csv(NORMS_FILE.format(N), index=False)

    out = pd.DataFrame([row for a, b in combinations(ids, 2) for row in distance_rows(a, b, vectors[a], vectors[b], N)])
    out.to_csv(DISTANCES_FILE.format(N), index=False)

    if N >= 3:
        saved = pd.read_csv(RESULTS_FILE)
        both = out[out.k == 3].merge(saved, on=["id1", "id2"])
        difference = (both.d - both.signature_distance).abs().max()
        print(f"level 3 against {Path(RESULTS_FILE).name}: {len(both)} pairs, largest difference {difference:.1e}", flush=True)
    print(f"done after {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
