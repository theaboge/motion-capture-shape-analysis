"""
Method: old DP.

The distances of all pairs with the old pipeline, one row per pair. Run from the repository root:

    python -m old_dp.compute_old_dp                    # corrected initialization  ->  data/results/old_dp_depth9_fixed.csv
    python -m old_dp.compute_old_dp --published-init   # as published              ->  data/results/old_dp_depth9_zero_init.csv

This takes many hours on 8 processes. Pairs that are already in the file are skipped. The files that are stored in
data/results were made with the code of that time; `--published-init` reproduces the published version up to small differences
on a few pairs. results.ipynb uses them to show what the initialization changes.
"""

import argparse
import csv
import multiprocessing as mp
import time
from itertools import combinations_with_replacement
from pathlib import Path

from dataset import ANIMATIONS, paths_for
from old_dp.pipeline import old_dp_distance
from shapes import curves
from shapes.mocap_io import load_curve


def worker(job):
    """(id1, id2, SRVT distance, old DP distance, seconds) for one pair."""
    id1, id2, depth, published_init = job
    a = load_curve(id1, *paths_for(id1))
    b = load_curve(id2, *paths_for(id2))
    t0 = time.perf_counter()
    dp = 0.0 if id1 == id2 else old_dp_distance(a, b, depth, published_init)
    srvt = 0.0 if id1 == id2 else curves.distance(a, b)
    return id1, id2, srvt, dp, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=9)
    ap.add_argument("--published-init", action="store_true", help="initialize the table with zeros, as in the published code")
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--out", help="CSV file to append to (default: the file of the chosen depth and initialization)")
    args = ap.parse_args()
    name = "zero_init" if args.published_init else "fixed"
    out = Path(args.out or f"data/results/old_dp_depth{args.depth}_{name}.csv")

    done = set()
    if out.exists():
        with open(out) as f:
            done = {(int(r["id1"]), int(r["id2"])) for r in csv.DictReader(f)}
    jobs = [(i, j, args.depth, args.published_init)
            for i, j in combinations_with_replacement(sorted(ANIMATIONS), 2) if (i, j) not in done]

    write_header = not out.exists()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["id1", "id2", "distance", "dp_distance", "seconds"])
        with mp.Pool(args.processes) as pool:
            for id1, id2, srvt, dp, seconds in pool.imap_unordered(worker, jobs):
                writer.writerow([id1, id2, srvt, dp, seconds])
                f.flush()
                print(f"{id1},{id2}  {seconds:.1f}s")
