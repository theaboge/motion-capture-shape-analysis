# draft

Test scripts and result files behind the new numbers in the full draft of the thesis (4 December 2026).
No method code is changed. The scripts import the code of the repository and read `data/results/`.

Run from the repository root, for example:

    .venv/bin/python -B draft/an_known.py

## Runs (they write to `draft/results/`, and stop if the file exists already)

| Script | What it does | Result file |
|---|---|---|
| `bench_dp.py` | Python reference DP against the compiled DP, D=5, five pairs, one thread | `results/bench_dp.csv` |
| `variants.py` | DP with the published zero initialisation (D=9 and 5), and DP with one common norm in the SRVT (D=5), 406 pairs | `results/variants.csv` |
| `known.py` | Known warps on all 29 motions: DP D=5 and 9, DL (M=15) with and without smoothing | `results/known.csv` |
| `dlruns.py` | DL with logging on 406 pairs, with and without smoothing, and the L/M sweep on 16 pairs (widths 41-11-3-1) | `results/dlruns.csv` |
| `dpsplit.py` | How the time of one DP distance divides between SRVT, search and resampling (prints only) | – |
| `run_all.sh` | `variants.py`, `known.py`, `dlruns.py` and the tests of the compiled DP | |
| `blend_figure.py` | Motivating figure: the walks 16_32 (green) and 16_15 (red) and their blend halfway along geodesics in SO(3) (blue), overlaid in 3D panels, without and with DP alignment (D=5); prints the two distances and phi(t) - t | `../figures/blend_walks.svg`, `figures/blend_walks.pdf` |

## Analyses (print only)

| Script | Numbers |
|---|---|
| `verify.py` | Classification, agreement between the methods, MDS |
| `verify2.py` | Timing tables, signature level shares, saved DP runs at D=9 |
| `verify3.py` | Signature level 3 against 4, earlier known-warp files |
| `norm.py` | DP and DL distances normalised by the norms of the SRVTs |
| `an_var.py`, `an_known.py`, `an_dl.py` | The three result files above |

`figs.py` makes the figures of the draft and saves them in `draft/figures/`. `common.py` holds the shared helpers.

## Notes

- Output of `dpsplit.py` as used in the draft (29 pairs, D=5, one process): shares SRVT 0.27, search 0.29,
  resampling and distance 0.45; median per pair 0.198 s, 0.203 s, 0.337 s, total 0.769 s.
- The times in `known.csv` and `dlruns.csv` were measured with other load, and the computer slept during the
  known-warp run. Use them only to compare within a file; the controlled times are those of
  `tests/compute_timing_study.py`.
- `verify.py`, `verify2.py` and `verify3.py` read files in `data/results/`, which git ignores.
