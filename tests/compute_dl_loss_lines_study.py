"""
The sweep of the network size for the figure of the loss against L and M, with the smoothing widths of the results. No file of a
method is changed. Run from the repo root:

    python -m tests.compute_dl_loss_lines_study

The 16 study pairs of `compute_dl_study.py`, DL with widths 41, 11, 3, 1, K = 1024 and at most 500 iterations per stage, for
every combination of L and M in 1, 3, 5, 10, 15, 20, and for K in 256 ... 4096 with L = M = 5. The earlier sweep of
`compute_dl_study.py sweeps` used the widths 81, 21, 5, 1.
"""

from deeplearning import study
from tests.compute_dl_study import SIZES, STUDY_PAIRS

RESULTS_FILE = "data/results/dl_study_loss_lines.csv"
WIDTHS = (41, 11, 3, 1)
KS = [256, 512, 1024, 2048, 4096]

if __name__ == "__main__":
    configs = [dict(smoothing=WIDTHS, layers=L, functions=M) for L in SIZES for M in SIZES]
    configs += [dict(smoothing=WIDTHS, layers=5, functions=5, k=k) for k in KS if k != 1024]
    jobs = [(cfg, a, b) for cfg in configs for a, b in STUDY_PAIRS]
    study.run_jobs(jobs, RESULTS_FILE, processes=8)
