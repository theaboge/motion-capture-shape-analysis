# Reparametrization-invariant shape analysis of motion capture data

Motions from the CMU motion capture database are treated as curves in SO(3)^23 and compared with three methods:

| Method | Short name in the code | Code |
|---|---|---|
| Dynamic programming | DP | `shapes/dynamic_distance.py` |
| Deep learning of diffeomorphisms (DLD) | `dl` | `deeplearning/` |
| Path signatures | `sig`, signature | `shapes/log_signature_distance.py` |

The earlier pure-Python DP is kept in `old_dp/`, as the reference for the compiled one.

## Layout

Every Python file starts with a `Method:` line that says which method uses it.

| Folder or file | Method | Content |
|---|---|---|
| `dataset.py` | all | The 29 recordings: files, motion types and crop windows |
| `shapes/` | all | Loading of the motions, SO(3) tools, the SRVT, DP and signatures |
| `deeplearning/` | DLD | The network and its training |
| `old_dp/` | old DP | The pipeline of the earlier DP code, in pure Python |
| `experiments/` | all | The scripts that compute the results |
| `results.ipynb` | all | Reads the results and makes the tables and figures, one section for each method and comparison |
| `figure_scripts/` | DP | The two figures that are not made by the notebook |
| `tests/` | all | Checks that the compiled code gives the same results as the Python versions |
| `data/subjects/` | all | The `.asf` and `.amc` files of the recordings |
| `data/results/` | all | The result files that the notebook reads |

## Running

The code is tested with Python 3.14. All commands are run from the repository root.

    pip install -r requirements.txt
    pytest tests

The distances between all pairs:

| Command | Method | File in `data/results/` |
|---|---|---|
| `python -m experiments.compute_dp` | DP | `dp_depth5.csv` |
| `python -m experiments.compute_dl` | DLD | `dl_L5_M5_K1024.csv` |
| `python -m experiments.compute_signatures` | signature | `signatures_xc.csv` |
| `python -m experiments.compute_signatures --path q` | signature, path of the earlier code | `signatures_q.csv` |
| `python -m old_dp.compute_old_dp` | old DP (many hours) | `old_dp_depth9_fixed.csv` |
| `python -m old_dp.compute_old_dp --published-init` | old DP as published (many hours) | `old_dp_depth9_zero_init.csv` |

The DP, DLD and old DP scripts skip the pairs that are already in their file, so move the file away to compute it again. The
signature script writes its file anew.

The studies (each script lists its modes at the top):

| Script | Method | Studies |
|---|---|---|
| `experiments.compute_dp_study` | DP | Search depth and grid refinement |
| `experiments.compute_dl_study` | DLD | Network size and number of points |
| `experiments.compute_sig_study` | signature | Truncation level |
| `experiments.compute_known_warp_study` | all | Recovery of known reparametrizations |
| `experiments.compute_timing_study` | all | Running times |

The figures that the notebook does not make:

    python figure_scripts/blend_figure.py
    python figure_scripts/dp_grid_figure.py

## Data

The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

## Code from others and licence

DP and the signature method are based on the code of Pål Erik Lystad,
[Signatures-in-Shape-Analysis](https://github.com/paalel/Signatures-in-Shape-Analysis). DLD is based on
[funcshape](https://github.com/jorgenriseth/funcshape) by Jørgen Riseth. The files in `deeplearning/` that are marked
"Adapted from funcshape" are licensed under the GNU GPL v3.0.
