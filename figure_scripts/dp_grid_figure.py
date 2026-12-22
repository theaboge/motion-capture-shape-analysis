"""
Method: DP (dynamic programming).

The figure that illustrates the discrete problem of dynamic programming, made from a real pair of motions (the run 16_46
against the walk 35_11 of the alignment figure) and the code of the thesis:

    dp_grid_path.svg   the shared grid and the optimal path of DP (D = 5) in a window of the grid, with one segment
                       from (k, l) to (i, j) marked

    python figure_scripts/dp_grid_figure.py

The figure is saved in `figures/`. Nothing else is changed. The window is chosen automatically around the middle of the path,
see `WINDOW_STEPS`; change it to look at another part of the path.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataset import ANIMATIONS, paths_for
from shapes import so3_math as tf, dynamic_distance as dd
from shapes.mocap_io import load_curve

FIGURE_DIR = PROJECT_ROOT / "figures"
ID_0, ID_1 = 8, 1          # c_0 (held fixed) and c_1 (warped onto c_0): 16_46 (run) and 35_11 (walk)
DEPTH = 5                  # D, as in the main results
WINDOW_STEPS = 5           # the number of steps of the path in the window
SEGMENT = 2                # which of these steps is marked, counted from the start of the window


def lighter(color, f=0.35):
    """The color mixed with the share f of white, as in results.ipynb."""
    return tuple(x + (1 - x) * f for x in mcolors.to_rgb(color))


BLUE, ORANGE = lighter("tab:blue"), lighter("#ef6a00")


def compute():
    """The shared grid, the optimal path of DP and the two SRVTs on the frame times of the two curves."""
    c0, c1 = load_curve(ID_0, *paths_for(ID_0)), load_curve(ID_1, *paths_for(ID_1))
    I0, I1 = np.linspace(0, 1, c0.shape[1]), np.linspace(0, 1, c1.shape[1])
    q0, q1 = tf.skew_to_vector(tf.SRVT(c0, I0)), tf.skew_to_vector(tf.SRVT(c1, I1))

    I, q0_new, q1_new = dd.create_shared_parameterization(q0, q1, I0, I1)
    M = I.shape[0]
    G = q0_new @ q1_new.T
    n0, n1 = (q0_new ** 2).sum(axis=1), (q1_new ** 2).sum(axis=1)
    _, pointers = dd.dynamic_fast(G, n0, n1, I, DEPTH)

    # Backtrack as in `find_optimal_diffeomorphism`.
    path = [(M - 1, M - 1)]
    while path[-1][0] > 0 and path[-1][1] > 0:
        k, l = pointers[path[-1][0], path[-1][1]]
        path.append((int(k), int(l)))
    path.reverse()
    return dict(I=I, I0=I0, I1=I1, q0=q0, q1=q1, path=path)


def window(r):
    """The part of the path that is shown: WINDOW_STEPS steps around the middle, and the times it covers on the two axes."""
    path = r["path"]
    first = len(path) // 2 - WINDOW_STEPS // 2
    part = path[first:first + WINDOW_STEPS + 1]
    I = r["I"]
    # Half a grid interval of room on every side.
    i_lo, i_hi = part[0][0] - 1, part[-1][0] + 1
    j_lo, j_hi = part[0][1] - 1, part[-1][1] + 1
    return part, (i_lo, i_hi), (j_lo, j_hi)


GRID = dict(color="0.85", linewidth=0.5, zorder=0)     # the thin grey lines of the grid times


def figure_path(r, filename="dp_grid_path.svg"):
    I = r["I"]
    part, (i_lo, i_hi), (j_lo, j_hi) = window(r)

    old = plt.rcParams["font.size"]
    plt.rcParams["font.size"] = 11
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    for i in range(i_lo, i_hi + 1):
        ax.axvline(I[i], **GRID)
    for j in range(j_lo, j_hi + 1):
        ax.axhline(I[j], **GRID)

    ax.plot([I[i] for i, _ in part], [I[j] for _, j in part], color=BLUE, linewidth=1.0, marker="o", markersize=2.5, zorder=3)

    # One segment, from (k, l) to (i, j).
    (k, l), (i, j) = part[SEGMENT], part[SEGMENT + 1]
    ax.plot([I[k], I[i]], [I[l], I[j]], color=ORANGE, linewidth=1.6, marker="o", markersize=3.5, zorder=4)
    ax.annotate(r"$(k,l)$", (I[k], I[l]), xytext=(4, -11), textcoords="offset points", ha="left", fontsize=9)
    ax.annotate(r"$(i,j)$", (I[i], I[j]), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=9)

    ax.set_xlim(I[i_lo], I[i_hi])
    ax.set_ylim(I[j_lo], I[j_hi])
    ax.set_box_aspect(1)
    ax.set_xticks(np.linspace(I[i_lo], I[i_hi], 4)[1:-1], [])
    ax.set_yticks(np.linspace(I[j_lo], I[j_hi], 4)[1:-1], [])
    ax.tick_params(length=0)
    ax.set_xlabel(r"$t_i$")
    ax.set_ylabel(r"$t_j$")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, format="svg", bbox_inches="tight")
    plt.close(fig)
    plt.rcParams["font.size"] = old


if __name__ == "__main__":
    FIGURE_DIR.mkdir(exist_ok=True)
    r = compute()
    part, (i_lo, i_hi), (j_lo, j_hi) = window(r)
    print(f"{ANIMATIONS[ID_0]['file']} and {ANIMATIONS[ID_1]['file']}: {len(r['I0'])} and {len(r['I1'])} frames, "
          f"{len(r['I'])} grid points, path of {len(r['path'])} points")
    print("window of the path:", part, f"| {i_hi - i_lo} x {j_hi - j_lo} grid intervals")
    figure_path(r)
    print("saved dp_grid_path.svg in", FIGURE_DIR)
