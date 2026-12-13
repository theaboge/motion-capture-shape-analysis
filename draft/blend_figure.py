"""Motivating figure: blending two walks of subject 16, without and with alignment by dynamic programming.

Two rows of 3D panels, at six evenly spaced times t in [0.1, 0.9], each panel overlaying walk A (16_32, orange), walk B
(16_15, yellow) and their blend (blue, drawn thickest), halfway along the geodesic in SO(3) joint by joint:
    1. without alignment: A(t), B(t) and their blend
    2. with alignment: A(t), B(phi(t)) and their blend, with phi from DP at D=5 (the main setting)

The blend uses the joint rotations that the analysis uses (`animation_to_SO3`, before the curve is moved to start at the
identity). B is turned about the vertical axis so that its mean walking direction is that of A; this changes nothing
except the direction the skeleton faces. The skeleton is drawn as in Figure 1 (`figs.poses`): bone lengths, directions and
axes from the subject's .asf file, root position not used, left limbs red.

Run from the repository root:  .venv/bin/python -B draft/blend_figure.py
Writes figures/blend_walks.svg (for the thesis) and draft/figures/blend_walks.pdf.
"""
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from dataset import ANIMATIONS
from shapes import curves
from shapes.mocap_io import load_curve, CACHE_DIR
from shapes.dynamic_distance import find_optimal_diffeomorphism
from shapes.fast_rotations import _log_skew, _exp_skew
from shapes._file_parser import parse_asf
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

A_FILE, B_FILE, DEPTH, N_POSES = "16_32", "16_15", 5, 6
COL_A, COL_B, COL_BLEND = "#ef6a00", "#fcae12", "tab:blue"   # the colors of all figures in the thesis (see results.ipynb)
SKIP = {"rtoes", "ltoes", "rthumb", "lthumb", "rfingers", "lfingers", "rhand", "lhand"}
ID = {ANIMATIONS[a]["file"]: a for a in ANIMATIONS}


def paths(file):
    info = ANIMATIONS[ID[file]]
    base = REPO / "data/subjects" / info["subject"]
    return base / f"{info['subject']}.asf", base / f"{file}.amc", info["crop"]


def curve_for_dp(file):
    asf, amc, crop = paths(file)
    return np.ascontiguousarray(load_curve(ID[file], str(asf), str(amc), crop))


def raw_rotations(file):
    """Joint rotations as used by the analysis, before moving the curve to start at the identity (joints: root + bones)."""
    load_curve(ID[file], *map(str, paths(file)[:2]))          # makes sure the cache exists
    c = np.load(CACHE_DIR / f"{ID[file]}.npy")
    crop = paths(file)[2]
    return c[:, crop[0]:crop[1]] if crop else c


def geodesic(R0, R1, s):
    """The point at s in [0, 1] on the geodesic in SO(3) from R0 to R1."""
    return _exp_skew(s * _log_skew(R1 @ R0.T)) @ R0


def sample(c, t):
    """The curve c (joints x frames x 3 x 3, frames uniform in [0, 1]) at time t, interpolated along geodesics."""
    n = c.shape[1]
    x = t * (n - 1)
    j = min(int(np.floor(x)), n - 2)
    return np.array([geodesic(c[k, j], c[k, j + 1], x - j) for k in range(c.shape[0])])


def blend(P0, P1, s=0.5):
    return np.array([geodesic(a, b, s) for a, b in zip(P0, P1)])


def read_asf(path):
    bones, hier, mode, cur = {}, [], None, None
    for line in open(path):
        t = line.split()
        if not t:
            continue
        if t[0].startswith(":"):
            mode = t[0]
            continue
        if mode == ":bonedata":
            if t[0] == "begin":
                cur = {}
            elif t[0] == "name":
                bones[t[1]] = cur
            elif t[0] == "direction":
                cur["dir"] = np.array(t[1:4], float)
            elif t[0] == "length":
                cur["len"] = float(t[1])
            elif t[0] == "axis":
                cur["axis"] = np.deg2rad(np.array(t[1:4], float))
                assert t[4] == "XYZ"
        elif mode == ":hierarchy" and t[0] not in ("begin", "end"):
            hier.append((t[0], t[1:]))
    return bones, hier


def euler_xyz(a):
    x, y, z = a
    Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def heading(root_rotations):
    """Mean walking direction in the horizontal plane (y is up in the CMU data)."""
    h = np.mean([R @ np.array([0, 0, 1.0]) for R in root_rotations], axis=0)
    h[1] = 0
    return h / np.linalg.norm(h)


def yaw(angle):
    return np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])


def bone_segments(pose, names, bones, hier):
    """Line segments (start, end) of the skeleton in a pose, by forward kinematics as in Figure 1 (`figs.poses`)."""
    R = {"root": pose[0]}
    P = {"root": np.zeros(3)}
    M = dict(zip(names, pose))
    segments = []
    for parent, children in hier:
        for c in children:
            if c in SKIP or parent not in R:
                continue
            C = euler_xyz(bones[c]["axis"])
            R[c] = R[parent] @ C @ M.get(c, np.eye(3)) @ C.T
            P[c] = P[parent] + R[c] @ bones[c]["dir"] * bones[c]["len"]
            segments.append((P[parent], P[c]))
    return segments


def main():
    # the alignment, computed exactly as for the distances (DP, D=5, curves moved to start at the identity)
    c0, c1 = curve_for_dp(A_FILE), curve_for_dp(B_FILE)
    I0, I1 = np.linspace(0, 1, c0.shape[1]), np.linspace(0, 1, c1.shape[1])
    phi_values = find_optimal_diffeomorphism(curves.srvt_vectors(c0, I0), curves.srvt_vectors(c1, I1), I0, I1, DEPTH)
    phi = lambda t: np.interp(t, I1, phi_values)          # c1(phi(t)) is matched with c0(t)
    d_id = curves.distance(c0, c1, I0=I0, I1=I1)
    d_al = curves.distance(c0, curves.reparameterize(phi_values, I1, c1), I0=I0, I1=I1)

    A, B = raw_rotations(A_FILE), raw_rotations(B_FILE)
    # turn B about the vertical axis so that it walks in the same direction as A
    hA, hB = heading(A[0]), heading(B[0])
    turn_angle = np.arctan2(hA[0], hA[2]) - np.arctan2(hB[0], hB[2])
    B = B.copy()
    B[0] = np.array([yaw(turn_angle) @ R for R in B[0]])

    asf = paths(A_FILE)[0]
    assert asf == paths(B_FILE)[0]                          # same subject, so the same skeleton
    bones, hier = read_asf(asf)
    names = ["root"] + list(parse_asf(str(asf)).bones.keys())
    # plotting coordinates: walking direction of A along +x, vertical (y in the CMU data) along +z
    side = np.cross([0, 1.0, 0], hA)
    to_plot = np.array([hA, -side, [0, 1.0, 0]])

    times = np.linspace(0.1, 0.9, N_POSES)                  # the end points are left out: phi(0)=0 and phi(1)=1
    rows = []
    for aligned in (False, True):
        panels = []
        for t in times:
            a, b = sample(A, t), sample(B, phi(t) if aligned else t)
            panels.append((a, b, blend(a, b)))
        rows.append(panels)

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9})
    fig = plt.figure(figsize=(6.4, 3.0))
    colours = ((COL_A, 0.7), (COL_B, 0.7), (COL_BLEND, 1.1))
    for r, panels in enumerate(rows):
        for k, (t, poses) in enumerate(zip(times, panels)):
            ax = fig.add_subplot(2, N_POSES, r * N_POSES + k + 1, projection="3d")
            for pose, (colour, lw) in zip(poses, colours):
                for p0, p1 in bone_segments(pose, names, bones, hier):
                    q0, q1 = to_plot @ p0, to_plot @ p1
                    ax.plot([q0[0], q1[0]], [q0[1], q1[1]], [q0[2], q1[2]], color=colour, lw=lw, solid_capstyle="round")
            ax.set_xlim(-12, 12); ax.set_ylim(-12, 12); ax.set_zlim(-20, 12)
            ax.set_box_aspect((1, 1, 32 / 24))
            ax.view_init(elev=8, azim=-80)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((0.93, 0.93, 0.93, 1.0))
                axis.line.set_color((0.85, 0.85, 0.85, 1.0))
            ax.grid(False)
            if r == 1:
                ax.set_title(f"$t={t:.2f}$", y=-0.12, fontsize=8)
            if k == 0:
                ax.text2D(-0.12, 0.5, ("without alignment", "with alignment")[r], transform=ax.transAxes,
                          rotation=90, va="center", ha="center", fontsize=8)
    fig.subplots_adjust(left=0.03, right=1.0, top=1.0, bottom=0.06, wspace=-0.25, hspace=0.0)
    for out in (REPO / "figures/blend_walks.svg", REPO / "draft/figures/blend_walks.pdf"):
        fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"{A_FILE} ({c0.shape[1]} frames) and {B_FILE} ({c1.shape[1]} frames)")
    print(f"distance without alignment {d_id:.2f}, after DP (D={DEPTH}) {d_al:.2f}")
    print("t:", np.round(times, 2), " phi(t) - t:", np.round(phi(times) - times, 3))
    print("turn of B (degrees):", round(float(np.degrees(turn_angle)), 1))


if __name__ == "__main__":
    main()
