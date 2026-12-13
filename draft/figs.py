"""All figures of the thesis, made from the saved result files (and the extra runs). No titles, no legends."""
import os, sys, json
from common import *
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(REPO)
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.1, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
COL = {"walk": "deepskyblue", "run/jog": "orange", "forward jump": "green"}
NAMES = {"DP": "dp", "Sig": "sig", "DL": "dl"}
M = main_matrices()

def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

def poses():
    from shapes.animation_to_so3 import convert_to_SO3
    from shapes._file_parser import parse_asf, parse_amc
    def read_asf(path):
        lines = [l.strip() for l in open(path)]
        bones, hier, mode, cur = {}, [], None, None
        for l in lines:
            t = l.split()
            if not t: continue
            if t[0].startswith(":"): mode = t[0]; continue
            if mode == ":bonedata":
                if t[0] == "begin": cur = {}
                elif t[0] == "name": bones[t[1]] = cur; cur["name"] = t[1]
                elif t[0] == "direction": cur["dir"] = np.array(t[1:4], float)
                elif t[0] == "length": cur["len"] = float(t[1])
                elif t[0] == "axis": cur["axis"] = np.deg2rad(np.array(t[1:4], float)); assert t[4] == "XYZ"
            elif mode == ":hierarchy" and t[0] not in ("begin", "end"):
                hier.append((t[0], t[1:]))
        return bones, hier
    def rot(a):
        x, y, z = a
        Rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
        Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
        Rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
        return Rz @ Ry @ Rx
    skip = {"rtoes", "ltoes", "rthumb", "lthumb", "rfingers", "lfingers", "rhand", "lhand"}
    rows = [24, 17, 20]
    ids_by_file = {ANIMATIONS[a]["file"]: a for a in ids}
    rows = [ids_by_file["16_15"], ids_by_file["16_35"], ids_by_file["16_05"]]
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 5.4))
    for ax, aid in zip(axes, rows):
        info = ANIMATIONS[aid]
        base = REPO / "data/subjects" / info["subject"]
        asf = base / f"{info['subject']}.asf"
        bones, hier = read_asf(asf)
        skel = parse_asf(str(asf)); frames = parse_amc(str(base / f"{info['file']}.amc")).get_frames()
        if info["crop"]:
            a, b = info["crop"]; frames = frames[a:b]
        picks = np.linspace(0, len(frames) - 1, 8).round().astype(int)
        # one common viewing direction for the animation: sideways to the mean heading of the root
        head = np.mean([convert_to_SO3(skel, frames[k])["root"][:3, :3] @ np.array([0, 0, 1.0]) for k in picks], axis=0)
        head[1] = 0; head /= np.linalg.norm(head)
        side = np.cross([0, 1.0, 0], head)
        view = 0.93 * head + 0.37 * side; view /= np.linalg.norm(view)
        for n, k in enumerate(picks):
            so3 = convert_to_SO3(skel, frames[k])
            R = {"root": so3["root"][:3, :3]}; P = {"root": np.zeros(3)}
            for parent, children in hier:
                for c in children:
                    if c in skip or parent not in R: continue
                    C = rot(bones[c]["axis"]); Mc = so3.get(c, np.eye(4))[:3, :3]
                    R[c] = R[parent] @ C @ Mc @ C.T
                    P[c] = P[parent] + R[c] @ bones[c]["dir"] * bones[c]["len"]
                    p0, p1 = P[parent], P[c]
                    left = c.startswith("l") and c not in ("lowerback", "lowerneck")
                    ax.plot([n * 24 + p0 @ view, n * 24 + p1 @ view], [p0[1], p1[1]], color="tab:red" if left else "black", lw=1.0)
        ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(hspace=0.05)
    save(fig, "poses.pdf")

def dp_depth():
    d = pd.read_csv(RES / "dp_study_depth_pairs.csv")
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for other, col, ls in [(21, "green", "-"), (13, "deepskyblue", "--"), (4, "orange", "-.")]:
        g = d[(d.id1 == 18) & (d.id2 == other)]
        ax.plot(g.depth, g.distance, color=col, ls=ls)
    ax.set_xlabel(r"search depth $D$"); ax.set_ylabel(r"distance after alignment"); ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    save(fig, "dp_depth.pdf")

def dl_sizes():
    d = pd.read_csv(DRAFT_RESULTS / "dlruns.csv"); d = d[d.tag == "sweep"]
    g = d.groupby(["L", "M"]).E_checked.mean()
    sizes = [1, 3, 5, 10, 15, 20]
    styles = ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (8, 2))]
    colors = ["black", "tab:purple", "tab:blue", "tab:green", "tab:orange", "tab:red"]
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4), sharex=True, sharey="row")
    for v, s, c in zip(sizes, styles, colors):
        for row in (0, 1):
            axes[row, 0].plot(sizes, [g[(L, v)] for L in sizes], ls=s, color=c)
            axes[row, 1].plot(sizes, [g[(v, m)] for m in sizes], ls=s, color=c)
    low, high = 54.3, 59.5
    for col, kind in [(0, "M"), (1, "L")]:
        axes[0, col].annotate(f"${kind}=1$", (10, g[(10, 1)] if kind == "M" else g[(1, 10)]), xytext=(0, -9), textcoords="offset points", fontsize=7, color=colors[0], ha="center")
        axes[0, col].annotate(f"${kind}=3$", (10, g[(10, 3)] if kind == "M" else g[(3, 10)]), xytext=(0, 3), textcoords="offset points", fontsize=7, color=colors[1], ha="center")
    for row in (0, 1):
        for col in (0, 1):
            axes[row, col].set_xticks(sizes)
    axes[1, 0].set_ylim(low, high)
    axes[1, 0].set_xlabel(r"number of layers $L$"); axes[1, 1].set_xlabel(r"number of basis functions $M$")
    axes[0, 0].set_ylabel("mean loss"); axes[1, 0].set_ylabel("mean loss (enlarged)")
    fig.subplots_adjust(wspace=0.08, hspace=0.12)
    save(fig, "dl_sizes.pdf")

def known_example():
    import torch
    torch.set_num_threads(1)
    from deeplearning import study
    walk, a = 9, 0.8
    pair, exact = study.known_warp_pair(walk, a)
    out = {}
    for name, sm in [("with", (41, 11, 3, 1)), ("without", (1,))]:
        cfg = dict(smoothing=sm, functions=15)
        r, log = study.trace(cfg, walk, walk, pair=pair)
        out[name] = (r, log)
    t = np.linspace(0, 1, 2001)
    fig, (l, r_) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for name, col, ls in [("with", "tab:blue", "-"), ("without", "tab:orange", "-")]:
        res, log = out[name]
        w = study.network_warp(res["network"])(t)[0]
        l.plot(t, w, color=col, ls=ls)
        r_.semilogy(log.E.values, color=col)
        print("known example", name, "max error", np.abs(w - exact(t)[0]).max(), "final E/E_id", log.E.values[-1], "iterations", len(log) - 1)
    l.plot(t, exact(t)[0], "k--", lw=0.9)
    l.set_xlabel(r"$t$"); l.set_ylabel(r"$\varphi(t)$"); l.set_aspect("equal")
    r_.set_xlabel("L-BFGS iteration"); r_.set_ylabel(r"$E/E_{\mathrm{id}}$")
    fig.subplots_adjust(wspace=0.35)
    save(fig, "dl_known.pdf")

def alignments():
    import torch
    torch.set_num_threads(1)
    from shapes import curves, dynamic_distance as dd
    from shapes.mocap_io import load_curve
    from shapes.so3_math import SRVT, skew_to_vector
    from deeplearning.optimal_phi import find_optimal_diffeomorphism_dl
    from dataset import paths_for
    byf = {ANIMATIONS[a]["file"]: a for a in ids}
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.8), sharey=True)
    for ax, (fa, fb) in zip(axes, [("35_11", "16_21"), ("16_46", "35_11")]):
        a, b = byf[fa], byf[fb]
        c0, c1 = load_curve(a, *paths_for(a)), load_curve(b, *paths_for(b))
        I0, I1 = np.linspace(0, 1, c0.shape[1]), np.linspace(0, 1, c1.shape[1])
        q0, q1 = skew_to_vector(SRVT(c0, I0)), skew_to_vector(SRVT(c1, I1))
        ax.plot([0, 1], [0, 1], ":", color="gray", lw=0.8)
        for phi, col, ls in [(dd.find_optimal_diffeomorphism(q0, q1, I0, I1, 5), "tab:blue", "-"),
                             (find_optimal_diffeomorphism_dl(q0, q1, I0, I1), "tab:orange", "--")]:
            dist = curves.distance(c0, curves.reparameterize(phi, I1, c1), I0=I0, I1=I1)
            ax.plot(I1, phi, color=col, ls=ls)
            print("alignment fixed", fa, "warped", fb, col, round(float(dist), 3), "no alignment", round(float(curves.distance(c0, c1, I0=I0, I1=I1)), 3))
        ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel(r"$t$")
    axes[0].set_ylabel(r"$\hat\varphi(t)$")
    save(fig, "alignments.pdf")

def heatmaps():
    order = np.concatenate([np.where(labels == c)[0] for c in CLASSES])
    bounds = np.cumsum([(labels == c).sum() for c in CLASSES])
    centres = bounds - np.array([(labels == c).sum() for c in CLASSES]) / 2 - 0.5
    for name, D in M.items():
        fig, ax = plt.subplots(figsize=(2.5, 2.3))
        im = ax.imshow(D[np.ix_(order, order)], cmap="inferno", vmin=0)
        for b in bounds[:-1]:
            ax.axhline(b - 0.5, color="white", lw=0.7); ax.axvline(b - 0.5, color="white", lw=0.7)
        ax.set_xticks(centres, ["walk", "run", "jump"]); ax.set_yticks(centres, ["walk", "run", "jump"], rotation=90, va="center")
        ax.tick_params(length=0)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.ax.tick_params(labelsize=7); cb.outline.set_linewidth(0.4)
        save(fig, f"heat_{NAMES[name]}.pdf")

def scatter():
    same = labels[iu[0]] == labels[iu[1]]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.8))
    for ax, other, ylab in [(axes[0], "DL", "DL distance"), (axes[1], "Sig", "signature distance")]:
        x, y = M["DP"][iu], M[other][iu]
        ax.scatter(x[~same], y[~same], s=5, c="tab:orange", lw=0)
        ax.scatter(x[same], y[same], s=5, c="tab:blue", lw=0)
        ax.set_xlabel("DP distance"); ax.set_ylabel(ylab)
    lo, hi = min(M["DP"][iu].min(), M["DL"][iu].min()) - 0.3, max(M["DP"][iu].max(), M["DL"][iu].max()) + 0.3
    axes[0].plot([lo, hi], [lo, hi], "k--", lw=0.6); axes[0].set_xlim(lo, hi); axes[0].set_ylim(lo, hi); axes[0].set_aspect("equal")
    fig.subplots_adjust(wspace=0.32)
    save(fig, "scatter.pdf")

def mds_figs():
    rng = np.random.default_rng(0)
    same = labels[iu[0]] == labels[iu[1]]
    for name, D in M.items():
        X, w, E = mds(D, 2)
        fig, ax = plt.subplots(figsize=(2.1, 2.1))
        jit = X + rng.normal(0, 0.006 * np.ptp(X), X.shape)
        for c in CLASSES:
            ax.scatter(*jit[labels == c].T, s=12, c=COL[c], lw=0)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", adjustable="datalim")
        save(fig, f"mds_{NAMES[name]}.pdf")
        fig, ax = plt.subplots(figsize=(2.1, 1.7))
        share = w / w[w > 0].sum()
        ax.bar(np.arange(1, len(w) + 1), share, color=np.where(share < -1e-12, "tab:red", "tab:blue"), width=0.8)
        ax.axvline(2.5, color="black", ls="--", lw=0.6); ax.set_xlabel("dimension")
        if name == "DP": ax.set_ylabel("share of eigenvalues")
        save(fig, f"scree_{NAMES[name]}.pdf")
        fig, ax = plt.subplots(figsize=(2.1, 2.1))
        x, y = D[iu], E[iu]
        ax.scatter(x[~same], y[~same], s=3, c="tab:orange", lw=0); ax.scatter(x[same], y[same], s=3, c="tab:blue", lw=0)
        top = x.max() * 1.05; ax.plot([0, top], [0, top], "k--", lw=0.6); ax.set_xlim(0, top); ax.set_ylim(0, top); ax.set_aspect("equal")
        ax.set_xlabel("original distance")
        if name == "DP": ax.set_ylabel("distance in the plot")
        save(fig, f"shepard_{NAMES[name]}.pdf")

def mds_per_class():
    mark = {"02": "o", "13": "s", "16": "^", "35": "D"}
    for name, D in M.items():
        subs = {}
        for c in CLASSES:
            m = labels == c; X, w, E = mds(D[np.ix_(m, m)], 2); subs[c] = (X, m)
        half = 0.6 * max(np.ptp(X, axis=0).max() for X, m in subs.values())
        fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.15))
        for ax, c in zip(axes, CLASSES):
            X, m = subs[c]
            mid = (X.max(0) + X.min(0)) / 2
            for p, f, s_ in zip(X, files[m], subj[m]):
                ax.scatter(*p, marker=mark[s_], s=16, c=COL[c], edgecolors="black", linewidths=0.3, zorder=2)
            # place every label at the first free position around its point (sizes in units of the half width of the panel)
            w, h = 0.25 * half, 0.085 * half
            pts = [(q[0], q[1]) for q in X]; boxes = [(q[0] - 0.04 * half, q[1] - 0.04 * half, 0.08 * half, 0.08 * half) for q in X]
            def free(bx):
                inside = bx[0] > mid[0] - half and bx[0] + bx[2] < mid[0] + half and bx[1] > mid[1] - half and bx[1] + bx[3] < mid[1] + half
                return inside and all(bx[0] + bx[2] <= o[0] or o[0] + o[2] <= bx[0] or bx[1] + bx[3] <= o[1] or o[1] + o[3] <= bx[1] for o in boxes)
            for p, f in sorted(zip(X, files[m]), key=lambda t: -t[0][0]):
                g = 0.05 * half
                cands = [(p[0] + g, p[1] - h / 2), (p[0] - g - w, p[1] - h / 2), (p[0] - w / 2, p[1] + g), (p[0] - w / 2, p[1] - g - h),
                         (p[0] + g, p[1] + g), (p[0] - g - w, p[1] - g - h), (p[0] + g, p[1] - g - h), (p[0] - g - w, p[1] + g),
                         (p[0] - w / 2, p[1] + g + h), (p[0] - w / 2, p[1] - g - 2 * h), (p[0] + g, p[1] - g - 2.2 * h), (p[0] - g - w, p[1] + g + 1.2 * h),
                         (p[0] - w / 2, p[1] - g - 3.2 * h), (p[0] + g + w, p[1] - h / 2), (p[0] - g - 2 * w, p[1] - h / 2)]
                pick = next(((x, y) for x, y in cands if free((x, y, w, h))), cands[0])
                boxes.append((pick[0], pick[1], w, h))
                ax.text(pick[0] + w / 2, pick[1] + h / 2, f.replace("_", "_"), fontsize=4.8, ha="center", va="center")
                if np.hypot(pick[0] + w / 2 - p[0], pick[1] + h / 2 - p[1]) > 0.24 * half:
                    ax.plot([p[0], pick[0] + w / 2], [p[1], pick[1] + h / 2], color="gray", lw=0.3, zorder=1)
            ax.set_xlim(mid[0] - half, mid[0] + half); ax.set_ylim(mid[1] - half, mid[1] + half)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
        fig.subplots_adjust(wspace=0.05)
        save(fig, f"class_{NAMES[name]}.pdf")

def dendrograms():
    short = {"walk": "walk", "run/jog": "run", "forward jump": "jump"}
    for name, D in M.items():
        fig, ax = plt.subplots(figsize=(1.9, 4.3))
        Z = linkage(squareform(D, checks=False), "average")
        names = [f"{short[l]} {f}" for l, f in zip(labels, files)]
        dendrogram(Z, labels=names, orientation="left", ax=ax, color_threshold=0, above_threshold_color="black", leaf_font_size=5.5)
        for t in ax.get_ymajorticklabels():
            t.set_color({"walk": "tab:blue", "run": "darkorange", "jump": "green"}[t.get_text().split()[0]])
        for s in ("top", "left", "right"): ax.spines[s].set_visible(False)
        for coll in ax.collections: coll.set_linewidth(0.6)
        ax.set_xlabel("distance"); ax.tick_params(axis="x", labelsize=7); ax.tick_params(axis="y", length=0)
        save(fig, f"dendro_{NAMES[name]}.pdf")

if __name__ == "__main__":
    which = sys.argv[1:] or ["poses", "dp_depth", "dl_sizes", "known_example", "alignments", "heatmaps", "scatter", "mds_figs", "mds_per_class", "dendrograms"]
    for w in which:
        globals()[w](); print("made", w, flush=True)
