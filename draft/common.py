import sys, numpy as np, pandas as pd
from pathlib import Path
REPO = Path(__file__).resolve().parent.parent          # the repository root; this folder is draft/
DRAFT_RESULTS = Path(__file__).resolve().parent / "results"   # the result files of the scripts in this folder
sys.path.insert(0, str(REPO))
from dataset import ANIMATIONS
RES = REPO / "data/results"
ids = sorted(ANIMATIONS); n = len(ids); idx = {a: k for k, a in enumerate(ids)}
labels = np.array([ANIMATIONS[a]["label"] for a in ids])
subj = np.array([ANIMATIONS[a]["subject"] for a in ids])
files = np.array([ANIMATIONS[a]["file"] for a in ids])
CLASSES = ["walk", "run/jog", "forward jump"]
iu = np.triu_indices(n, 1)
def matrix(file, col, frame=None):
    df = pd.read_csv(RES / file) if frame is None else frame
    D = np.full((n, n), np.nan); np.fill_diagonal(D, 0)
    for r in df.itertuples():
        i, j = idx[int(r.id1)], idx[int(r.id2)]
        if i != j: D[i, j] = D[j, i] = getattr(r, col)
    assert not np.isnan(D).any(), file
    return D
def main_matrices():
    return {"DP": matrix("dp_depth5.csv", "dp_distance"), "DL": matrix("dl_L10_M15_K1024.csv", "dl_distance"),
            "Sig": matrix("signatures_xc.csv", "signature_distance")}
def nn_acc(D, exclude_same_subject=False):
    ok = []
    for i in range(n):
        d = D[i].copy(); d[i] = np.inf
        if exclude_same_subject: d[subj == subj[i]] = np.inf
        ok.append(labels[np.argmin(d)] == labels[i])
    return np.array(ok)
def silhouette(D):
    s = np.zeros(n)
    for i in range(n):
        own = (labels == labels[i]); own[i] = False
        a = D[i, own].mean(); b = min(D[i, labels == l].mean() for l in CLASSES if l != labels[i])
        s[i] = (b - a) / max(a, b)
    return s
def mds(D, k):
    J = np.eye(len(D)) - np.ones((len(D), len(D))) / len(D)
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B); o = np.argsort(w)[::-1]; w, V = w[o], V[:, o]
    X = V[:, :k] * np.sqrt(np.maximum(w[:k], 0))
    E = np.linalg.norm(X[:, None] - X[None], axis=2)
    return X, w, E
