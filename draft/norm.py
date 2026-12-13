from common import *
from scipy.stats import spearmanr
from dataset import paths_for
from shapes.mocap_io import load_curve
from shapes.so3_math import SRVT, skew_to_vector
nq = {}
for a in ids:
    c = load_curve(a, *paths_for(a)); I = np.linspace(0, 1, c.shape[1]); q = skew_to_vector(SRVT(c, I))
    nq[a] = np.sqrt(((q[:-1] ** 2).sum(1) * np.diff(I)).sum())
v = np.array([nq[a] for a in ids]); M = main_matrices()
print("norms", v.min(), v.max(), {c: v[labels == c].mean().round(3) for c in CLASSES})
for k in ["DP", "DL"]:
    D = M[k]; N = np.zeros_like(D)
    for i in range(n):
        for j in range(n):
            if i != j:
                val = 2 - (v[i] ** 2 + v[j] ** 2 - D[i, j] ** 2) / (v[i] * v[j]); N[i, j] = np.sqrt(max(val, 0))
    N = (N + N.T) / 2; s = silhouette(N); same = labels[iu[0]] == labels[iu[1]]
    print(k, "normalized: range", N[iu].min().round(3), N[iu].max().round(3), "mean within", N[iu][same].mean().round(3), "between", N[iu][~same].mean().round(3),
          "1NN", nn_acc(N).sum(), "LOSO", nn_acc(N, True).sum(), "sil", s.mean().round(3), [round(float(s[labels == c].mean()), 2) for c in CLASSES],
          "rank with raw", spearmanr(N[iu], D[iu])[0].round(3), "rank with sig all/within/between", [round(float(spearmanr(N[iu][m], M["Sig"][iu][m])[0]), 2) for m in (slice(None), same, ~same)])
S = M["Sig"]; same = labels[iu[0]] == labels[iu[1]]; print("sig range", S[iu].min().round(3), S[iu].max().round(3), S[iu][same].mean().round(3), S[iu][~same].mean().round(3))
