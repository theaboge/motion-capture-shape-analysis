from common import *
from scipy.stats import spearmanr
V = pd.read_csv(DRAFT_RESULTS / "variants.csv")
def mat(kind, D): return matrix(None, "distance", V[(V.kind == kind) & (V.D == D)])
saved = matrix("dp_depth9.csv", "dp_distance"); z9 = mat("zero", 9)
print("zero D9 vs saved dp_depth9: max abs", np.abs(saved - z9)[iu].max(), "n>0.01", (np.abs(saved - z9)[iu] > 0.01).sum())
cor = {9: matrix("dp_depth9_fast.csv", "dp_distance"), 5: matrix("dp_depth5.csv", "dp_distance")}
for D in (9, 5):
    for name, X in [("zero", mat("zero", D)), ("corr", cor[D])]:
        print(D, name, "1NN", nn_acc(X).sum(), "LOSO", nn_acc(X, True).sum(), "sil %.3f dbar %.3f" % (silhouette(X).mean(), X[iu].mean()))
    z, c = mat("zero", D)[iu], cor[D][iu]
    g = V[(V.kind == "zero") & (V.D == D)]
    skipped = ((g.start_i > 0) | (g.start_j > 0)).sum()
    print(" paths not starting at (0,0):", skipped, "start_i>0", (g.start_i > 0).sum(), "start_j>0", (g.start_j > 0).sum(), "phi0>0.05:", (g.phi0 > 0.05).sum(), "median phi0", g.phi0.median(), "max", g.phi0.max())
    print(" changed pairs", (np.abs(z - c) > 1e-3).sum(), "max rel", np.max(np.abs(c - z) / c), np.max(np.abs(c - z) / z), "rank", spearmanr(z, c)[0], "zero lower", (z < c - 1e-9).sum())
w = mat("whole", 5); base = cor[5]
g = V[(V.kind == "whole")]; ws = matrix(None, "srvt_only", g)
print("whole: 1NN", nn_acc(w).sum(), "LOSO", nn_acc(w, True).sum(), "sil", silhouette(w).mean().round(3), [round(float(silhouette(w)[labels == c].mean()), 2) for c in CLASSES], "rank vs joint", spearmanr(w[iu], base[iu])[0].round(3), "dbar", w[iu].mean(), "SRVTonly 1NN", nn_acc(ws).sum(), nn_acc(ws, True).sum(), silhouette(ws).mean().round(3))
same = labels[iu[0]] == labels[iu[1]]
print("rank within", spearmanr(w[iu][same], base[iu][same])[0], "sig vs whole", spearmanr(w[iu], main_matrices()["Sig"][iu])[0])
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
cl = fcluster(linkage(squareform(w, checks=False), "average"), 3, "maxclust"); print("linkage pure", all(len(set(cl[labels == c])) == 1 for c in CLASSES) and len(set(cl)) == 3, {c: list(np.bincount(cl[labels == c], minlength=4)[1:]) for c in CLASSES})
nb = lambda D: [int(np.argmin(np.where(np.arange(n) == i, np.inf, D[i]))) for i in range(n)]
print("same NN whole vs joint", sum(a == b for a, b in zip(nb(w), nb(base))))
