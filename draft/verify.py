from common import *
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
M = main_matrices()
M["SRVT only"] = matrix("dp_depth5.csv", "distance")
M["Sig q"] = matrix("signatures.csv", "signature_distance")
M["Sig k4"] = matrix("signatures_xc_k4.csv", "signature_distance")
dl0 = pd.read_csv(RES/"timing_units.csv")
print("== class scores")
for k, D in M.items():
    s = silhouette(D)
    same = labels[iu[0]] == labels[iu[1]]
    u = D[iu]
    auc = np.mean(u[same][:, None] < u[~same][None, :])
    print(f"{k:10s} 1NN {nn_acc(D).sum()}/29 LOSO {nn_acc(D, True).sum()}/29 sil {s.mean():.3f} [" + " ".join(f"{s[labels==c].mean():.2f}" for c in CLASSES) + f"] AUC {auc:.3f} mean within {u[same].mean():.3f} between {u[~same].mean():.3f}")
    wrong = np.where(~nn_acc(D, True))[0]
    print("     LOSO wrong:", [(files[i], labels[i]) for i in wrong])
    cl = fcluster(linkage(squareform(D, checks=False), "average"), 3, "maxclust")
    pure = all(len(set(cl[labels == c])) == 1 for c in CLASSES) and len(set(cl)) == 3
    sizes = {c: [int((cl[labels == c] == g).sum()) for g in (1, 2, 3)] for c in CLASSES}
    Z = linkage(squareform(D, checks=False), "average")
    print("     avg linkage 3 clusters = classes:", pure, "" if pure else sizes)
    mb = {f"{a}|{b}": round(float(D[np.ix_(labels==a, labels==b)].mean()), 3) for i, a in enumerate(CLASSES) for b in CLASSES[i+1:]}
    wi = {c: round(float(D[np.ix_(labels==c, labels==c)][np.triu_indices((labels==c).sum(),1)].mean()), 3) for c in CLASSES}
    print("     between", mb, "within", wi)
print("== subjects per class")
print(pd.crosstab(labels, subj))
print("== nearest neighbour: same subject share")
for k in ["DP", "DL", "Sig"]:
    D = M[k]; nb = [int(np.argmin(np.where(np.arange(n) == i, np.inf, D[i]))) for i in range(n)]
    print(k, "NN same subject", sum(subj[nb[i]] == subj[i] for i in range(n)), "/29", {c: int(sum(subj[nb[i]] == subj[i] for i in range(n) if labels[i] == c)) for c in CLASSES})
print("== between methods")
names = list(M)[:3]
for a, b in [("DP", "DL"), ("DP", "Sig"), ("DL", "Sig")]:
    x, y = M[a][iu], M[b][iu]; same = labels[iu[0]] == labels[iu[1]]
    nb = lambda D, k: [set(np.argsort(np.where(np.arange(n) == i, np.inf, D[i]))[:k]) for i in range(n)]
    print(f"{a}-{b}: spearman all {spearmanr(x, y)[0]:.3f} within {spearmanr(x[same], y[same])[0]:.3f} between {spearmanr(x[~same], y[~same])[0]:.3f} pearson {np.corrcoef(x,y)[0,1]:.3f} same NN {sum(p==q for p,q in zip(nb(M[a],1),nb(M[b],1)))}/29 5NN overlap {np.mean([len(p&q)/5 for p,q in zip(nb(M[a],5),nb(M[b],5))]):.2f}")
x, y = M["DP"][iu], M["DL"][iu]; r = (y - x) / x; same = labels[iu[0]] == labels[iu[1]]
print(f"DL-DP: mean DP {x.mean():.3f} DL {y.mean():.3f} mean abs rel {np.abs(r).mean():.4f} mean rel {r.mean():.4f} median abs {np.median(np.abs(r)):.4f} max {np.abs(r).max():.4f} DL lower on {(y<x).sum()}/406 ; same class lower {(y[same]<x[same]).sum()}/{same.sum()} between {(y[~same]<x[~same]).sum()}/{(~same).sum()} ; within1% {(np.abs(r)<0.01).sum()} within5% {(np.abs(r)<0.05).sum()}")
s = M["SRVT only"][iu]
print("alignment lowers distance (mean): DP", 1 - (x / s).mean(), "DL", 1 - (y / s).mean(), "SRVT mean", s.mean(), "DL>SRVT pairs", (y > s).sum(), "DP>SRVT", (x > s).sum())
print("== MDS")
for k in ["DP", "DL", "Sig"]:
    D = M[k]; same = labels[iu[0]] == labels[iu[1]]
    for dim in [2, 3, 5, 10, 20]:
        X, w, E = mds(D, dim); share = w[:dim].clip(0).sum() / w[w > 0].sum()
        ratio = E[iu] / D[iu]
        sil = silhouette(E).mean()
        print(f"{k:4s} k={dim:2d} share {share:.3f} rank all {spearmanr(D[iu], E[iu])[0]:.3f} within {spearmanr(D[iu][same], E[iu][same])[0]:.3f} medratio within {np.median(ratio[same]):.2f} between {np.median(ratio[~same]):.2f} sil_emb {sil:.2f} 1NN_emb {nn_acc(E).sum()}")
    print("    negative eigen share", -w[w < 0].sum() / np.abs(w).sum())
    for c in CLASSES:
        m = labels == c; X, w, E = mds(D[np.ix_(m, m)], 2); ui = np.triu_indices(m.sum(), 1)
        print(f"    per class {c}: share {w[:2].clip(0).sum()/w[w>0].sum():.2f} rank {spearmanr(D[np.ix_(m,m)][ui], E[ui])[0]:.2f}")
