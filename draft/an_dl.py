from common import *
from scipy.stats import spearmanr
import json
d = pd.read_csv(DRAFT_RESULTS / "dlruns.csv")
main = d[d.tag == "main"]; no = d[d.tag == "nosmooth"]; sw = d[d.tag == "sweep"]
saved = matrix("dl_L10_M15_K1024.csv", "dl_distance")
A = matrix(None, "distance", main); B = matrix(None, "distance", no)
print("rerun vs saved max abs", np.abs(A - saved)[iu].max())
for nm, X in [("smooth", A), ("nosmooth", B)]:
    s = silhouette(X); print(nm, "1NN", nn_acc(X).sum(), nn_acc(X, True).sum(), "sil %.3f" % s.mean(), [round(float(s[labels == c].mean()), 2) for c in CLASSES], "dbar %.3f" % X[iu].mean())
x, y = A[iu], B[iu]; same = labels[iu[0]] == labels[iu[1]]
print("smooth lower on", (x < y - 1e-9).sum(), "higher", (x > y + 1e-9).sum(), "mean rel", np.mean((y - x) / x), "max", np.max((y - x) / x), np.min((y - x) / x), "rank", spearmanr(x, y)[0])
dp = main_matrices()["DP"][iu]
print("vs DP: smooth lower", (x < dp).sum(), "nosmooth lower", (y < dp).sum(), "nosmooth rank with DP", spearmanr(y, dp)[0], "nosmooth median abs rel", np.median(np.abs(y - dp) / dp), "max", np.max(np.abs(y - dp) / dp), "within5%", (np.abs(y - dp) / dp < 0.05).sum())
for nm, g in [("main", main), ("nosmooth", no)]:
    r = [x for s in g.reasons for x in json.loads(s)]; it = [json.loads(s) for s in g.stage_iter]
    print(nm, "stage reasons:", pd.Series(r).value_counts().to_dict())
    print("   pairs where some stage hits max:", sum(any("max" in x.lower() for x in json.loads(s)) for s in g.reasons), "median total iter", g.n_iter.median(), "max", g.n_iter.max(), "last stage reasons", pd.Series([json.loads(s)[-1] for s in g.reasons]).value_counts().to_dict())
    print("   summed loss off >1% vs checked:", int((np.abs(g.E - g.E_checked) / g.E_checked > 0.01).sum()), "projections median", g.projections.median(), "layers on bound median", g.layers_on_bound.median())
    print("   per stage median iterations", np.median(np.array(it), axis=0) if len(set(map(len, it))) == 1 else None)
    for s_i in range(len(json.loads(g.reasons.iloc[0]))):
        print("   stage", s_i, pd.Series([json.loads(s)[s_i] for s in g.reasons]).value_counts().to_dict())
t = sw.groupby(["L", "M"]).agg(E=("E_checked", "mean"), sec=("seconds", "mean"), off=("E", "size"))
sw = sw.assign(off=(np.abs(sw.E - sw.E_checked) / sw.E_checked > 0.01))
print(sw.groupby(["L", "M"]).E_checked.mean().unstack().round(2).to_string())
print(sw.groupby(["L", "M"]).seconds.mean().unstack().round(1).to_string())
print(sw.groupby(["L", "M"]).off.sum().unstack().to_string())
print("n per cell", sw.groupby(["L", "M"]).size().unique())
