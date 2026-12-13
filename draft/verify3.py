from common import *
from scipy.stats import spearmanr
a = matrix("signatures_xc.csv","signature_distance"); b = matrix("signatures_xc_k4.csv","signature_distance"); x, y = a[iu], b[iu]
print("xc k3 vs k4: rank", spearmanr(x,y)[0], "mean rel", np.mean(np.abs(y-x)/x), "max rel", np.max(np.abs(y-x)/x))
for f in ["dl_study_smoothing_known.csv"]:
    d = pd.read_csv(RES/f); d["ok"] = d.max_error < 0.03
    print(d.groupby(["kind","strength","smoothing"]).agg(ok=("ok","sum"), n=("ok","size"), med=("max_error","median")))
k = pd.read_csv(RES/"known_warps_dp_dl.csv"); print(k.pivot_table(index=["kind","strength","frames"], columns="method", values="distance"))
d = pd.read_csv(RES/"dp_study_known.csv"); print(d.groupby(["strength","frames","depth","refine"])[["max_error","distance","distance_exact"]].median().head(40))
