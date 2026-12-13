from common import *
from scipy.stats import spearmanr
runs = pd.read_csv(RES/"timing_runs.csv"); units = pd.read_csv(RES/"timing_units.csv"); small = pd.read_csv(RES/"timing_runs_dl_small.csv"); su = pd.read_csv(RES/"timing_units_dl_small.csv")
for df, uf in [(runs, units), (small, su)]:
    g = df.groupby("config", sort=False)
    t = g[["compute_seconds","setup_seconds","total_seconds"]].median(); t["n"] = g.size(); t["min"] = g.compute_seconds.min(); t["max"] = g.compute_seconds.max()
    print(t.round(2).to_string())
    D = {}
    for c, d in uf[(uf.repeat == 1) & (uf.unit == "pair")].groupby("config", sort=False):
        D[c] = matrix(None, "distance", d)
    for c, d in D.items():
        s = silhouette(d); print(f"{c:12s} 1NN {nn_acc(d).sum()} LOSO {nn_acc(d,True).sum()} sil {s.mean():.3f} dbar {d[iu].mean():.3f}" if not c.startswith("sig") else f"{c:12s} 1NN {nn_acc(d).sum()} LOSO {nn_acc(d,True).sum()} sil {s.mean():.3f}")
    keys = [k for k in D if not k.startswith("sig")]
    base = "dp_D5_r1" if "dp_D5_r1" in D else None
    if base:
        for k in keys:
            if k.startswith("dp") and k != base:
                x, y = D[base][iu], D[k][iu]; print(f"  {k} vs {base}: rank {spearmanr(x,y)[0]:.4f} lower on {(y<x).sum()} maxrel {np.max(np.abs(x-y)/np.minimum(x,y)):.4f} max rel to base {np.max(np.abs(y-x)/x):.4f} dbar change {y.mean()/x.mean()-1:.4f}")
        x, y = D["dl_K1024"][iu], D["dl_K4096"][iu]; print(f"  K: lower {(y<x).sum()} dbar {y.mean()/x.mean()-1:.4f} rank {spearmanr(x,y)[0]:.4f} maxrel {np.max(np.abs(y-x)/x):.4f}")
    if base is None:
        full = matrix("dl_L10_M15_K1024.csv", "dl_distance")
        for k in keys:
            x, y = full[iu], D[k][iu]; print(f"  {k} vs main: higher on {(y>x).sum()} dbar {y.mean()/x.mean()-1:.4f} rank {spearmanr(x,y)[0]:.4f}")
    sk = [k for k in D if k.startswith("sig")]
    if len(sk) == 2:
        x, y = D[sk[0]][iu], D[sk[1]][iu]; print("  sig", sk, "rank", round(spearmanr(x,y)[0],3), "mean rel", np.mean(np.abs(y-x)/x), "max rel", np.max(np.abs(y-x)/x))
print(units.unit.unique(), sorted(units.config.unique()))
for lvl in (3,):
    for pre in ["sig_study_xc_norms", "sig_study_norms"]:
        N = pd.read_csv(RES/f"{pre}_level{lvl}.csv")
        p = N.pivot(index="anim", columns="level", values="norm") ** 2; sh = p.div(p.sum(axis=1), axis=0)
        print(pre, "share min/max per level:", {int(c): (round(sh[c].min(),6), round(sh[c].max(),6)) for c in sh})
chk = pd.read_csv(RES/"dl_study_checked.csv")
for s, g in chk.groupby("setting"):
    if s == "DP": continue
    off = (np.abs(g.E - g.E_checked)/g.E_checked > 0.01).sum(); print("checked", s, len(g), "off>1%:", off)
for f in ["dp_depth9.csv","dp_depth9_fast.csv","dp_depth9_fixed.csv"]:
    d = pd.read_csv(RES/f); d = d[d.id1 != d.id2]
    print(f, len(d), "sum s", d.seconds.sum()/3600, "h; mean", d.seconds.mean())
a = matrix("dp_depth9_fixed.csv","dp_distance"); b = matrix("dp_depth9_fast.csv","dp_distance"); c = matrix("dp_depth9.csv","dp_distance")
for nm, x, y in [("fixed(ref) vs fast", a, b), ("zero-init(orig) vs fixed", c, a)]:
    d = y[iu]-x[iu]; print(nm, "max abs", np.abs(d).max(), "max rel", np.max(np.abs(d)/x[iu]), "n>1e-9", (np.abs(d)>1e-9).sum(), "mean", d.mean(), "rank", spearmanr(x[iu],y[iu])[0])
for nm, D in [("zero-init", c), ("fixed", a)]:
    print(nm, "1NN", nn_acc(D).sum(), "LOSO", nn_acc(D,True).sum(), "sil", silhouette(D).mean().round(3), "dbar", D[iu].mean().round(3))
