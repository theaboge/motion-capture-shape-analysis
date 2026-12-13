from common import *
k = pd.read_csv(DRAFT_RESULTS / "known.csv"); k["ok"] = k.max_error < 0.03
g = k.groupby(["kind", "strength", "method"]).agg(ok=("ok", "sum"), n=("ok", "size"), med=("max_error", "median"), dist=("distance", "median"), exact=("distance_exact", "median"), ident=("identity", "median"), sec=("seconds", "median"))
print(g.to_string())
print(k.groupby("method").agg(ok=("ok", "sum"), n=("ok", "size"), med=("max_error", "median")))
w = k.pivot_table(index=["kind", "strength", "anim"], columns="method", values="ok").astype(bool)
for a, b in [("DL", "DP5"), ("DL", "DP9"), ("DL", "DLnone"), ("DP9", "DP5")]:
    print(a, "only:", int((w[a] & ~w[b]).sum()), b, "only:", int((~w[a] & w[b]).sum()), "both fail", int((~w[a] & ~w[b]).sum()))
e = k.pivot_table(index=["kind", "strength", "anim"], columns="method", values="max_error")
for a, b in [("DL", "DP5"), ("DL", "DP9")]:
    for key, s in e.groupby(level=[0, 1]):
        print(a, "smaller error than", b, key, int((s[a] < s[b]).sum()), "of", len(s))
d = k.pivot_table(index=["kind", "strength", "anim"], columns="method", values="distance")
x = k.drop_duplicates(["kind", "strength", "anim"]).set_index(["kind", "strength", "anim"]).distance_exact
for m in d.columns:
    print(m, "distance below exact-phi distance:", int((d[m] < x.loc[d.index]).sum()))
