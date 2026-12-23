"""
28_peh2022_tuev.py -- TUEV: published detector (Peh et al. 2022, script 27) against the joint detectors.
Rejection of epileptiform units and events at 80 % artifact sensitivity; definitions, w, draws and seeds as scripts 14/17.
Patient bootstrap (fold models fixed) and hierarchical bootstrap (folds, then patients), B = 10000, seed 42; paired
differences joint - Peh and TUAR-only - Peh, Holm over the five architectures. Primary Peh score = "peh" (set in advance).
OUT results/peh_tuev.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; NB = 10000
src = (H / "17_hierarchical_bootstrap.py").read_text(encoding="utf-8"); ns = {"__file__": str(H / "x.py")}
exec(src[: src.index("# per[(alpha, ds, key, metric)]")], ns)
rng = np.random.default_rng(42); per = {}
for f in range(1, 6):
    rec, b = ns["unit_index"]("tuev", f); z0 = np.load(H / f"runs_peh/fold{f}_run1/test_tuev.npz")
    art, path = ns["sets"]("tuev", z0["cov"].astype(np.float32), z0["union"]); pat = z0["patient"][path]
    S = {("peh", "peh"): z0["s"], ("peh", "peh_max"): z0["Z"].max(1), ("energy", "hf"): z0["hf"]}
    for k, (run, w) in ns["models"](f).items():
        P = np.load(H / "runs" / f"{run}_fold{f}_run1" / "test_tuev.npz")["P"].astype(np.float32); S[k] = P[:, 5] * (1 - P[:, 6]) ** w
    for k, s in S.items():
        s = np.asarray(s, np.float64); assert len(s) == len(rec)
        rej = s >= np.quantile(s[art], 0.2)
        g = pd.DataFrame(dict(rec=rec[path], t=b[path], rej=rej[path], pat=pat)).groupby(["rec", "t"]).agg(pat=("pat", "first"), a=("rej", "all"), o=("rej", "any"))
        per[("complete", k, f)] = (g.pat.values, g.a.values * 1.0); per[("any_channel", k, f)] = (g.pat.values, g.o.values * 1.0)
        per[("units", k, f)] = (pat, rej[path] * 1.0)
allp = np.array(sorted({p for (m, k, f), (q, _) in per.items() if m == "complete" for p in q.tolist()}))
C = np.stack([np.bincount(rng.integers(0, len(allp), len(allp)), minlength=len(allp)) for _ in range(NB)]); FD = rng.integers(0, 5, (NB, 5))


def rate(m, k):
    pt, bs = [], []
    for f in range(1, 6):
        p, v = per[(m, k, f)]; i = np.searchsorted(allp, p); ok = (i < len(allp)); i, v = i[ok], v[ok]
        bs.append((C @ np.bincount(i, v, len(allp))) / np.maximum(C @ np.bincount(i, minlength=len(allp)), 1)); pt.append(v.mean())
    return np.mean(pt), np.stack(bs, 1)


pv = lambda d: min(1.0, max(1 / NB, 2 * min((d <= 0).mean(), (d >= 0).mean()))); rows = []
keys = sorted({k for _, k, _ in per})
for m in ("complete", "any_channel", "units"):
    Q = {k: rate(m, k) for k in keys}; p0, b0 = Q[("peh", "peh")]
    for k in keys:
        v, bb = Q[k]; r = dict(metric=m, arch=k[0], model=k[1], value=v, lo=np.quantile(bb.mean(1), .025), hi=np.quantile(bb.mean(1), .975))
        if k != ("peh", "peh"):
            d = bb - b0; dh = np.take_along_axis(d, FD, 1).mean(1)
            r.update(diff=v - p0, d_lo=np.quantile(d.mean(1), .025), d_hi=np.quantile(d.mean(1), .975), p=pv(d.mean(1)), h_lo=np.quantile(dh, .025), h_hi=np.quantile(dh, .975), p_h=pv(dh))
        rows.append(r)
R = pd.DataFrame(rows)
for _, g in R[R.model.isin(["joint", "TUAR-only"])].groupby(["metric", "model"]):
    for c in ("p", "p_h"): R.loc[g.index, c + "_holm"] = ns["holm"](g[c].values) if "holm" in ns else np.nan
if "holm" not in ns:
    def holm(p):
        o = np.argsort(p); out = np.empty(len(p)); run = 0.0
        for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
        return out
    for _, g in R[R.model.isin(["joint", "TUAR-only"])].groupby(["metric", "model"]):
        for c in ("p", "p_h"): R.loc[g.index, c + "_holm"] = holm(g[c].values)
R.to_csv(H / "results" / "peh_tuev.csv", index=False); pd.set_option("display.width", 260, "display.max_columns", 30); print(R.round(4).to_string(index=False))
