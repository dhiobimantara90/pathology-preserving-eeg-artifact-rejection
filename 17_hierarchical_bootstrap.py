"""
17_hierarchical_bootstrap.py -- Two robustness analyses of the event-level results.

(1) Hierarchical bootstrap. Script 14 resamples test patients only, with the five fold models fixed, so that its
    intervals do not include the variation between trained models. Here each replicate first draws five folds with
    replacement (model variation) and then the test patients (TUEV: one shared draw, since the TUEV test patients are the
    same in every fold; TUAR: one draw per fold). Joint and TUAR-only use the same draws (paired difference).
(2) Sensitivity to the artifact sensitivity alpha: the threshold is the (1 - alpha) quantile of the scores of the test
    artifact units, alpha in {0.7, 0.8, 0.9}; patient bootstrap as in script 14 and hierarchical bootstrap.

Definitions, models, and w are those of script 14 (events, complete / any-channel rejection, TUAR seizure time).
B = 10000, seed 42. p = two-sided bootstrap p of the paired difference, Holm-adjusted over the five architectures.
OUT results/event_hierarchical_alpha.csv / .txt
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, h5py

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
import partition as PS
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; LR, SEG, NB = 10, 10, 100; NBOOT = 10000
JOINT, TONLY = "tuar+tuev+pm_path-neg", "tuar_path-none"
ARCHS = ["main", "cnn", "eegnet", "shallow", "conformer"]
ALPHAS = [0.7, 0.8, 0.9]
W = pd.read_csv(H / "results" / "architectures_per_fold.csv")


def unit_index(ds, fold):
    """rec, bin of each test unit in the order of test_<ds>.npz (identical to script 14)."""
    S = PS.splits(fold); R, T = [], []
    with h5py.File(H / "cache" / f"{ds}.h5", "r") as f:
        for k in f.keys():
            if S[k][2] != "test": continue
            lab = f[k]["lab"][:]; n10 = min(lab.shape[1], f[k]["sig"].shape[1] // 25)
            if n10 < NB: continue
            if ds != "tuev":
                starts = np.arange(0, n10 - NB + 1, NB)
                s_, d_, j_ = np.meshgrid(starts, np.arange(20), np.arange(SEG), indexing="ij")
                R += [k] * s_.size; T.append((s_ + j_ * LR).ravel())
            else:
                ann = lab[:, :n10] != 0
                st = ann & ~np.concatenate([np.zeros((20, 1), bool), ann[:, :-1]], 1)
                en = ann & ~np.concatenate([ann[:, 1:], np.zeros((20, 1), bool)], 1)
                ustart = np.zeros((20, n10 + NB), bool)
                for d in range(20):
                    for s0, e0 in zip(np.flatnonzero(st[d]), np.flatnonzero(en[d])): ustart[d, np.arange(s0, e0 + 1 - LR + 1, LR)] = True
                for o in np.unique(np.flatnonzero(st.any(0)) % LR):
                    starts = np.arange(o, n10 - NB + 1, NB)
                    if len(starts) == 0: continue
                    uidx = np.array([[s + j * LR for j in range(SEG)] for s in starts])
                    keep = np.stack([ustart[d][uidx] for d in range(20)], 1)
                    s_, d_, j_ = np.meshgrid(np.arange(len(starts)), np.arange(20), np.arange(SEG), indexing="ij")
                    R += [k] * int(keep.sum()); T.append(uidx[s_, j_][keep])
    return np.array(R), np.concatenate(T)


def sets(ds, cov, U):
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    return has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0), has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0)


def models(fold):
    out = {}
    for a in ARCHS:
        sfx = "" if a == "main" else "_" + a
        w = W.query("arch == @a and cfg == @JOINT and fold == @fold and score == 'pathology-aware'").w
        if len(w) and (H / "runs" / f"{JOINT}{sfx}_fold{fold}_run1").exists(): out[(a, "joint")] = (f"{JOINT}{sfx}", float(w.iloc[0]))
        if (H / "runs" / f"{TONLY}{sfx}_fold{fold}_run1").exists(): out[(a, "TUAR-only")] = (f"{TONLY}{sfx}", 0.0)
    return out


# per[(alpha, ds, key, metric)][fold] = (patient per item, value per item)
per = {}
for ds in ["tuev", "tuar"]:
    for fold in range(1, 6):
        rec, b = unit_index(ds, fold)
        for key, (run, w) in models(fold).items():
            z = np.load(H / "runs" / f"{run}_fold{fold}_run1" / f"test_{ds}.npz")
            P = z["P"].astype(np.float32); s = P[:, 5] * (1 - P[:, 6]) ** w
            assert len(s) == len(rec), (ds, fold, key)
            art, path = sets(ds, z["cov"].astype(np.float32), z["union"])
            for al in ALPHAS:
                rej = s >= np.quantile(s[art], 1 - al)
                df = pd.DataFrame(dict(rec=rec[path], t=b[path] // LR if ds == "tuar" else b[path], rej=rej[path], pat=z["patient"][path]))
                g = df.groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"), touched=("rej", "any"))
                for m in (["lost", "touched"] if ds == "tuev" else ["lost"]):
                    per.setdefault((al, ds, key, m), {})[fold] = (g.pat.values, g[m].values.astype(float))
        print(f"{ds} fold {fold} done", flush=True)

rng = np.random.default_rng(42)
PAT = {}
for (al, ds, key, m), d in per.items():
    for f, (p, _) in d.items(): PAT.setdefault((ds, f), set()).update(p.tolist())
PAT = {k: np.array(sorted(v)) for k, v in PAT.items()}
BW = {}
for ds in ["tuev", "tuar"]:
    if ds == "tuev":
        allp = np.array(sorted(set().union(*[set(PAT[(ds, f)].tolist()) for f in range(1, 6)])))
        C = np.stack([np.bincount(rng.integers(0, len(allp), len(allp)), minlength=len(allp)) for _ in range(NBOOT)])
        for f in range(1, 6): BW[(ds, f)] = (allp, C)
    else:
        for f in range(1, 6):
            p = PAT[(ds, f)]; BW[(ds, f)] = (p, np.stack([np.bincount(rng.integers(0, len(p), len(p)), minlength=len(p)) for _ in range(NBOOT)]))
FOLDS = rng.integers(0, 5, size=(NBOOT, 5))          # fold draw of the hierarchical bootstrap, shared by all models


def per_fold(al, ds, key, m):
    """-> point value per fold (5,) and bootstrap rate per fold (NBOOT, 5) under the patient draws."""
    pt, bs = [], []
    for f in range(1, 6):
        p, v = per[(al, ds, key, m)][f]
        allp, C = BW[(ds, f)]; idx = np.searchsorted(allp, p)
        sm = np.bincount(idx, weights=v, minlength=len(allp)); n = np.bincount(idx, minlength=len(allp)).astype(float)
        num, den = C @ sm, C @ n
        pt.append(v.mean()); bs.append(np.where(den > 0, num / np.maximum(den, 1), np.nan))
    return np.array(pt), np.stack(bs, 1)


def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
    return out


def pval(d):
    d = d[np.isfinite(d)]
    return min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))


LAB = {("tuev", "lost"): "TUEV complete rejection", ("tuev", "touched"): "TUEV any-channel rejection",
       ("tuar", "lost"): "TUAR seizure time, complete rejection"}
rows = []
for al in ALPHAS:
    for (ds, m), lab in LAB.items():
        for a in ARCHS:
            pj, bj = per_fold(al, ds, (a, "joint"), m)
            pt, bt = per_fold(al, ds, (a, "TUAR-only"), m)
            dpat = np.nanmean(bj - bt, 1)                                   # patient bootstrap (script 14)
            dh = np.nanmean(np.take_along_axis(bj - bt, FOLDS, 1), 1)       # folds, then patients
            for kind, d in [("patient", dpat), ("hierarchical", dh)]:
                rows.append(dict(alpha=al, metric=lab, arch=a, bootstrap=kind, tuar_only=pt.mean(), joint=pj.mean(),
                                 diff=pj.mean() - pt.mean(), ci_lo=np.nanquantile(d, 0.025), ci_hi=np.nanquantile(d, 0.975),
                                 p_boot=pval(d)))
R = pd.DataFrame(rows)
R["p_holm"] = np.nan
for _, g in R.groupby(["alpha", "metric", "bootstrap"]): R.loc[g.index, "p_holm"] = holm(g.p_boot.values)
R.to_csv(H / "results" / "event_hierarchical_alpha.csv", index=False)
pd.set_option("display.width", 220)
txt = R.assign(**{c: 100 * R[c] for c in ["tuar_only", "joint", "diff", "ci_lo", "ci_hi"]}).round(4).to_string(index=False)
(H / "results" / "event_hierarchical_alpha.txt").write_text(txt, encoding="utf-8"); print(txt)
