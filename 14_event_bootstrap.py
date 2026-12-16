"""
14_event_bootstrap.py -- Event-level pathology loss for every DL architecture, with patient-cluster bootstrap CIs.
Definitions as in script 11 (unit order replayed; reject = score >= t80 of that test set):
  TUEV epileptiform event = epileptiform units of one recording with the same onset second; complete rejection ("lost")
       = all channels rejected, any-channel rejection ("touched") = >= 1 channel rejected.
  TUAR seizure: per second, completely rejected when every seizure channel is rejected; seizure time with complete
       rejection = mean over seizure seconds
       of a fold (per-second weighting, as script 12; script 11 averages per event instead).
Models per architecture (main, cnn, eegnet, shallow, conformer): joint tuar+tuev+pm path-neg with w chosen on validation (w from
results/architectures_per_fold.csv) and TUAR-only tuar path-none plain; energy hf / maxabs from the main joint runs.
CI: patient-cluster bootstrap, B = 10000, seed 42, thresholds fixed. TUEV test patients are the same in every fold -> one
shared draw; TUAR -> per-fold draws. Value = mean over the 5 folds. Differences joint - TUAR-only per architecture, with
p = two-sided bootstrap p, Holm-adjusted over the five architectures (p_holm). Joint is also compared with energy hf.
OUT results/event_bootstrap.csv/.txt
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, h5py

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
import partition as PS
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; LR, SEG, NB = 10, 10, 100; NBOOT = 10000
JOINT, TONLY = "tuar+tuev+pm_path-neg", "tuar_path-none"
ARCHS = ["main", "cnn", "eegnet", "shallow", "conformer"]
W = pd.read_csv(H / "results" / "architectures_per_fold.csv")


def unit_index(ds, fold):
    """rec, bin of each test unit in the order of test_<ds>.npz (copied from script 11)."""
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
    out[("energy", "hf")] = (JOINT, "hf"); out[("energy", "maxabs")] = (JOINT, "maxabs")
    return out


# per[(ds, model, metric)][fold] = (patient per item, value per item)
per = {}
for ds in ["tuev", "tuar"]:
    for fold in range(1, 6):
        rec, b = unit_index(ds, fold)
        for key, (run, w) in models(fold).items():
            z = np.load(H / "runs" / f"{run}_fold{fold}_run1" / f"test_{ds}.npz")
            if isinstance(w, str): s = z[w].astype(np.float64)
            else: P = z["P"].astype(np.float32); s = P[:, 5] * (1 - P[:, 6]) ** w
            assert len(s) == len(rec), (ds, fold, key, len(s), len(rec))
            art, path = sets(ds, z["cov"].astype(np.float32), z["union"])
            rej = s >= np.quantile(s[art], 0.2)
            df = pd.DataFrame(dict(rec=rec[path], t=b[path] // LR if ds == "tuar" else b[path], rej=rej[path], pat=z["patient"][path]))
            g = df.groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"), touched=("rej", "any"))
            mets = ["lost", "touched"] if ds == "tuev" else ["lost"]
            for m in mets: per.setdefault((ds, key, m), {})[fold] = (g.pat.values, g[m].values.astype(float))
        print(f"{ds} fold {fold} done", flush=True)

rng = np.random.default_rng(42)
PAT = {}
for (ds, key, m), d in per.items():
    for f, (p, _) in d.items(): PAT.setdefault((ds, f), set()).update(p.tolist())
PAT = {k: np.array(sorted(v)) for k, v in PAT.items()}
# bootstrap multiplicity per patient: TUEV one shared draw for all folds (same test patients), TUAR independent per fold
BW = {}
for ds in ["tuev", "tuar"]:
    if ds == "tuev":
        allp = np.array(sorted(set().union(*[set(PAT[(ds, f)].tolist()) for f in range(1, 6)])))
        C = np.stack([np.bincount(rng.integers(0, len(allp), len(allp)), minlength=len(allp)) for _ in range(NBOOT)])
        for f in range(1, 6): BW[(ds, f)] = (allp, C)
    else:
        for f in range(1, 6):
            p = PAT[(ds, f)]; BW[(ds, f)] = (p, np.stack([np.bincount(rng.integers(0, len(p), len(p)), minlength=len(p)) for _ in range(NBOOT)]))


def boot(ds, key, m):
    """-> point estimate (mean over folds) and (NBOOT,) bootstrap distribution."""
    pt, bs = [], []
    for f, (p, v) in per[(ds, key, m)].items():
        allp, C = BW[(ds, f)]; idx = np.searchsorted(allp, p)
        sm = np.bincount(idx, weights=v, minlength=len(allp)); n = np.bincount(idx, minlength=len(allp)).astype(float)
        pt.append(v.mean()); num, den = C @ sm, C @ n
        bs.append(np.where(den > 0, num / np.maximum(den, 1), np.nan))
    return float(np.mean(pt)), np.nanmean(np.stack(bs), 0)


rows = []
# Display names (26 Nov 2026): "lost / touched" replaced by complete / any-channel rejection, after the event-based
# scoring terms of SzCORE (Dan et al. 2024). Internal keys stay "lost" / "touched".
LAB = {("tuev", "lost"): "TUEV epileptiform events, complete rejection",
       ("tuev", "touched"): "TUEV epileptiform events, any-channel rejection",
       ("tuar", "lost"): "TUAR seizure time, complete rejection"}
DIST = {}
for (ds, m), lab in LAB.items():
    for key in sorted({k for (d_, k, m_) in per if d_ == ds and m_ == m}):
        v, bs = boot(ds, key, m); DIST[(ds, m, key)] = bs
        rows.append(dict(metric=lab, arch=key[0], model=key[1], value=v, ci_lo=np.nanquantile(bs, 0.025), ci_hi=np.nanquantile(bs, 0.975),
                         folds=len(per[(ds, key, m)])))
    for a, ref in [(a, r_) for r_ in (("TUAR-only",), ("energy", "hf")) for a in ARCHS]:
        rk = (a, "TUAR-only") if ref == ("TUAR-only",) else ref
        if (ds, m, (a, "joint")) not in DIST or (ds, m, rk) not in DIST: continue
        d = DIST[(ds, m, (a, "joint"))] - DIST[(ds, m, rk)]; d = d[np.isfinite(d)]
        rows.append(dict(metric=lab, arch=a, model="DIFF joint - " + ("TUAR-only" if rk[0] == a else "energy hf"), value=np.nan,
                         ci_lo=np.quantile(d, 0.025), ci_hi=np.quantile(d, 0.975),
                         p_boot=min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
R = pd.DataFrame(rows)
# fix DIFF point estimates explicitly (joint - TUAR-only)
for i, r in R[R.model.str.startswith("DIFF")].iterrows():
    q = R[(R.metric == r.metric) & (R.arch == r.arch)].set_index("model").value
    e = R[(R.metric == r.metric) & (R.arch == "energy") & (R.model == "hf")].value.iloc[0]
    R.loc[i, "value"] = q["joint"] - (q["TUAR-only"] if r.model.endswith("TUAR-only") else e)


def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
    return out


R["p_holm"] = np.nan                      # Holm over the five architectures, per metric and per comparison
for (mt, md), g in R[R.model.str.startswith("DIFF")].groupby(["metric", "model"]): R.loc[g.index, "p_holm"] = holm(g.p_boot.values)
R.to_csv(H / "results" / "event_bootstrap.csv", index=False)
pd.set_option("display.width", 220)
txt = R.round(4).to_string(index=False); (H / "results" / "event_bootstrap.txt").write_text(txt, encoding="utf-8"); print(txt)
