"""
15_validation_threshold.py -- Threshold set without test labels and per-class event results.
  (1) The main analysis sets tau_0.8 on the test artifact scores (equal sensitivity for every detector). Here the
      threshold is set on the TUAR VALIDATION set of the same fold (20th percentile of the validation artifact scores,
      i.e. 80 % validation sensitivity) and applied unchanged to the test sets. Reported per model: the artifact
      sensitivity reached on each test corpus, the rejection of clean and epileptiform units, the TUEV event rates
      (complete / any-channel), and the TUAR seizure time with complete rejection. Joint - TUAR-only differences of
      the event rates: patient-cluster bootstrap (B = 10000, seed 42, same design as script 14), Holm over the five
      deep learning architectures.
  (2) TUEV event rates per discharge class (SPSW, GPED, PLED) at both thresholds (test tau_0.8 and validation
      threshold); an event takes the class that covers most of its units.
Models: per architecture the joint detector (pathology-aware score, w chosen on validation, from
results/architectures_per_fold.csv) and the TUAR-only detector; energy 30-100 Hz and max|x| (validation threshold from the
same val_tuar.npz). Unit order replayed as in scripts 11 and 14.
OUT results/validation_threshold.csv/.txt, results/event_per_class.csv/.txt
RUN python 15_validation_threshold.py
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
CLS = ["SPSW", "GPED", "PLED"]


def unit_index(ds, fold):
    """rec, bin of each test unit in the order of test_<ds>.npz (copied from scripts 11 and 14)."""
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
    """artifact, clean, pathological units (definitions of script 12)."""
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar":
        art = has(FAM); path = has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    elif ds == "tuev":
        art = has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0); path = has(CLS) & ((U & K.ANY_ART) == 0)
    else:
        art = (U & K.ANY_ART) != 0; path = np.zeros(len(U), bool)
    clean = ((U & (K.ANY_ART | K.ANY_PATH)) == 0) & ~art & ~path
    return art, clean, path


def score(z, w):
    if isinstance(w, str): return z[w].astype(np.float64)
    P = z["P"].astype(np.float32); return P[:, 5] * (1 - P[:, 6]) ** w


def models(fold):
    out = {}
    for a in ARCHS:
        sfx = "" if a == "main" else "_" + a
        w = W.query("arch == @a and cfg == @JOINT and fold == @fold and score == 'pathology-aware'").w
        if len(w) and (H / "runs" / f"{JOINT}{sfx}_fold{fold}_run1").exists(): out[(a, "joint")] = (f"{JOINT}{sfx}", float(w.iloc[0]))
        if (H / "runs" / f"{TONLY}{sfx}_fold{fold}_run1").exists(): out[(a, "TUAR-only")] = (f"{TONLY}{sfx}", 0.0)
    out[("energy", "hf")] = (JOINT, "hf"); out[("energy", "maxabs")] = (JOINT, "maxabs")
    return out


IDX = {}
rows, per, cls_rows = [], {}, []
for fold in range(1, 6):
    for key, (run, w) in models(fold).items():
        d = H / "runs" / f"{run}_fold{fold}_run1"
        zv = np.load(d / "val_tuar.npz"); sv = score(zv, w)
        art_v, _, _ = sets("tuar", zv["cov"].astype(np.float32), zv["union"])
        thr = {"val": float(np.quantile(sv[art_v], 0.2))}
        for ds in ["tuev", "tuar", "pm"]:
            z = np.load(d / f"test_{ds}.npz"); s = score(z, w)
            art, clean, path = sets(ds, z["cov"].astype(np.float32), z["union"])
            thr["test"] = float(np.quantile(s[art], 0.2))
            for tname in ("test", "val"):
                rej = s >= thr[tname]
                r = dict(arch=key[0], model=key[1], fold=fold, ds=ds, threshold=tname,
                         sens_art=rej[art].mean(), rej_clean=rej[clean].mean() if clean.any() else np.nan,
                         rej_path=rej[path].mean() if path.any() else np.nan)
                if ds in ("tuev", "tuar"):
                    if (ds, fold) not in IDX: IDX[(ds, fold)] = unit_index(ds, fold)
                    rec, b = IDX[(ds, fold)]; assert len(rec) == len(s), (ds, fold, key)
                    df = pd.DataFrame(dict(rec=rec[path], t=b[path] // LR if ds == "tuar" else b[path], rej=rej[path],
                                           pat=z["patient"][path]))
                    if ds == "tuev":
                        cv = z["cov"].astype(np.float32)[path]
                        df["cls"] = np.array(CLS)[np.argmax(np.stack([cv[:, B[c]] for c in CLS], 1), 1)]
                    g = df.groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"), touched=("rej", "any"),
                                                     **({"cls": ("cls", lambda x: x.value_counts().index[0])} if ds == "tuev" else {}))
                    for m in (["lost", "touched"] if ds == "tuev" else ["lost"]):
                        r[m] = g[m].mean()
                        per.setdefault((tname, ds, key, m), {})[fold] = (g.pat.values, g[m].values.astype(float))
                    if ds == "tuev":
                        for c in CLS:
                            gc = g[g.cls == c]
                            cls_rows.append(dict(arch=key[0], model=key[1], fold=fold, threshold=tname, cls=c, n_events=len(gc),
                                                 complete=gc.lost.mean() if len(gc) else np.nan,
                                                 any_channel=gc.touched.mean() if len(gc) else np.nan))
                rows.append(r)
    print(f"fold {fold} done", flush=True)

R = pd.DataFrame(rows)

# ---------------- bootstrap of joint - TUAR-only at the validation threshold (design of script 14) ----------------
rng = np.random.default_rng(42)
PAT = {}
for (tn, ds, key, m), dd in per.items():
    for f, (p, _) in dd.items(): PAT.setdefault((ds, f), set()).update(p.tolist())
BW = {}
allp = np.array(sorted(set().union(*[PAT[("tuev", f)] for f in range(1, 6)])))
C = np.stack([np.bincount(rng.integers(0, len(allp), len(allp)), minlength=len(allp)) for _ in range(NBOOT)])
for f in range(1, 6): BW[("tuev", f)] = (allp, C)
for f in range(1, 6):
    p = np.array(sorted(PAT[("tuar", f)])); BW[("tuar", f)] = (p, np.stack([np.bincount(rng.integers(0, len(p), len(p)), minlength=len(p)) for _ in range(NBOOT)]))


def boot(tn, ds, key, m):
    pt, bs = [], []
    for f, (p, v) in per[(tn, ds, key, m)].items():
        ap_, Cm = BW[(ds, f)]; idx = np.searchsorted(ap_, p)
        sm = np.bincount(idx, weights=v, minlength=len(ap_)); n = np.bincount(idx, minlength=len(ap_)).astype(float)
        pt.append(v.mean()); bs.append(np.where(Cm @ n > 0, (Cm @ sm) / np.maximum(Cm @ n, 1), np.nan))
    return float(np.mean(pt)), np.nanmean(np.stack(bs), 0)


def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
    return out


D = []
for ds, m in [("tuev", "lost"), ("tuev", "touched"), ("tuar", "lost")]:
    for a in ARCHS:
        if ("val", ds, (a, "joint"), m) not in per or ("val", ds, (a, "TUAR-only"), m) not in per: continue
        vj, bj = boot("val", ds, (a, "joint"), m); vt, bt = boot("val", ds, (a, "TUAR-only"), m)
        d = bj - bt; d = d[np.isfinite(d)]
        D.append(dict(ds=ds, metric=m, arch=a, joint=vj, tuar_only=vt, diff=vj - vt, ci_lo=np.quantile(d, 0.025),
                      ci_hi=np.quantile(d, 0.975), p_boot=min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
D = pd.DataFrame(D)
D["p_holm"] = np.nan
for (ds, m), g in D.groupby(["ds", "metric"]): D.loc[g.index, "p_holm"] = holm(g.p_boot.values)

S = R.groupby(["threshold", "ds", "arch", "model"]).mean(numeric_only=True).drop(columns="fold").round(4)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
txt = ("Means over 5 folds. threshold = test: tau_0.8 on the test artifact scores; val: 20th percentile of the TUAR "
       "validation artifact scores of the same fold.\n\n" + S.to_string() +
       "\n\nJoint - TUAR-only at the validation threshold (bootstrap B = 10000, Holm over architectures)\n" +
       D.round(4).to_string(index=False))
R.to_csv(H / "results" / "validation_threshold.csv", index=False); D.to_csv(H / "results" / "validation_threshold_diff.csv", index=False)
(H / "results" / "validation_threshold.txt").write_text(txt, encoding="utf-8")
CR = pd.DataFrame(cls_rows); CR.to_csv(H / "results" / "event_per_class.csv", index=False)
CS = CR.groupby(["threshold", "cls", "arch", "model"]).agg(n_events=("n_events", "mean"), complete=("complete", "mean"),
                                                           any_channel=("any_channel", "mean")).round(4)
(H / "results" / "event_per_class.txt").write_text("TUEV events per discharge class, means over 5 folds\n\n" + CS.to_string(), encoding="utf-8")
print(txt); print(CS.to_string())
