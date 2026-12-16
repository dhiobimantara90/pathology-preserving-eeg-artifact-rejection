"""
12_summary_architectures.py -- Does the joint-training / pathology-negative effect hold across architectures?
For each architecture (main = CNN+transformer, cnn = no transformer, eegnet, shallow = ShallowConvNet, conformer = EEG Conformer, lgbm) compare the joint model
(tuar+tuev+pm, path-neg) with the TUAR-only detector (tuar, path-none), 5-fold CV, run 1.
DL models: plain score p_ANY and pathology-aware p_ANY*(1-p_PATH)^w, w chosen on that fold's validation (criterion J of
script 08). LightGBM: one score (no PATH head). Energy baselines hf / maxabs from the main runs.
Channel level: AUROC art vs clean, AUROC art vs path, FPR path @ 80 % artifact sensitivity, per test set.
Event level (DL only; unit order replayed as in script 11): TUEV epileptiform events lost / touched,
TUAR seizure time lost. Joint vs TUAR-only within each architecture: Nadeau-Bengio corrected t-test over folds.
Threshold metrics (artifact = positive, clean + pathology = negative): AUPRC; precision / F1 / balanced accuracy at t80;
precision / recall / F1 / balanced accuracy at the F1-optimal threshold of TUAR validation (suffix _v; not for LightGBM,
which stores no validation scores); TUAR per-type recall at that threshold (rec_v_<TYPE>).
Missing runs are skipped; rerun when they exist.
Output: results/architectures_per_fold.csv, results/architectures_summary.txt
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, h5py
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
import partition as PS
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; WS = [0, 0.25, 0.5, 1, 2]; LR, SEG, NB = 10, 10, 100
ARCHS = ["main", "cnn", "eegnet", "shallow", "conformer", "lgbm"]
JOINT, TONLY = "tuar+tuev+pm_path-neg", "tuar_path-none"


def sets(ds, cov, U):
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), (U & (K.ANY_ART | K.ANY_PATH)) == 0, has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    if ds == "tuev": return (has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0), has(["BCKG"]) & ((U & (K.ANY_ART | K.ANY_PATH)) == 0),
                            has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0))
    return has(["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]), has(["BCKG"]) & ((U & K.ANY_ART) == 0), np.zeros(len(U), bool)


def auc(s, p, n): return roc_auc_score(np.r_[np.ones(p.sum()), np.zeros(n.sum())], np.r_[s[p], s[n]]) if p.sum() and n.sum() else np.nan
def score(P, w): return P[:, 5] * (1 - P[:, 6]) ** w


def binm(pred, art, neg, sfx):
    tp, fp = (pred & art).sum(), (pred & neg).sum(); fn, tn = (~pred & art).sum(), (~pred & neg).sum()
    pr = tp / (tp + fp) if tp + fp else np.nan; rc = tp / (tp + fn) if tp + fn else np.nan; sp = tn / (tn + fp) if tn + fp else np.nan
    return {f"prec{sfx}": pr, f"rec{sfx}": rc, f"f1{sfx}": 2 * pr * rc / (pr + rc) if pr + rc else np.nan, f"bacc{sfx}": (rc + sp) / 2}


def f1_thr(s, art, neg):
    """F1-optimal threshold (artifact vs clean + pathology) on validation scores."""
    p, r, t = precision_recall_curve(np.r_[np.ones(art.sum()), np.zeros(neg.sum())], np.r_[s[art], s[neg]])
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12); return float(t[np.argmax(f)])


def rundir(arch, cfg, fold):
    if arch == "lgbm": return H / "runs_lgbm" / f"{cfg}_fold{fold}"
    return H / "runs" / f"{cfg}{'' if arch == 'main' else '_' + arch}_fold{fold}_run1"


UIDX = {}
def unit_index(ds, fold):
    """(rec, bin) of each test unit in the order of 04_train_detector.eval_units (copied from script 11)."""
    if (ds, fold) in UIDX: return UIDX[(ds, fold)]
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
    UIDX[(ds, fold)] = (np.array(R), np.concatenate(T)); return UIDX[(ds, fold)]


def events(ds, fold, s, art, path):
    rec, b = unit_index(ds, fold); assert len(rec) == len(s), (ds, fold, len(rec), len(s))
    rej = s >= np.quantile(s[art], 0.2)
    df = pd.DataFrame(dict(rec=rec[path], t=b[path] // LR if ds == "tuar" else b[path], rej=rej[path]))
    if ds == "tuev":
        ev = df.groupby(["rec", "t"]).rej.agg(["all", "any"]); return dict(ev_lost=ev["all"].mean(), ev_touched=ev["any"].mean())
    sec = df.groupby(["rec", "t"]).rej.all().reset_index().sort_values(["rec", "t"])
    return dict(seiz_time_lost=sec.rej.mean())


def metrics(ds, fold, s, art, clean, path, ev, tv=None, cov=None):
    t = np.quantile(s[art], 0.2); neg = clean | path
    r = dict(auc_art_clean=auc(s, art, clean), auc_art_path=auc(s, art, path),
             fpr_path80=float((s[path] >= t).mean()) if path.any() else np.nan,
             auprc=average_precision_score(np.r_[np.ones(art.sum()), np.zeros(neg.sum())], np.r_[s[art], s[neg]]))
    r.update({k: v for k, v in binm(s >= t, art, neg, "_80").items() if k != "rec_80"})
    if tv is not None:
        r.update(binm(s >= tv, art, neg, "_v"))
        if ds == "tuar":
            for c in FAM:
                m = cov[:, B[c]] >= 0.5; r[f"rec_v_{c}"] = float((s[m] >= tv).mean()) if m.any() else np.nan
    if ev and ds in ("tuev", "tuar"): r.update(events(ds, fold, s, art, path))
    return r


rows = []
for arch in ARCHS:
    for cfg in (JOINT, TONLY):
        train = cfg.split("_path")[0].split("+")
        for fold in range(1, 6):
            d = rundir(arch, cfg, fold)
            if not (d / "test_tuev.npz").exists(): continue
            if arch == "lgbm":
                for ds in ["tuar", "tuev", "pm"]:
                    z = np.load(d / f"test_{ds}.npz"); art, clean, path = sets(ds, z["cov"].astype(np.float32), z["union"])
                    rows.append(dict(arch=arch, cfg=cfg, fold=fold, dataset=ds, score="plain", w=0,
                                     **metrics(ds, fold, z["s"].astype(np.float64), art, clean, path, False)))
                continue
            vals = {}
            for ds in train:
                z = np.load(d / f"val_{ds}.npz"); vals[ds] = (z["P"].astype(np.float32), *sets(ds, z["cov"].astype(np.float32), z["union"]))
            J = {}
            for w in WS:
                a1 = [auc(score(P, w), a_, c_) for P, a_, c_, p_ in vals.values()]
                a2 = [x for x in (auc(score(P, w), a_, p_) for P, a_, c_, p_ in vals.values()) if np.isfinite(x)]
                J[w] = 0.5 * np.nanmean(a1) + 0.5 * (np.mean(a2) if a2 else np.nanmean(a1))
            w_sel = max(J, key=J.get)
            Pv, av, cv, pv = vals["tuar"]; zv = np.load(d / "val_tuar.npz")
            TV = {w: f1_thr(score(Pv, w), av, cv | pv) for w in {0, w_sel}}
            for ds in ["tuar", "tuev", "pm"]:
                z = np.load(d / f"test_{ds}.npz"); P = z["P"].astype(np.float32); art, clean, path = sets(ds, z["cov"].astype(np.float32), z["union"])
                for tag, w in (("plain", 0), ("pathology-aware", w_sel)):
                    rows.append(dict(arch=arch, cfg=cfg, fold=fold, dataset=ds, score=tag, w=w,
                                     **metrics(ds, fold, score(P, w), art, clean, path, True, TV[w], z["cov"])))
                if arch == "main" and cfg == JOINT:
                    for nm in ("hf", "maxabs"):
                        rows.append(dict(arch="energy", cfg=nm, fold=fold, dataset=ds, score=nm, w=np.nan,
                                         **metrics(ds, fold, z[nm].astype(np.float64), art, clean, path, True,
                                                   f1_thr(zv[nm].astype(np.float64), av, cv | pv), z["cov"])))
            print(f"{arch} {cfg} fold{fold}: w = {w_sel}", flush=True)

R = pd.DataFrame(rows); R.to_csv(H / "results" / "architectures_per_fold.csv", index=False)
M = ["auc_art_clean", "auc_art_path", "fpr_path80", "ev_lost", "ev_touched", "seiz_time_lost", "auprc", "prec_80", "f1_80", "bacc_80",
     "prec_v", "rec_v", "f1_v", "bacc_v"] + [f"rec_v_{c}" for c in FAM]
M = [m for m in M if m in R]
G = R.groupby(["dataset", "arch", "cfg", "score"], sort=False)
S = G[M].mean().round(3).astype(str) + " ± " + G[M].std().round(3).astype(str); S["folds"] = G.size()
S = S.replace("nan ± nan", "-").reset_index()


def nb_test(diff, k=5):
    n = len(diff); v = diff.var(ddof=1)
    if n < 2 or v == 0: return np.nan
    t = diff.mean() / np.sqrt((1 / n + 1 / (k - 1)) * v); return 2 * stats.t.sf(abs(t), n - 1)


T = []   # joint (pathology-aware for DL, plain for lgbm) vs TUAR-only (plain), within each architecture
for arch in ARCHS:
    for ds in ["tuar", "tuev", "pm"]:
        sj = "plain" if arch == "lgbm" else "pathology-aware"
        a_ = R[(R.arch == arch) & (R.cfg == JOINT) & (R.dataset == ds) & (R.score == sj)].set_index("fold")
        b_ = R[(R.arch == arch) & (R.cfg == TONLY) & (R.dataset == ds) & (R.score == "plain")].set_index("fold")
        f = a_.index.intersection(b_.index)
        if len(f) < 2: continue
        for m in M:
            dlt = (a_.loc[f, m] - b_.loc[f, m]).values.astype(float)
            if np.isnan(dlt).all(): continue
            T.append(dict(arch=arch, dataset=ds, metric=m, folds=len(f), joint=a_.loc[f, m].mean(), tuar_only=b_.loc[f, m].mean(),
                          diff=dlt.mean(), p_nb=nb_test(dlt)))
T = pd.DataFrame(T)


def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
    return out


T["p_holm"] = np.nan                       # Holm over the architectures, per dataset and metric
for _, g in T.groupby(["dataset", "metric"]):
    ok = g.p_nb.notna(); T.loc[g.index[ok], "p_holm"] = holm(g.p_nb[ok].values)
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
txt = (S.to_string(index=False) + "\n\nJoint (tuar+tuev+pm path-neg, pathology-aware) vs TUAR-only (plain), per architecture; "
       "p_nb = Nadeau-Bengio, p_holm = Holm over architectures\n" + T.round(4).to_string(index=False))
(H / "results" / "architectures_summary.txt").write_text(txt, encoding="utf-8"); print(txt)
