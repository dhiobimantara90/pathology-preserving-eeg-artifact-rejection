"""
05_train_lightgbm.py -- Simple learned baseline on CPU: LightGBM on the 10 per-unit energy features of common
(5 absolute + 5 recording-relative), one binary output 'any artifact' per derivation-second.
Same splits (partition), same unit definitions and test sets as 04_train_detector.py.
Targets (as the ANY head): TUAR artifact >= 50 % -> 1, no artifact -> 0; TUEV (EYEM|ARTF) >= 50 % -> 1,
annotated without artifact -> 0; PhysioMotion artifact >= 50 % -> 1, baseline without artifact -> 0.
--path none: seconds with pathology (TUAR seizure, TUEV SPSW/GPED/PLED) are removed from training;
--path neg : they stay as negatives. Training units are subsampled to <= 800k per dataset.
RUN  python 05_train_lightgbm.py --train tuar,tuev --path neg
OUT  runs_lgbm/<name>/metrics.csv
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common as K, partition as PS

ap = argparse.ArgumentParser(); ap.add_argument("--train", default="tuar,tuev"); ap.add_argument("--path", default="neg")
ap.add_argument("--fold", type=int, default=1); a = ap.parse_args()
TRAIN = a.train.split(","); name = f"{'+'.join(TRAIN)}_path-{a.path}_fold{a.fold}"
OUT = HERE / "runs_lgbm" / name; OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
S = PS.splits(a.fold); B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]
FEATS = K.FEATS + [f + "_rel" for f in K.FEATS]; rng = np.random.default_rng(42)


def units(ds, split):
    recs = [k for k, (d, _, s) in S.items() if d == ds and s == split]
    X, C, U, P = [], [], [], []
    for u in K.iter_units(HERE / "cache" / f"{ds}.h5", recs=recs):
        X.append(np.stack([u["feats"][f].reshape(-1) for f in FEATS], 1)); C.append(u["cov"].reshape(-1, 15))
        U.append(u["union"].reshape(-1)); P += [u["attrs"]["patient"]] * len(U[-1])
    return np.concatenate(X).astype(np.float32), np.concatenate(C), np.concatenate(U), np.array(P)


def has(C, names): return np.any(np.stack([C[:, B[c]] >= 0.5 for c in names], 1), 1)


def sets(ds, C, U):
    if ds == "tuar":
        art = has(C, FAM); clean = (U & (K.ANY_ART | K.ANY_PATH)) == 0; path = has(C, ["SEIZ"]) & ((U & K.ANY_ART) == 0)
    elif ds == "tuev":
        art = has(C, ["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0); clean = has(C, ["BCKG"]) & ((U & (K.ANY_ART | K.ANY_PATH)) == 0)
        path = has(C, ["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0)
    else:
        art = has(C, ["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]); clean = has(C, ["BCKG"]) & ((U & K.ANY_ART) == 0)
        path = np.zeros(len(U), bool)
    return art, clean, path


def train_xy(ds, split, cap):
    X, C, U, _ = units(ds, split); art, clean, path = sets(ds, C, U)
    neg = clean | path if a.path == "neg" else clean & ((U & K.ANY_PATH) == 0)
    idx = np.flatnonzero(art | neg)
    if len(idx) > cap: idx = rng.choice(idx, cap, replace=False)
    print(f"  {ds}/{split}: {len(idx):,} units (art {art[idx].sum():,}, path-neg {(path & neg)[idx].sum():,})", flush=True)
    return X[idx], art[idx].astype(int)


Xt, yt, Xv, yv = [], [], [], []
for ds in TRAIN:
    x, y = train_xy(ds, "train", 800_000); Xt.append(x); yt.append(y)
    x, y = train_xy(ds, "val", 200_000); Xv.append(x); yv.append(y)
Xt, yt, Xv, yv = map(np.concatenate, (Xt, yt, Xv, yv))
m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.9, is_unbalance=True, n_jobs=6, verbose=-1)
m.fit(Xt, yt, eval_set=[(Xv, yv)], eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
print(f"trained {m.best_iteration_} trees | {time.time()-t0:.0f}s", flush=True)

rows = []
for ds in ["tuar", "tuev", "pm"]:
    X, C, U, P = units(ds, "test"); s = m.predict_proba(X)[:, 1]; art, clean, path = sets(ds, C, U)
    np.savez_compressed(OUT / f"test_{ds}.npz", s=s.astype(np.float32), cov=C.astype(np.float16), union=U, patient=P)
    auc = lambda pos, neg: roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[s[pos], s[neg]]) if pos.any() and neg.any() else np.nan
    t80 = np.quantile(s[art], 0.2)
    r = {"set": "test" + ("" if ds in TRAIN else " (external)"), "dataset": ds, "score": "lgbm ANY", "n_art": int(art.sum()),
         "n_clean": int(clean.sum()), "n_path": int(path.sum()), "AUROC art vs clean": auc(art, clean),
         "AUROC art vs path": auc(art, path), "FPR clean @sens80": float((s[clean] >= t80).mean()),
         "FPR path @sens80": float((s[path] >= t80).mean()) if path.any() else np.nan}
    for c in FAM:
        pc = has(C, [c]) & art
        if pc.sum() >= 50: r[f"AUROC {c}"] = auc(pc, clean)
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT / "metrics.csv", index=False)
pd.set_option("display.width", 250); print(R.round(3).to_string(index=False)); print(f"done in {(time.time()-t0)/60:.1f} min")
