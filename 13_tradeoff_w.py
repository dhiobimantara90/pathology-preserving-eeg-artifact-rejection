"""
13_tradeoff_w.py -- Trade-off between artifact detection and pathology preservation as a function of the exponent w of
the pathology-aware score s = p_ANY * (1 - p_PATH)^w (Section 3.4 and Fig. 5 of the manuscript).
For each joint model (tuar+tuev+pm, path-neg, run 1, five folds) and each w of a grid:
  tuev_fpr = share of TUEV epileptiform units rejected at 80 % artifact sensitivity (test),
  tuar_auc = TUAR AUROC between artifact and clean units (test).
Architectures whose five folds are not all present are skipped; values already in the output file are kept.
OUT results/tradeoff_w.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; WG = [0, 0.125, 0.25, 0.5, 1, 2, 4]
ARCH = ["main", "cnn", "eegnet", "shallow", "conformer"]          # main = CNN-transformer network

def sets(ds, cov, U):
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), (U & (K.ANY_ART | K.ANY_PATH)) == 0, has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    return (has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0), has(["BCKG"]) & ((U & (K.ANY_ART | K.ANY_PATH)) == 0),
            has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0))


def curve(arch):
    rows = []
    for fold in range(1, 6):
        d = H / "runs" / f"tuar+tuev+pm_path-neg{'' if arch == 'main' else '_' + arch}_fold{fold}_run1"
        if not (d / "test_tuev.npz").exists(): return None
        z = {ds: np.load(d / f"test_{ds}.npz") for ds in ("tuar", "tuev")}
        S = {ds: (z[ds]["P"].astype(np.float32), *sets(ds, z[ds]["cov"].astype(np.float32), z[ds]["union"])) for ds in z}
        for w in WG:
            P, a, c, _ = S["tuar"]; s = P[:, 5] * (1 - P[:, 6]) ** w
            auc = roc_auc_score(np.r_[np.ones(a.sum()), np.zeros(c.sum())], np.r_[s[a], s[c]])
            P, a, _, p = S["tuev"]; s = P[:, 5] * (1 - P[:, 6]) ** w
            rows.append(dict(arch=arch, fold=fold, w=w, tuar_auc=auc, tuev_fpr=float((s[p] >= np.quantile(s[a], 0.2)).mean())))
    return pd.DataFrame(rows)


cache = H / "results" / "tradeoff_w.csv"
old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["arch"])
parts = []
for arch in ARCH:
    if arch in set(old.arch): parts.append(old[old.arch == arch]); continue
    c = curve(arch)
    if c is not None: parts.append(c); print("computed", arch, flush=True)
C = pd.concat(parts, ignore_index=True); C.to_csv(cache, index=False)
print(C.groupby(["arch", "w"])[["tuev_fpr", "tuar_auc"]].mean().round(3).to_string())
