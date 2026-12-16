"""
18_specificity.py -- Specificity on clean EEG at tau_0.8 (share of clean channel units kept, 1 - R_C), per architecture,
training configuration, fold, and test corpus (Supplementary Table S4).
Same units, sets, scores, and w selection as 12_summary_architectures.py: TUAR-only = plain score, joint = pathology-aware
score with w chosen on validation by J, LightGBM = its single score, energy baselines from the main joint runs.
The 80 % threshold is the 0.2 quantile of the scores of the artifact units of each test set, as in the main text.
Cross-check: R_P(tau_0.8) is recomputed and compared with results/architectures_per_fold.csv (must agree to 1e-9).
Output: results/specificity_per_fold.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
B = K.BIT; WS = [0, 0.25, 0.5, 1, 2]
ARCHS = ["cnn", "main", "eegnet", "shallow", "conformer", "lgbm"]
NAME = {"main": "CNN-transformer", "cnn": "CNN", "eegnet": "EEGNet", "shallow": "ShallowConvNet",
        "conformer": "EEG Conformer", "lgbm": "LightGBM"}
JOINT, TONLY = "tuar+tuev+pm_path-neg", "tuar_path-none"
FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]


def sets(ds, cov, U):                                     # copied from 12_summary_architectures.py
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), (U & (K.ANY_ART | K.ANY_PATH)) == 0, has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    if ds == "tuev": return (has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0), has(["BCKG"]) & ((U & (K.ANY_ART | K.ANY_PATH)) == 0),
                            has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0))
    return has(["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]), has(["BCKG"]) & ((U & K.ANY_ART) == 0), np.zeros(len(U), bool)


def auc(s, p, n): return roc_auc_score(np.r_[np.ones(p.sum()), np.zeros(n.sum())], np.r_[s[p], s[n]]) if p.sum() and n.sum() else np.nan
def score(P, w): return P[:, 5] * (1 - P[:, 6]) ** w
def rundir(arch, cfg, fold):
    if arch == "lgbm": return H / "runs_lgbm" / f"{cfg}_fold{fold}"
    return H / "runs" / f"{cfg}{'' if arch == 'main' else '_' + arch}_fold{fold}_run1"


def rates(s, art, clean, path):
    t = np.quantile(s[art], 0.2)
    return dict(spec_clean=float((s[clean] < t).mean()), fpr_path80=float((s[path] >= t).mean()) if path.any() else np.nan)


rows = []
for arch in ARCHS:
    for cfg in (JOINT, TONLY):
        train = cfg.split("_path")[0].split("+")
        for fold in range(1, 6):
            d = rundir(arch, cfg, fold)
            if not (d / "test_tuev.npz").exists(): continue
            if arch == "lgbm":
                for ds in ["tuar", "tuev", "pm"]:
                    z = np.load(d / f"test_{ds}.npz"); a, c, p = sets(ds, z["cov"].astype(np.float32), z["union"])
                    rows.append(dict(arch=arch, cfg=cfg, fold=fold, dataset=ds, score="plain", **rates(z["s"].astype(np.float64), a, c, p)))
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
            for ds in ["tuar", "tuev", "pm"]:
                z = np.load(d / f"test_{ds}.npz"); P = z["P"].astype(np.float32); a, c, p = sets(ds, z["cov"].astype(np.float32), z["union"])
                for tag, w in (("plain", 0), ("pathology-aware", w_sel)):
                    rows.append(dict(arch=arch, cfg=cfg, fold=fold, dataset=ds, score=tag, **rates(score(P, w), a, c, p)))
                if arch == "main" and cfg == JOINT:
                    for nm in ("hf", "maxabs"):
                        rows.append(dict(arch="energy", cfg=nm, fold=fold, dataset=ds, score=nm, **rates(z[nm].astype(np.float64), a, c, p)))
            print(f"{arch} {cfg} fold{fold}: w = {w_sel}", flush=True)

if rows:
    R = pd.DataFrame(rows); R.to_csv(H / "results" / "specificity_per_fold.csv", index=False)
    # cross-check against script 12
    O = pd.read_csv(H / "results" / "architectures_per_fold.csv")
    M = R.merge(O[["arch", "cfg", "fold", "dataset", "score", "fpr_path80"]], on=["arch", "cfg", "fold", "dataset", "score"], suffixes=("", "_18"))
    dev = (M.fpr_path80 - M.fpr_path80_18).abs().max()
    print(f"cross-check R_P: {len(M)} rows matched of {len(R)}, max |diff| = {dev:.2e}")
    assert len(M) == len(R) and (dev < 1e-9 or np.isnan(dev)), "mismatch with script 12"
else:
    print("runs/ not found: nothing computed (results/specificity_per_fold.csv holds the reported values)")
