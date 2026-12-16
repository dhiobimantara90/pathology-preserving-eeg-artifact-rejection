"""
06_pathology_aware_score.py -- pathology-aware artifact score s = p_ANY * (1 - p_PATH)^w from saved predictions
(no training). w in {0, 0.25, 0.5, 1, 2} is CHOSEN ON THE VALIDATION PREDICTIONS of each run (val_<ds>.npz) by a
criterion fixed before looking at test results:
    J(w) = 0.5 * mean_ds AUROC(artifact vs clean) + 0.5 * mean_{ds with pathology} AUROC(artifact vs pathology)
over the training datasets; then applied unchanged to the test sets. w = 0 is the plain artifact score.
Output: results/pathology_aware_score_per_run.csv (every run, w = 0 and chosen w) and
        results/pathology_aware_score_summary.csv/.txt (mean +/- SD over runs per configuration).
"""
import sys, glob, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; WS = [0, 0.25, 0.5, 1, 2]


def sets(ds, cov, U):
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), (U & (K.ANY_ART | K.ANY_PATH)) == 0, has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    if ds == "tuev": return (has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0), has(["BCKG"]) & ((U & (K.ANY_ART | K.ANY_PATH)) == 0),
                            has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0))
    return has(["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]), has(["BCKG"]) & ((U & K.ANY_ART) == 0), np.zeros(len(U), bool)


def auc(s, p, n): return roc_auc_score(np.r_[np.ones(p.sum()), np.zeros(n.sum())], np.r_[s[p], s[n]]) if p.sum() and n.sum() else np.nan


def load(f):
    z = np.load(f); P = z["P"].astype(np.float32); return P, z["cov"].astype(np.float32), z["union"], z


def score(P, w): return P[:, 5] * (1 - P[:, 6]) ** w


rows = []
for d in sorted(glob.glob(str(H / "runs" / "*_run[0-9]"))):
    d = Path(d); m = re.match(r"(.+)_fold(\d+)_run(\d+)$", d.name)
    if not m or not (d / "test_tuar.npz").exists(): continue
    cfg, fold, run = m.group(1), int(m.group(2)), int(m.group(3)); train = cfg.split("_path")[0].split("+")
    vals = {ds: load(d / f"val_{ds}.npz") for ds in train if (d / f"val_{ds}.npz").exists()}
    if not vals: continue
    J = {}
    for w in WS:
        a1 = [auc(score(P, w), *sets(ds, cov, U)[:2]) for ds, (P, cov, U, _) in vals.items()]
        a2 = [auc(score(P, w), sets(ds, cov, U)[0], sets(ds, cov, U)[2]) for ds, (P, cov, U, _) in vals.items()]
        a2 = [x for x in a2 if np.isfinite(x)]
        J[w] = 0.5 * np.nanmean(a1) + (0.5 * np.mean(a2) if a2 else 0.5 * np.nanmean(a1))
    w_sel = max(J, key=J.get)
    for ds in ["tuar", "tuev", "pm"]:
        P, cov, U, z = load(d / f"test_{ds}.npz"); art, clean, path = sets(ds, cov, U)
        for tag, w in (("plain", 0), ("pathology-aware", w_sel)):
            s = score(P, w); t = np.quantile(s[art], 0.2)
            rows.append(dict(cfg=cfg, fold=fold, run=run, dataset=ds, external=ds not in train, score=tag, w=w,
                             auc_art_clean=auc(s, art, clean), auc_art_path=auc(s, art, path),
                             fpr_clean80=float((s[clean] >= t).mean()), fpr_path80=float((s[path] >= t).mean()) if path.any() else np.nan))
        if run == 1 and ds in train or True:
            for name in ("hf", "maxabs"):
                s = z[name]; t = np.quantile(s[art], 0.2)
                rows.append(dict(cfg=cfg, fold=fold, run=run, dataset=ds, external=ds not in train, score=f"energy {name}", w=np.nan,
                                 auc_art_clean=auc(s, art, clean), auc_art_path=auc(s, art, path),
                                 fpr_clean80=float((s[clean] >= t).mean()), fpr_path80=float((s[path] >= t).mean()) if path.any() else np.nan))
    print(f"{d.name}: w chosen on validation = {w_sel}  (J: {', '.join(f'{k}:{v:.4f}' for k, v in J.items())})", flush=True)

R = pd.DataFrame(rows); R.to_csv(H / "results" / "pathology_aware_score_per_run.csv", index=False)
M = ["auc_art_clean", "auc_art_path", "fpr_clean80", "fpr_path80", "w"]
G = R[R.fold == 1].groupby(["dataset", "cfg", "score"])            # run-to-run summary: fold 1 only (3 runs)
S = G[M].mean().round(3).astype(str) + " ± " + G[M].std().round(3).astype(str)
S["runs"] = G.size(); S = S.reset_index()
S.to_csv(H / "results" / "pathology_aware_score_summary.csv", index=False)
pd.set_option("display.width", 250); txt = S.to_string(index=False)
(H / "results" / "pathology_aware_score_summary.txt").write_text(txt, encoding="utf-8"); print(txt)
