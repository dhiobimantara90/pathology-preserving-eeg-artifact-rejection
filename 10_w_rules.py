"""
10_w_rules.py -- SENSITIVITY ANALYSIS (defined after seeing the CV test results; not the primary analysis).
Alternative rules for the weight w of s = p_ANY * (1 - p_PATH)^w in the main model (tuar+tuev+pm, path-neg):
  tuevval : w maximising J on the TUEV validation predictions only (J = 0.5 AUROC art-clean + 0.5 AUROC art-path)
  fix025 / fix05 / fix1 : one fixed w for all folds
Writes results/cv_w_<rule>.csv (format of cv_per_fold.csv) and runs 09_patient_level_tests.py on each.
"""
import sys, subprocess
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
B = K.BIT; MAIN = "tuar+tuev+pm_path-neg"; WS = [0, 0.25, 0.5, 1, 2]
def auc(s, p, n): return roc_auc_score(np.r_[np.ones(p.sum()), np.zeros(n.sum())], np.r_[s[p], s[n]])
rules = {"fix025": {}, "fix05": {}, "fix1": {}, "tuevval": {}}
for f in range(1, 6):
    z = np.load(H / "runs" / f"{MAIN}_fold{f}_run1" / "val_tuev.npz"); P = z["P"].astype(np.float32)
    cov = z["cov"].astype(np.float32); U = z["union"]; has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    art = has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0); clean = has(["BCKG"]) & ((U & (K.ANY_ART | K.ANY_PATH)) == 0)
    path = has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0)
    J = {w: 0.5 * auc(P[:, 5] * (1 - P[:, 6]) ** w, art, clean) + 0.5 * auc(P[:, 5] * (1 - P[:, 6]) ** w, art, path) for w in WS}
    rules["tuevval"][f] = max(J, key=J.get); rules["fix025"][f] = 0.25; rules["fix05"][f] = 0.5; rules["fix1"][f] = 1.0
    print(f"fold {f}: TUEV-val J " + ", ".join(f"{k}:{v:.4f}" for k, v in J.items()), flush=True)
for r, wf in rules.items():
    rows = [dict(cfg=MAIN, fold=f, dataset=ds, score="pathology-aware", w=w) for f, w in wf.items() for ds in ["tuar", "tuev", "pm"]]
    out = H / "results" / f"cv_w_{r}.csv"; pd.DataFrame(rows).to_csv(out, index=False); print(r, wf, flush=True)
    subprocess.run([sys.executable, str(H / "09_patient_level_tests.py"), str(out), f"_{r}"], check=True, stdout=subprocess.DEVNULL)
    print((H / "results" / f"patient_level_tests_{r}.txt").read_text(encoding="utf-8"), flush=True)
