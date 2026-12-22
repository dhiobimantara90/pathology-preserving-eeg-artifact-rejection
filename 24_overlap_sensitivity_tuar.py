"""
24_overlap_sensitivity_tuar.py -- sensitivity of the TUAR channel-level results to the overlap rule.
  Main rule (sets() in 04_train_detector.py): a TUAR unit with an artifact counts as an artifact unit, also during a seizure.
  Alternative rule: artifact units that fall in a seizure (SEIZ coverage >= 0.5) are excluded from the artifact set;
  clean and pathological sets unchanged. tau_0.8 is recomputed on the reduced artifact set.
  Both scores (plain, pathology-aware with the w of results/architectures_per_fold.csv), five deep learning architectures,
  TUAR-only and joint, five folds, run 1. The main rule must reproduce architectures_per_fold.csv (asserted).
Output: results/overlap_sensitivity_tuar.csv (per fold), results/overlap_sensitivity_tuar.txt (means).
Run: python 24_overlap_sensitivity_tuar.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K

B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; ART_MASK = K.ANY_ART; PATH_MASK = K.ANY_PATH
ARCHS = ["cnn", "main", "eegnet", "shallow", "conformer"]
NAME = {"main": "CNN-transformer", "cnn": "CNN", "eegnet": "EEGNet", "shallow": "ShallowConvNet", "conformer": "EEG Conformer"}
CFGS = {"tuar_path-none": "TUAR-only", "tuar+tuev+pm_path-neg": "joint"}
PF = pd.read_csv(H / "results" / "architectures_per_fold.csv")


def has(cov, names):
    return np.any(np.stack([cov[:, B[c]] >= 0.5 for c in names], 1), 1)


def auc(s, pos, neg):
    return roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[s[pos], s[neg]])


def metr(s, art, clean, path):
    t80 = np.quantile(s[art], 0.2)
    return dict(auc_art_clean=auc(s, art, clean), auc_art_path=auc(s, art, path), R_P=float((s[path] >= t80).mean()))


rows = []
for a in ARCHS:
    sfx = "" if a == "main" else "_" + a
    for cfg, lab in CFGS.items():
        for f in range(1, 6):
            z = np.load(H / "runs" / f"{cfg}{sfx}_fold{f}_run1" / "test_tuar.npz")
            cov = z["cov"].astype(np.float32); un = z["union"]; P = z["P"].astype(np.float32)
            art = has(cov, FAM); clean = (un & (ART_MASK | PATH_MASK)) == 0
            seiz = has(cov, ["SEIZ"]); path = seiz & ((un & ART_MASK) == 0); art_alt = art & ~seiz
            for sc in ["plain", "pathology-aware"]:
                ref = PF[(PF.arch == a) & (PF.cfg == cfg) & (PF.fold == f) & (PF.dataset == "tuar") & (PF.score == sc)].iloc[0]
                w = 0.0 if sc == "plain" else float(ref.w)
                s = P[:, 5] * (1 - P[:, 6]) ** w
                m0 = metr(s, art, clean, path); m1 = metr(s, art_alt, clean, path)
                assert abs(m0["auc_art_clean"] - ref.auc_art_clean) < 1e-6 and abs(m0["R_P"] - ref.fpr_path80) < 1e-6, (a, cfg, f, sc)
                rows.append(dict(arch=NAME[a], training=lab, fold=f, score=sc, w=w, n_art=int(art.sum()), n_art_alt=int(art_alt.sum()),
                                 **{k + "_main": v for k, v in m0.items()}, **{k + "_alt": v for k, v in m1.items()}))
R = pd.DataFrame(rows); R.to_csv(H / "results" / "overlap_sensitivity_tuar.csv", index=False)
M = R.groupby(["score", "arch", "training"], sort=False)[[c for c in R.columns if c.endswith(("_main", "_alt"))]].mean()
D = (R[R.training == "joint"].set_index(["score", "arch", "fold"])[["R_P_main", "R_P_alt"]]
     - R[R.training == "TUAR-only"].set_index(["score", "arch", "fold"])[["R_P_main", "R_P_alt"]]).groupby(["score", "arch"], sort=False).mean()
frac = 1 - R.n_art_alt.sum() / R.n_art.sum()
txt = (f"Artifact units removed by the alternative rule: {100 * frac:.1f}% (all architectures and folds)\n\n"
       f"Means over five folds\n{M.round(3).to_string()}\n\nJoint minus TUAR-only, R_P on TUAR seizure units\n{D.round(3).to_string()}\n"
       f"\nmax |alt - main|: AUROC art-clean {np.abs(R.auc_art_clean_alt - R.auc_art_clean_main).max():.3f}, "
       f"AUROC art-path {np.abs(R.auc_art_path_alt - R.auc_art_path_main).max():.3f}, R_P {np.abs(R.R_P_alt - R.R_P_main).max():.3f}\n")
(H / "results" / "overlap_sensitivity_tuar.txt").write_text(txt, encoding="utf-8"); print(txt)
