"""
23_overlap_counts.py -- counts of test units affected by the overlap and coverage rules.
  TUEV (test set identical in every fold, read from fold 1):
    units with a discharge and an artifact (excluded as ambiguous), and units outside all three evaluation sets.
  TUAR (five folds, every patient tested once):
    seizure units with an artifact annotation (counted as artifact units), seizure units without artifact (pathological set).
Rules copied from sets() in 04_train_detector.py. No model output is used.
Output: results/overlap_rules.csv and stdout.
Run: python 23_overlap_counts.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K

B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; ART_MASK = K.ANY_ART; PATH_MASK = K.ANY_PATH
CFG = "tuar+tuev+pm_path-neg_cnn"


def has(cov, names):
    return np.any(np.stack([cov[:, B[c]] >= 0.5 for c in names], 1), 1)


rows = []
z = np.load(H / "runs" / f"{CFG}_fold1_run1" / "test_tuev.npz"); cov = z["cov"].astype(np.float32); un = z["union"]
dis = has(cov, ["SPSW", "GPED", "PLED"]); art = has(cov, ["EYEM", "ARTF"])
a_un = (un & ART_MASK) != 0; p_un = (un & PATH_MASK) != 0
art_set = art & ~p_un; path_set = dis & ~a_un; clean_set = has(cov, ["BCKG"]) & ((un & (ART_MASK | PATH_MASK)) == 0)
rows += [dict(dataset="tuev", quantity="units in test file", n=len(un)),
         dict(dataset="tuev", quantity="discharge units (cov>=0.5)", n=int(dis.sum())),
         dict(dataset="tuev", quantity="discharge units with an artifact annotation (excluded)", n=int((dis & a_un).sum())),
         dict(dataset="tuev", quantity="artifact units with a discharge annotation (excluded)", n=int((art & p_un).sum())),
         dict(dataset="tuev", quantity="pathological set", n=int(path_set.sum())),
         dict(dataset="tuev", quantity="artifact set", n=int(art_set.sum())),
         dict(dataset="tuev", quantity="clean set", n=int(clean_set.sum())),
         dict(dataset="tuev", quantity="units in no set", n=int((~(art_set | path_set | clean_set)).sum()))]
tot = dict(seiz=0, seiz_art=0, path=0, art=0)
for f in range(1, 6):
    z = np.load(H / "runs" / f"{CFG}_fold{f}_run1" / "test_tuar.npz"); cov = z["cov"].astype(np.float32); un = z["union"]
    seiz = has(cov, ["SEIZ"]); a_un = (un & ART_MASK) != 0
    tot["seiz"] += int(seiz.sum()); tot["seiz_art"] += int((seiz & a_un).sum()); tot["path"] += int((seiz & ~a_un).sum())
    tot["art"] += int(has(cov, FAM).sum())
rows += [dict(dataset="tuar (5 folds)", quantity="seizure units (cov>=0.5)", n=tot["seiz"]),
         dict(dataset="tuar (5 folds)", quantity="seizure units with an artifact annotation (counted as artifact)", n=tot["seiz_art"]),
         dict(dataset="tuar (5 folds)", quantity="pathological set", n=tot["path"]),
         dict(dataset="tuar (5 folds)", quantity="artifact set", n=tot["art"])]
R = pd.DataFrame(rows); R.to_csv(H / "results" / "overlap_rules.csv", index=False)
print(R.to_string(index=False))
