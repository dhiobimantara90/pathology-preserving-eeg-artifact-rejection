"""Artifact recall at the F1-optimal threshold on the TUAR validation set (Supplementary Section S2, basis of alpha = 0.8).

For the detectors trained on TUAR only (plain any-artifact score), the threshold that maximizes F1 between artifact
units and all other units (clean + pathological) is found on val_tuar.npz, and the artifact recall at that threshold
is reported per architecture and fold. No test data are used.

Output: results/validation_recall_f1.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
src = (H / "12_summary_architectures.py").read_text(encoding="utf-8").split("UIDX = {}")[0]
R = {"__file__": str(H / "12_summary_architectures.py")}
exec(compile(src, "12_summary_architectures.py", "exec"), R)   # helper functions only (sets, f1_thr, rundir)

rows = []
for arch in ["main", "cnn", "eegnet", "shallow", "conformer"]:
    for fold in range(1, 6):
        z = np.load(R["rundir"](arch, "tuar_path-none", fold) / "val_tuar.npz")
        P = z["P"].astype(np.float32)
        a, c, p = R["sets"]("tuar", z["cov"].astype(np.float32), z["union"])
        s = P[:, 5]
        t = R["f1_thr"](s, a, c | p)
        rows.append(dict(arch=arch, fold=fold, thr_f1=t, recall=float((s[a] >= t).mean())))
df = pd.DataFrame(rows)
df.to_csv(H / "results" / "validation_recall_f1.csv", index=False)
print(df.groupby("arch").recall.agg(["mean", "min", "max"]).round(3).to_string())
print(f"all: {df.recall.min():.3f} to {df.recall.max():.3f}")
