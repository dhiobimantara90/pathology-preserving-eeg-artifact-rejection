"""
16_joint_vs_energy.py -- Channel-level comparison of each joint deep learning detector (pathology-aware score,
w chosen on validation) with the energy 30-100 Hz baseline, per fold: Nadeau-Bengio corrected paired t-test over the
five folds (same function as script 12), Holm-adjusted over the five deep learning architectures per corpus and metric.
Replaces the earlier ad-hoc file of 25 Nov 2026.
IN  results/architectures_per_fold.csv
OUT results/joint_vs_energy_channel.csv
RUN python 16_joint_vs_energy.py
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

H = Path(__file__).resolve().parent
R = pd.read_csv(H / "results" / "architectures_per_fold.csv")
ARCHS = ["main", "cnn", "eegnet", "shallow", "conformer"]
JOINT = "tuar+tuev+pm_path-neg"


def nb_test(diff, k=5):
    n = len(diff); v = diff.var(ddof=1)
    if n < 2 or v == 0: return np.nan
    t = diff.mean() / np.sqrt((1 / n + 1 / (k - 1)) * v); return 2 * stats.t.sf(abs(t), n - 1)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
    return out


rows = []
for ds in ["tuar", "tuev", "pm"]:
    e = R[(R.arch == "energy") & (R.cfg == "hf") & (R.dataset == ds)].set_index("fold")
    for met in ["auc_art_clean", "auprc", "f1_v", "fpr_path80"]:
        for a in ARCHS:
            j = R[(R.arch == a) & (R.cfg == JOINT) & (R.dataset == ds) & (R.score == "pathology-aware")].set_index("fold")
            f = j.index.intersection(e.index)
            d = (j.loc[f, met] - e.loc[f, met]).dropna()
            if len(d) < 2: continue
            rows.append(dict(ds=ds, metric=met, arch=a, joint=j.loc[f, met].mean(), energy=e.loc[f, met].mean(),
                             diff=d.mean(), p=nb_test(d.values)))
T = pd.DataFrame(rows)
T["p_holm"] = np.nan
for (ds, met), g in T.groupby(["ds", "metric"]):
    ok = g.p.notna()
    T.loc[g.index[ok], "p_holm"] = holm(g.p[ok].values)
T.to_csv(H / "results" / "joint_vs_energy_channel.csv", index=False)
pd.set_option("display.width", 200)
print(T.round(4).to_string(index=False))
