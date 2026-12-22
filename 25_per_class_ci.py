"""
25_per_class_ci.py -- TUEV event rejection per discharge class with patient counts and patient-bootstrap 95% CIs
Test threshold tau_0.8 (main analysis), five deep learning architectures, TUAR-only and joint,
five folds, run 1. Event and class definitions, scores and w are those of 15_validation_threshold.py (executed up to its main
loop, unchanged). Bootstrap as in scripts 14 and 22: B = 10000, seed 42, one shared draw over the TUEV test patients
for all folds, classes and models; difference joint - TUAR-only with two-sided p (descriptive, no Holm adjustment).
The point values must equal results/event_per_class.csv (asserted).
OUT results/event_per_class_ci.csv, results/event_per_class_ci.txt
RUN python 25_per_class_ci.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
src = (H / "15_validation_threshold.py").read_text(encoding="utf-8")
exec(src[: src.index("IDX = {}")])                                     # imports, constants, unit_index, sets, score, models
REF = pd.read_csv(H / "results" / "event_per_class.csv").query("threshold == 'test'")

per, npat, nev = {}, {}, {}
for fold in range(1, 6):
    rec, b = unit_index("tuev", fold)
    for key, (run, w) in models(fold).items():
        if key[0] == "energy": continue
        z = np.load(H / "runs" / f"{run}_fold{fold}_run1" / "test_tuev.npz"); s = score(z, w)
        art, clean, path = sets("tuev", z["cov"].astype(np.float32), z["union"]); assert len(rec) == len(s)
        rej = s >= float(np.quantile(s[art], 0.2))
        cv = z["cov"].astype(np.float32)[path]
        df = pd.DataFrame(dict(rec=rec[path], t=b[path], rej=rej[path], pat=z["patient"][path],
                               cls=np.array(CLS)[np.argmax(np.stack([cv[:, B[c]] for c in CLS], 1), 1)]))
        g = df.groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"), touched=("rej", "any"),
                                         cls=("cls", lambda x: x.value_counts().index[0]))
        for c in CLS:
            gc = g[g.cls == c]; npat[c] = gc.pat.nunique(); nev[c] = len(gc)
            ref = REF[(REF.arch == key[0]) & (REF.model == key[1]) & (REF.fold == fold) & (REF.cls == c)].iloc[0]
            assert abs(gc.lost.mean() - ref.complete) < 1e-12 and abs(gc.touched.mean() - ref.any_channel) < 1e-12, (key, fold, c)
            for m in ("lost", "touched"):
                per.setdefault((c, key, m), {})[fold] = (gc.pat.values, gc[m].values.astype(float))
    print(f"fold {fold} done", flush=True)

rng = np.random.default_rng(42)
allp = np.array(sorted(set().union(*[set(p.tolist()) for d in per.values() for p, _ in d.values()])))
C = np.stack([np.bincount(rng.integers(0, len(allp), len(allp)), minlength=len(allp)) for _ in range(NBOOT)])


def boot(k):
    pt, bs = [], []
    for f, (p, v) in per[k].items():
        idx = np.searchsorted(allp, p); sm = np.bincount(idx, weights=v, minlength=len(allp))
        n = np.bincount(idx, minlength=len(allp)).astype(float); pt.append(v.mean())
        bs.append(np.where(C @ n > 0, (C @ sm) / np.maximum(C @ n, 1), np.nan))
    return float(np.mean(pt)), np.nanmean(np.stack(bs), 0)


NAME = {"main": "CNN-transformer", "cnn": "CNN", "eegnet": "EEGNet", "shallow": "ShallowConvNet", "conformer": "EEG Conformer"}
out = []
for c in CLS:
    for a in ["cnn", "main", "eegnet", "shallow", "conformer"]:
        for m, lab in (("lost", "complete"), ("touched", "any-channel")):
            r = dict(cls=c, n_events=nev[c], n_patients=npat[c], arch=NAME[a], metric=lab)
            bs = {}
            for mod in ("TUAR-only", "joint"):
                v, bs[mod] = boot((c, (a, mod), m))
                r[f"{mod}"] = 100 * v
                r[f"{mod}_lo"] = 100 * np.nanquantile(bs[mod], 0.025); r[f"{mod}_hi"] = 100 * np.nanquantile(bs[mod], 0.975)
            d = bs["joint"] - bs["TUAR-only"]; d = d[np.isfinite(d)]
            r["diff"] = r["joint"] - r["TUAR-only"]; r["diff_lo"] = 100 * np.quantile(d, 0.025); r["diff_hi"] = 100 * np.quantile(d, 0.975)
            r["p_boot"] = min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))
            out.append(r)
O = pd.DataFrame(out); O.to_csv(H / "results" / "event_per_class_ci.csv", index=False)
pd.set_option("display.width", 250)
txt = ("TUEV events per discharge class at tau_0.8 (test threshold), % with 95% patient-bootstrap CI, means over 5 folds\n"
       + "patients per class: " + ", ".join(f"{c} {npat[c]} ({nev[c]} events)" for c in CLS) + "\n\n" + O.round(3).to_string(index=False))
(H / "results" / "event_per_class_ci.txt").write_text(txt, encoding="utf-8"); print(txt)
