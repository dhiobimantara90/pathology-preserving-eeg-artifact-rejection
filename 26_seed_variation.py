"""
26_seed_variation.py -- variation between training runs for the reference CNN.
Runs 1-3 (seed 42 + 1000*run) of the joint CNN (tuar+tuev+pm_path-neg_cnn) and the TUAR-only CNN (tuar_path-none_cnn),
folds 1-5. Scoring as in the paper: joint = pathology-aware score with w chosen on validation data by the criterion of
script 06 (asserted equal to the paper for run 1), TUAR-only = plain score (w = 0, as in scripts 14 and 15);
tau_0.8 = 0.2 quantile of the artifact-unit scores of each test set.
Per run and fold: TUEV R_P, TUEV event complete / any-channel rejection, TUAR AUROC artifact-clean, PhysioMotion AUROC.
Summary: SD between runs within a fold, SD between folds within a run; event-level difference joint - TUAR-only per run
(patient bootstrap as in script 14) and with training variation included (each bootstrap replicate draws one run per
fold and model at random, together with the shared patient draw).
OUT results/seed_variation_per_run.csv, results/seed_variation.csv, results/seed_variation.txt
RUN python 26_seed_variation.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
src = (H / "22_partial_label_ablation.py").read_text(encoding="utf-8")
exec(src[: src.index("rows, per = [], {}")])                           # 25 header + sets3, auc, score, choose_w (unchanged)
CFG = {"joint": "tuar+tuev+pm_path-neg_cnn", "TUAR-only": "tuar_path-none_cnn"}
RUNS = [1, 2, 3]

rows, per = [], {}
for fold in range(1, 6):
    rec, b = unit_index("tuev", fold)
    for tag, cfg in CFG.items():
        for run in RUNS:
            d = H / "runs" / f"{cfg}_fold{fold}_run{run}"
            if not (d / "test_tuev.npz").exists(): print("missing", d.name); continue
            w = choose_w(d) if tag == "joint" else 0.0
            if tag == "joint" and run == 1:
                wp = W.query("arch == 'cnn' and cfg == @JOINT and fold == @fold and score == 'pathology-aware'").w
                assert abs(float(wp.iloc[0]) - w) < 1e-9, (fold, w, wp)
            r = dict(model=tag, fold=fold, run=run, w=w)
            for ds in ["tuar", "tuev", "pm"]:
                z = np.load(d / f"test_{ds}.npz"); P = z["P"].astype(np.float32)
                art, clean, path = sets3(ds, z["cov"].astype(np.float32), z["union"]); s = score(P, w); t = np.quantile(s[art], 0.2)
                r[f"{ds}_auc_art_clean"] = auc(s, art, clean)
                if ds == "tuev":
                    r["tuev_R_P"] = float((s[path] >= t).mean()); assert len(s) == len(rec)
                    df = pd.DataFrame(dict(rec=rec[path], t=b[path], rej=(s >= t)[path], pat=z["patient"][path]))
                    g = df.groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"), touched=("rej", "any"))
                    r["ev_complete"] = g.lost.mean(); r["ev_any"] = g.touched.mean()
                    for m in ("lost", "touched"): per[(tag, run, m, fold)] = (g.pat.values, g[m].values.astype(float))
            rows.append(r); print(fold, tag, run, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
F = pd.DataFrame(rows); F.to_csv(H / "results" / "seed_variation_per_run.csv", index=False)

# ---- spread: between runs within a fold, between folds within a run
MET = ["tuev_R_P", "ev_complete", "ev_any", "tuar_auc_art_clean", "pm_auc_art_clean"]
sp = []
for tag in CFG:
    G = F[F.model == tag]
    for m in MET:
        sp.append(dict(model=tag, metric=m, mean=G[m].mean(), sd_runs_within_fold=G.groupby("fold")[m].std().mean(),
                       sd_folds_within_run=G.groupby("run")[m].std().mean(),
                       run_means=" / ".join(f"{v:.4f}" for v in G.groupby("run")[m].mean())))
SP = pd.DataFrame(sp)

# ---- event level: patient bootstrap per run, and with a random run per fold and model
rng = np.random.default_rng(42)
allp = np.array(sorted(set().union(*[set(p.tolist()) for p, _ in per.values()])))
C = np.stack([np.bincount(rng.integers(0, len(allp), len(allp)), minlength=len(allp)) for _ in range(NBOOT)])
rr = np.random.default_rng(43)


def rates(key):                                                         # bootstrap rates of one run, fold
    p, v = per[key]; idx = np.searchsorted(allp, p)
    sm = np.bincount(idx, weights=v, minlength=len(allp)); n = np.bincount(idx, minlength=len(allp)).astype(float)
    return v.mean(), np.where(C @ n > 0, (C @ sm) / np.maximum(C @ n, 1), np.nan)


ev = []
for m, lab in (("lost", "complete"), ("touched", "any-channel")):
    R = {(tag, run, f): rates((tag, run, m, f)) for tag in CFG for run in RUNS for f in range(1, 6) if (tag, run, m, f) in per}
    for run in RUNS + ["random run per fold"]:
        pt, bs = {}, {}
        for tag in CFG:
            if run == "random run per fold":
                if not all((tag, r_, f) in R for r_ in RUNS for f in range(1, 6)): break
                pick = rr.integers(0, len(RUNS), (NBOOT, 5))
                st = np.stack([np.stack([R[(tag, r_, f)][1] for r_ in RUNS]) for f in range(1, 6)])      # fold, run, B
                bs[tag] = np.nanmean(st[np.arange(5)[None, :], pick, np.arange(NBOOT)[:, None]], 1)
                pt[tag] = np.mean([R[(tag, r_, f)][0] for r_ in RUNS for f in range(1, 6)])
            else:
                if not all((tag, run, f) in R for f in range(1, 6)): break
                pt[tag] = np.mean([R[(tag, run, f)][0] for f in range(1, 6)])
                bs[tag] = np.nanmean(np.stack([R[(tag, run, f)][1] for f in range(1, 6)]), 0)
        if len(bs) < 2: continue
        d = bs["joint"] - bs["TUAR-only"]; d = d[np.isfinite(d)]
        ev.append(dict(metric=lab, run=run, joint=100 * pt["joint"], tuar_only=100 * pt["TUAR-only"],
                       diff=100 * (pt["joint"] - pt["TUAR-only"]), ci_lo=100 * np.quantile(d, 0.025), ci_hi=100 * np.quantile(d, 0.975),
                       p_boot=min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
EV = pd.DataFrame(ev); EV.to_csv(H / "results" / "seed_variation.csv", index=False)
pd.set_option("display.width", 250)
txt = ("Spread of the reference CNN over training runs 1-3 and folds 1-5\n" + SP.round(4).to_string(index=False)
       + "\n\nTUEV events (%), joint - TUAR-only, patient bootstrap (B = 10000)\n" + EV.round(4).to_string(index=False) + "\n")
(H / "results" / "seed_variation.txt").write_text(txt, encoding="utf-8"); print(txt)
