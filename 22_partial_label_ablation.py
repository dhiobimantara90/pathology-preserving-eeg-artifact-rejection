"""
22_partial_label_ablation.py -- Ablation of the partial-label term.
Compares the joint CNN of the paper (tuar+tuev+pm, path-neg; TUEV ARTF -> set-valued label "one of CHEW/MUSC/ELEC/SHIV",
partial-label loss) with the same CNN trained with the families of ARTF seconds masked and NO partial-label term
(04_train_detector.py --partial mask; run dirs tuar+tuev+pm_path-neg_plmask_cnn_fold{f}_run1). Everything else equal
(corpora, splits, seed, sampler, epochs, early stopping).
Scoring as in the paper: s = p_ANY * (1 - p_PATH)^w, w in {0, .25, .5, 1, 2} chosen on validation by the criterion of
script 06; threshold tau_0.8 = 0.2 quantile of the artifact-unit scores of each test set.
Metrics per fold (mean +- SD over 5 folds): TUEV R_P(tau_0.8), TUEV AUROC artifact-pathology, TUAR AUROC artifact-clean,
PhysioMotion AUROC artifact-clean, TUAR family AUROC (mean over the five families; family vs all other labeled units).
Event level (primary comparison, fixed before the runs finished): TUEV complete and any-channel rejection, patient-
cluster bootstrap (B = 10000, seed 42, one shared draw for the five folds), difference ablation - proposed, two-sided p.
OUT results/partial_label_ablation.csv, results/partial_label_ablation_per_fold.csv, results/partial_label_ablation.txt
RUN python 22_partial_label_ablation.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
src = (H / "14_event_bootstrap.py").read_text(encoding="utf-8")
exec(src[: src.index("def sets(")])                                     # imports, constants, unit_index (unchanged)
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; WS = [0, 0.25, 0.5, 1, 2]
CFG = {"proposed": "tuar+tuev+pm_path-neg_cnn", "no partial-label term": "tuar+tuev+pm_path-neg_plmask_cnn"}


def sets3(ds, cov, U):                                                   # artifact, clean, pathology (as script 06)
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), (U & (K.ANY_ART | K.ANY_PATH)) == 0, has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    if ds == "tuev": return (has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0), has(["BCKG"]) & ((U & (K.ANY_ART | K.ANY_PATH)) == 0),
                            has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0))
    return has(["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]), has(["BCKG"]) & ((U & K.ANY_ART) == 0), np.zeros(len(U), bool)


def auc(s, p, n): return roc_auc_score(np.r_[np.ones(p.sum()), np.zeros(n.sum())], np.r_[s[p], s[n]]) if p.sum() and n.sum() else np.nan
def score(P, w): return P[:, 5] * (1 - P[:, 6]) ** w


def choose_w(d):
    J = {}
    vals = {ds: np.load(d / f"val_{ds}.npz") for ds in ["tuar", "tuev", "pm"]}
    for w in WS:
        a1, a2 = [], []
        for ds, z in vals.items():
            P = z["P"].astype(np.float32); art, clean, path = sets3(ds, z["cov"].astype(np.float32), z["union"])
            a1.append(auc(score(P, w), art, clean)); x = auc(score(P, w), art, path)
            if np.isfinite(x): a2.append(x)
        J[w] = 0.5 * np.nanmean(a1) + 0.5 * np.mean(a2)
    return max(J, key=J.get)


rows, per = [], {}
for fold in range(1, 6):
    rec, b = unit_index("tuev", fold)
    for tag, cfg in CFG.items():
        d = H / "runs" / f"{cfg}_fold{fold}_run1"; w = choose_w(d); r = dict(model=tag, fold=fold, w=w)
        if tag == "proposed":
            wp = W.query("arch == 'cnn' and cfg == @JOINT and fold == @fold and score == 'pathology-aware'").w
            assert abs(float(wp.iloc[0]) - w) < 1e-9, (fold, w, wp)       # same w as in the paper
        for ds in ["tuar", "tuev", "pm"]:
            z = np.load(d / f"test_{ds}.npz"); P = z["P"].astype(np.float32); cov = z["cov"].astype(np.float32)
            art, clean, path = sets3(ds, cov, z["union"]); s = score(P, w); t = np.quantile(s[art], 0.2)
            r[f"{ds}_auc_art_clean"] = auc(s, art, clean)
            if ds == "tuev":
                r["tuev_R_P"] = float((s[path] >= t).mean()); r["tuev_auc_art_path"] = auc(s, art, path)
                assert len(s) == len(rec)
                df = pd.DataFrame(dict(rec=rec[path], t=b[path], rej=(s >= t)[path], pat=z["patient"][path]))
                g = df.groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"), touched=("rej", "any"))
                for m in ("lost", "touched"): per.setdefault((tag, m), {})[fold] = (g.pat.values, g[m].values.astype(float))
            if ds == "tuar":
                lab = art | clean; fa = []
                for j, c in enumerate(FAM):
                    pos = cov[:, B[c]] >= 0.5
                    fa.append(auc(P[:, j], pos & lab, lab & ~pos))
                r["tuar_family_auc"] = float(np.nanmean(fa))
        rows.append(r); print(fold, tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

F = pd.DataFrame(rows); F.to_csv(H / "results" / "partial_label_ablation_per_fold.csv", index=False)

# patient-cluster bootstrap, one shared draw over the TUEV test patients (as script 14)
rng = np.random.default_rng(42)
allp = np.array(sorted(set().union(*[set(p.tolist()) for d in per.values() for p, _ in d.values()])))
C = np.stack([np.bincount(rng.integers(0, len(allp), len(allp)), minlength=len(allp)) for _ in range(NBOOT)])


def boot(key):
    pt, bs = [], []
    for f, (p, v) in per[key].items():
        idx = np.searchsorted(allp, p); sm = np.bincount(idx, weights=v, minlength=len(allp))
        n = np.bincount(idx, minlength=len(allp)).astype(float); pt.append(v.mean())
        bs.append(np.where(C @ n > 0, (C @ sm) / np.maximum(C @ n, 1), np.nan))
    return float(np.mean(pt)), np.nanmean(np.stack(bs), 0)


out = []
for m, lab in (("lost", "TUEV events, complete rejection"), ("touched", "TUEV events, any-channel rejection")):
    D = {}
    for tag in CFG:
        v, bs = boot((tag, m)); D[tag] = bs
        out.append(dict(metric=lab, model=tag, value=100 * v, ci_lo=100 * np.nanquantile(bs, 0.025), ci_hi=100 * np.nanquantile(bs, 0.975)))
    d = D["no partial-label term"] - D["proposed"]; d = d[np.isfinite(d)]
    out.append(dict(metric=lab, model="DIFF ablation - proposed", value=np.nan, ci_lo=100 * np.quantile(d, 0.025),
                    ci_hi=100 * np.quantile(d, 0.975), p_boot=min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
O = pd.DataFrame(out); O.to_csv(H / "results" / "partial_label_ablation.csv", index=False)
M = ["w", "tuev_R_P", "tuev_auc_art_path", "tuar_auc_art_clean", "tuev_auc_art_clean", "pm_auc_art_clean", "tuar_family_auc"]
S = F.groupby("model")[M].agg(["mean", "std"]).round(4)
pd.set_option("display.width", 250)
txt = "Per-fold means +- SD (5 folds)\n" + S.to_string() + "\n\nEvent level (%), patient bootstrap\n" + O.round(4).to_string(index=False)
(H / "results" / "partial_label_ablation.txt").write_text(txt, encoding="utf-8"); print(txt)
