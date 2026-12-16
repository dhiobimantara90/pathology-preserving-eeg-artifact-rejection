"""
09_patient_level_tests.py -- patient-level (cluster) paired bootstrap on the 5-fold CV predictions, with a small set of
PRIMARY comparisons declared in advance; everything else in cv_summary.txt is descriptive.

Main model M = tuar+tuev+pm, path-neg, pathology-aware score (w chosen on each fold's validation set, cv_per_fold.csv).
Family P (pathology preservation; metric = FPR of pathology at 80 % artifact sensitivity, lower is better):
  P1 TUEV epileptiform:  M vs energy hf              P2 TUEV epileptiform:  M vs TUAR-only detector (tuar, path-none)
  P3 TUAR seizure:       M vs energy hf
Family D (artifact detection; AUROC artifact vs clean, higher is better):
  D1 TUAR  M vs energy maxabs     D2 TUEV  M vs energy hf     D3 PhysioMotion  M vs energy maxabs
Holm within each family.
Statistic: difference of the metric averaged over the 5 folds. Bootstrap: B = 2000 resamples of test PATIENTS (seed 42);
TUEV/PhysioMotion use one patient draw shared by all folds (identical test set), TUAR draws within each fold's test
patients. Metrics are computed from per-patient score histograms (quantile bins of each score, 2000 bins) so a resample is
a weighted sum; p = two-sided bootstrap p (2 x the smaller tail of the difference around 0), 95 % percentile CI.
Output: results/patient_level_tests.csv/.txt
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; NB, NBOOT = 2000, 2000
MAIN = "tuar+tuev+pm_path-neg"; TUARONLY = "tuar_path-none"
WF = sys.argv[1] if len(sys.argv) > 1 else str(H / "results" / "cv_per_fold.csv"); SUF = sys.argv[2] if len(sys.argv) > 2 else ""
W = pd.read_csv(WF)


def sets(ds, cov, U):
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), (U & (K.ANY_ART | K.ANY_PATH)) == 0, has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    if ds == "tuev": return (has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0), has(["BCKG"]) & ((U & (K.ANY_ART | K.ANY_PATH)) == 0),
                            has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0))
    return has(["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]), has(["BCKG"]) & ((U & K.ANY_ART) == 0), np.zeros(len(U), bool)


def hists(model, ds, fold):
    """-> patients (sorted), dict set -> (n_pat, NB) histograms of the model score."""
    d = H / "runs" / f"{MAIN if model.startswith('energy') else model}_fold{fold}_run1"
    z = np.load(d / f"test_{ds}.npz"); cov = z["cov"].astype(np.float32); U = z["union"]; art, clean, path = sets(ds, cov, U)
    if model.startswith("energy"): s = z[model.split()[1]].astype(np.float64)
    else:
        P = z["P"].astype(np.float32); w = 0.0
        if model == MAIN:
            w = float(W[(W.cfg == MAIN) & (W.fold == fold) & (W.dataset == ds) & (W.score == "pathology-aware")].w.iloc[0])
        s = (P[:, 5] * (1 - P[:, 6]) ** w).astype(np.float64)
    keep = art | clean | path; s, pat = s[keep], z["patient"][keep]; art, clean, path = art[keep], clean[keep], path[keep]
    edges = np.unique(np.quantile(s, np.linspace(0, 1, NB + 1)[1:-1])); b = np.searchsorted(edges, s, side="right")
    pats, pi = np.unique(pat, return_inverse=True); out = {}
    for name, m in (("art", art), ("clean", clean), ("path", path)):
        h = np.zeros((len(pats), NB)); np.add.at(h, (pi[m], b[m]), 1); out[name] = h
    return pats, out


def metric(h, kind):
    a = h["art"]; neg = h["clean"] if kind == "auc" else h["path"]
    if kind == "auc":
        below = np.cumsum(neg, -1) - neg
        return ((a * below).sum(-1) + 0.5 * (a * neg).sum(-1)) / (a.sum(-1) * neg.sum(-1))
    ca = np.cumsum(a, -1) / a.sum(-1, keepdims=True); k = (ca >= 0.2).argmax(-1)        # bin holding the 20 % quantile
    cn = np.cumsum(neg[..., ::-1], -1)[..., ::-1]                                         # count with bin >= k
    return np.take_along_axis(cn, k[..., None], -1)[..., 0] / neg.sum(-1)


COMP = [("P", "P1", "tuev", "fpr", "energy hf"), ("P", "P2", "tuev", "fpr", TUARONLY), ("P", "P3", "tuar", "fpr", "energy hf"),
        ("D", "D1", "tuar", "auc", "energy maxabs"), ("D", "D2", "tuev", "auc", "energy hf"), ("D", "D3", "pm", "auc", "energy maxabs")]
rng = np.random.default_rng(42); rows = []
for fam, hid, ds, kind, other in COMP:
    D, pts, npat = [], [], []
    for fold in range(1, 6):
        pm_, hm = hists(MAIN, ds, fold); po, ho = hists(other, ds, fold); assert (pm_ == po).all()
        n = len(pm_); npat.append(n); r = np.random.default_rng(42 if ds != "tuar" else 42 + fold)  # shared draw for fixed test sets
        Wt = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(NBOOT)]).astype(np.float64)  # (B, n)
        agg = lambda h: {k: Wt @ v for k, v in h.items()}
        with np.errstate(invalid="ignore", divide="ignore"): D.append(metric(agg(hm), kind) - metric(agg(ho), kind))
        one = lambda h: {k: v.sum(0, keepdims=True) for k, v in h.items()}
        pts.append((metric(one(hm), kind)[0], metric(one(ho), kind)[0]))
    # a resample without any pathology unit of a fold leaves that fold undefined -> average over the defined folds
    D = np.array(D); ok = np.isfinite(D).any(0); diffs = np.nanmean(D[:, ok], 0)
    pts = np.array(pts).mean(0); d0 = pts[0] - pts[1]
    p = min(1.0, max(1 / NBOOT, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    rows.append(dict(family=fam, id=hid, dataset=ds, metric="FPR path @sens80" if kind == "fpr" else "AUROC art vs clean",
                     main=pts[0], other_name=other, other=pts[1], diff=d0, ci_lo=np.quantile(diffs, 0.025),
                     ci_hi=np.quantile(diffs, 0.975), p_boot=p, n_patients=int(np.sum(npat) if ds == "tuar" else npat[0]),
                     frac_fold_undefined=float(np.isnan(D).mean())))
    print(rows[-1], flush=True)
R = pd.DataFrame(rows)
for fam, g in R.groupby("family"):
    o = g.p_boot.sort_values(); run, adj = 0, {}
    for i, (ix, p) in enumerate(o.items()): run = max(run, min(1, (len(o) - i) * p)); adj[ix] = run
    R.loc[list(adj), "p_holm"] = pd.Series(adj)
R.to_csv(H / "results" / f"patient_level_tests{SUF}.csv", index=False)
pd.set_option("display.width", 250); txt = R.round(4).to_string(index=False)
(H / "results" / f"patient_level_tests{SUF}.txt").write_text(txt, encoding="utf-8"); print(txt)
