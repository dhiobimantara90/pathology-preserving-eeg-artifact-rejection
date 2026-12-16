"""
08_summary_cv.py -- 5-fold patient CV summary (run 1 of each fold) for the channel-level models + energy baselines.
Per fold: w of the pathology-aware score s = p_ANY * (1 - p_PATH)^w chosen on that fold's validation predictions
(same criterion J as 06_pathology_aware_score.py), applied unchanged to test. Metrics per test set as in script 06.
Statistics: Nadeau-Bengio corrected resampled t-test over folds (n_test/n_train = 1/(k-1)), Holm correction within
each family (one family = one dataset x one metric). Comparisons: main model (tuar+tuev+pm, pathology-aware) vs
every other configuration and vs the best energy baseline of that metric.
Output: results/cv_per_fold.csv, results/cv_summary.txt, results/cv_test.csv
RUN  python 08_summary_cv.py
"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; WS = [0, 0.25, 0.5, 1, 2]
CFGS = ["tuar+tuev+pm_path-neg", "tuar+tuev_path-neg", "tuar_path-neg", "tuar_path-none"]
MAIN = ("tuar+tuev+pm_path-neg", "pathology-aware"); RUN = 1


def sets(ds, cov, U):
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), (U & (K.ANY_ART | K.ANY_PATH)) == 0, has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    if ds == "tuev": return (has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0), has(["BCKG"]) & ((U & (K.ANY_ART | K.ANY_PATH)) == 0),
                            has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0))
    return has(["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]), has(["BCKG"]) & ((U & K.ANY_ART) == 0), np.zeros(len(U), bool)


def auc(s, p, n): return roc_auc_score(np.r_[np.ones(p.sum()), np.zeros(n.sum())], np.r_[s[p], s[n]]) if p.sum() and n.sum() else np.nan
def load(f): z = np.load(f); return z["P"].astype(np.float32), z["cov"].astype(np.float32), z["union"], z
def score(P, w): return P[:, 5] * (1 - P[:, 6]) ** w


def metrics(s, art, clean, path):
    t = np.quantile(s[art], 0.2)
    return dict(auc_art_clean=auc(s, art, clean), auc_art_path=auc(s, art, path), fpr_clean80=float((s[clean] >= t).mean()),
                fpr_path80=float((s[path] >= t).mean()) if path.any() else np.nan)


rows = []
for cfg in CFGS:
    train = cfg.split("_path")[0].split("+")
    for fold in range(1, 6):
        d = H / "runs" / f"{cfg}_fold{fold}_run{RUN}"
        if not (d / "test_tuar.npz").exists(): continue
        vals = {ds: load(d / f"val_{ds}.npz") for ds in train if (d / f"val_{ds}.npz").exists()}
        J = {}
        for w in WS:
            a1 = [auc(score(P, w), *sets(ds, c, U)[:2]) for ds, (P, c, U, _) in vals.items()]
            a2 = [x for x in (auc(score(P, w), sets(ds, c, U)[0], sets(ds, c, U)[2]) for ds, (P, c, U, _) in vals.items()) if np.isfinite(x)]
            J[w] = 0.5 * np.nanmean(a1) + 0.5 * (np.mean(a2) if a2 else np.nanmean(a1))
        w_sel = max(J, key=J.get)
        for ds in ["tuar", "tuev", "pm"]:
            P, c, U, z = load(d / f"test_{ds}.npz"); art, clean, path = sets(ds, c, U)
            for tag, w in (("plain", 0), ("pathology-aware", w_sel)):
                rows.append(dict(cfg=cfg, fold=fold, dataset=ds, score=tag, w=w, **metrics(score(P, w), art, clean, path)))
            if cfg == CFGS[0] or not any(r["cfg"] == "energy" and r["fold"] == fold and r["dataset"] == ds for r in rows):
                for name in ("hf", "maxabs"):
                    if any(r["cfg"] == "energy" and r["fold"] == fold and r["dataset"] == ds and r["score"] == name for r in rows): continue
                    rows.append(dict(cfg="energy", fold=fold, dataset=ds, score=name, w=np.nan, **metrics(z[name], art, clean, path)))
        print(f"{cfg} fold{fold}: w = {w_sel}", flush=True)

R = pd.DataFrame(rows); R.to_csv(H / "results" / "cv_per_fold.csv", index=False)
M = ["auc_art_clean", "auc_art_path", "fpr_clean80", "fpr_path80"]
G = R.groupby(["dataset", "cfg", "score"])
S = G[M].mean().round(3).astype(str) + " ± " + G[M].std().round(3).astype(str); S["folds"] = G.size(); S = S.reset_index()


def nb_test(diff, k):
    """Nadeau-Bengio corrected resampled t-test; diff = per-fold differences."""
    n = len(diff); m, v = diff.mean(), diff.var(ddof=1)
    if n < 2 or v == 0: return np.nan, np.nan
    t = m / np.sqrt((1 / n + 1 / (k - 1)) * v); return t, 2 * stats.t.sf(abs(t), n - 1)


T = []
for ds in ["tuar", "tuev", "pm"]:
    for met in M:
        better_low = met.startswith("fpr")
        main = R[(R.dataset == ds) & (R.cfg == MAIN[0]) & (R.score == MAIN[1])].set_index("fold")[met]
        if main.isna().all(): continue
        comps = [(c, s) for c in CFGS for s in ("plain", "pathology-aware") if (c, s) != MAIN]
        en = R[(R.dataset == ds) & (R.cfg == "energy")].groupby("score")[met].mean()
        best_en = (en.idxmin() if better_low else en.idxmax()) if en.notna().any() else None
        if best_en: comps.append(("energy", best_en))
        fam = []
        for c, s in comps:
            o = R[(R.dataset == ds) & (R.cfg == c) & (R.score == s)].set_index("fold")[met]
            f = main.index.intersection(o.index); dlt = (main[f] - o[f]).values
            if len(f) < 2 or np.isnan(dlt).any(): continue
            t, p = nb_test(dlt, 5); fam.append(dict(dataset=ds, metric=met, vs=f"{c} | {s}", folds=len(f), diff_mean=dlt.mean(), t=t, p=p))
        ps = np.array([x["p"] for x in fam]); order = np.argsort(ps); adj = np.empty_like(ps); run = 0
        for i, j in enumerate(order): run = max(run, min(1, (len(ps) - i) * ps[j])); adj[j] = run
        for x, a in zip(fam, adj): x["p_holm"] = a; T.append(x)
T = pd.DataFrame(T); T.to_csv(H / "results" / "cv_test.csv", index=False)
pd.set_option("display.width", 250)
txt = S.to_string(index=False) + "\n\nMain = " + " | ".join(MAIN) + " (diff = main - other)\n" + T.round(4).to_string(index=False)
(H / "results" / "cv_summary.txt").write_text(txt, encoding="utf-8"); print(txt)
