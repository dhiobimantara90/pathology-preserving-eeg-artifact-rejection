"""
11_event_rejection.py -- EVENT-level pathology loss after artifact rejection (5-fold CV predictions, run 1).

Each test unit (derivation x second) is mapped back to (recording, derivation, start bin) by replaying the unit order
of 04_train_detector.eval_units (checked against the saved 'union' labels). A model 'rejects' a unit when its score
>= t80, the threshold giving 80 % artifact sensitivity on that test set (as in all other analyses).

TUEV  epileptiform event = all epileptiform units (SPSW/GPED/PLED >= 50 %, no artifact) of one recording with the same
      onset second (the channels annotated for one discharge). Lost = every channel of the event rejected;
      touched = at least one channel rejected.  Long GPED/PLED runs count once per second.
TUAR  seizure event = contiguous run of seconds with a seizure unit in a recording. Per event: fraction of its seconds
      in which every seizure channel is rejected ('seizure time lost'); event lost = that fraction >= 50 %.
Models: main (tuar+tuev+pm, path-neg) with w chosen on validation and w = 0.25 (sensitivity); main plain (w = 0);
TUAR-only detector (tuar, path-none); energy hf and maxabs. Mean over the 5 folds; 95 % CI and p from a patient
cluster bootstrap (B = 2000, thresholds kept fixed) for main(w val) and main(w 0.25) vs TUAR-only and vs energy hf.
Output: results/event_rejection.csv/.txt
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, h5py

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
import partition as PS
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; LR, SEG, NB = 10, 10, 100; NBOOT = 2000
MAIN = "tuar+tuev+pm_path-neg"; TUARONLY = "tuar_path-none"
W = pd.read_csv(H / "results" / "cv_per_fold.csv")


def unit_index(ds, fold):
    """-> rec (n,), deriv (n,), bin (n,) in the order of test_<ds>.npz."""
    S = PS.splits(fold); R, D, T = [], [], []
    with h5py.File(H / "cache" / f"{ds}.h5", "r") as f:
        for k in f.keys():
            if S[k][2] != "test": continue
            lab = f[k]["lab"][:]; n10 = min(lab.shape[1], f[k]["sig"].shape[1] // 25)
            if n10 < NB: continue
            if ds != "tuev":
                starts = np.arange(0, n10 - NB + 1, NB)
                s_, d_, j_ = np.meshgrid(starts, np.arange(20), np.arange(SEG), indexing="ij")
                R += [k] * s_.size; D.append(d_.ravel()); T.append((s_ + j_ * LR).ravel())
            else:
                ann = lab[:, :n10] != 0
                st = ann & ~np.concatenate([np.zeros((20, 1), bool), ann[:, :-1]], 1)
                en = ann & ~np.concatenate([ann[:, 1:], np.zeros((20, 1), bool)], 1)
                ustart = np.zeros((20, n10 + NB), bool)
                for d in range(20):
                    for s0, e0 in zip(np.flatnonzero(st[d]), np.flatnonzero(en[d])): ustart[d, np.arange(s0, e0 + 1 - LR + 1, LR)] = True
                for o in np.unique(np.flatnonzero(st.any(0)) % LR):
                    starts = np.arange(o, n10 - NB + 1, NB)
                    if len(starts) == 0: continue
                    uidx = np.array([[s + j * LR for j in range(SEG)] for s in starts])
                    keep = np.stack([ustart[d][uidx] for d in range(20)], 1)                  # (n, 20, 10)
                    s_, d_, j_ = np.meshgrid(np.arange(len(starts)), np.arange(20), np.arange(SEG), indexing="ij")
                    bins = uidx[s_, j_]
                    R += [k] * int(keep.sum()); D.append(d_[keep]); T.append(bins[keep])
    return np.array(R), np.concatenate(D), np.concatenate(T)


def sets(ds, cov, U):
    has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), has(["SEIZ"]) & ((U & K.ANY_ART) == 0)
    return has(["EYEM", "ARTF"]) & ((U & K.ANY_PATH) == 0), has(["SPSW", "GPED", "PLED"]) & ((U & K.ANY_ART) == 0)


def model_scores(model, ds, fold, w=None):
    z = np.load(H / "runs" / f"{MAIN if model.startswith('energy') else model}_fold{fold}_run1" / f"test_{ds}.npz")
    if model.startswith("energy"): s = z[model.split()[1]].astype(np.float64)
    else: P = z["P"].astype(np.float32); s = P[:, 5] * (1 - P[:, 6]) ** (w or 0)
    return s, z


MODELS = {"main | w val": (MAIN, "val"), "main | w 0.25": (MAIN, 0.25), "main | plain": (MAIN, 0),
          "TUAR-only | plain": (TUARONLY, 0), "energy hf": ("energy hf", None), "energy maxabs": ("energy maxabs", None)}
per = {}                                                     # (ds, model, fold) -> (patient per event, value per event)
for ds in ["tuev", "tuar"]:
    for fold in range(1, 6):
        rec, der, b = unit_index(ds, fold)
        for mname, (m, w) in MODELS.items():
            if w == "val": w = float(W[(W.cfg == MAIN) & (W.fold == fold) & (W.dataset == ds) & (W.score == "pathology-aware")].w.iloc[0])
            s, z = model_scores(m, ds, fold, w)
            assert len(s) == len(rec), (ds, fold, len(s), len(rec))
            cov = z["cov"].astype(np.float32); U = z["union"]; art, path = sets(ds, cov, U); pat = z["patient"]
            rej = s >= np.quantile(s[art], 0.2)
            df = pd.DataFrame(dict(rec=rec[path], t=b[path] // LR if ds == "tuar" else b[path], rej=rej[path], pat=pat[path]))
            if ds == "tuev":
                ev = df.groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all"), touched=("rej", "any"))
                per[(ds, mname, fold)] = ev[["pat", "lost", "touched"]]
            else:
                sec = df.groupby(["rec", "t"]).agg(pat=("pat", "first"), lost=("rej", "all")).reset_index().sort_values(["rec", "t"])
                sec["ev"] = ((sec.t.diff() != 1) | (sec.rec != sec.rec.shift())).cumsum()
                ev = sec.groupby("ev").agg(pat=("pat", "first"), frac=("lost", "mean"))
                ev["lost"] = ev.frac >= 0.5; per[(ds, mname, fold)] = ev[["pat", "frac", "lost"]]
        print(f"{ds} fold {fold}: {len(per[(ds, 'energy hf', fold)])} events", flush=True)

METRICS = {"tuev": ["lost", "touched"], "tuar": ["frac", "lost"]}
LABEL = {("tuev", "lost"): "epileptiform events lost (all channels rejected)", ("tuev", "touched"): "epileptiform events touched (>= 1 channel rejected)",
         ("tuar", "frac"): "seizure time lost (all seizure channels rejected)", ("tuar", "lost"): "seizure events lost (>= 50 % of time)"}


def fold_means(ds, mname, met, weights=None):
    out = []
    for fold in range(1, 6):
        e = per[(ds, mname, fold)]
        if weights is None: out.append(e[met].astype(float).mean())
        else:
            wv = e.pat.map(weights[fold]).fillna(0).values
            out.append(np.nan if wv.sum() == 0 else (e[met].astype(float).values * wv).sum() / wv.sum())
    return np.nanmean(out)


rows = []
for ds in ["tuev", "tuar"]:
    for met in METRICS[ds]:
        for mname in MODELS: rows.append(dict(dataset=ds, metric=LABEL[(ds, met)], model=mname, value=fold_means(ds, mname, met),
                                              n_events=int(np.mean([len(per[(ds, mname, f)]) for f in range(1, 6)]))))
        # patient cluster bootstrap
        rng = np.random.default_rng(42)
        pats = {f: np.unique(per[(ds, "energy hf", f)].pat) for f in range(1, 6)}
        draws = []
        for _ in range(NBOOT):            # TUEV: one shared patient draw (same test set in every fold); TUAR: per fold
            if ds == "tuev":
                p = pats[1]; c = np.bincount(rng.integers(0, len(p), len(p)), minlength=len(p))
                draws.append({f: pd.Series(c, index=p) for f in range(1, 6)})
            else:
                draws.append({f: pd.Series(np.bincount(rng.integers(0, len(pats[f]), len(pats[f])), minlength=len(pats[f])),
                                           index=pats[f]) for f in range(1, 6)})
        for a_ in ("main | w val", "main | w 0.25"):
            for b_ in ("TUAR-only | plain", "energy hf"):
                d = np.array([fold_means(ds, a_, met, wt) - fold_means(ds, b_, met, wt) for wt in draws]); d = d[np.isfinite(d)]
                p = min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))
                rows.append(dict(dataset=ds, metric=LABEL[(ds, met)], model=f"DIFF {a_} - {b_}",
                                 value=fold_means(ds, a_, met) - fold_means(ds, b_, met), ci_lo=np.quantile(d, 0.025),
                                 ci_hi=np.quantile(d, 0.975), p_boot=p))
        print(f"done {ds} {met}", flush=True)
R = pd.DataFrame(rows); R.to_csv(H / "results" / "event_rejection.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
txt = R.round(4).to_string(index=False); (H / "results" / "event_rejection.txt").write_text(txt, encoding="utf-8"); print(txt)
