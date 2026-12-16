"""
03_energy_baselines.py -- Training-free per-channel baselines (signal energy/amplitude features) on TUAR, TUEV and
PhysioMotion, and the artifact-vs-pathology trade-off. Units and features: common.py.

Sets (per dataset; 'A >= 50 %' = class covers at least half of the channel-second)
  TUAR  artifact = any TUAR artifact >= 50 %;  clean = no artifact/pathology bit;  pathology = SEIZ >= 50 %, no artifact
  TUEV  artifact = EYEM or ARTF >= 50 %, no pathology;  clean = BCKG >= 50 %, no artifact/pathology;
        pathology = SPSW/GPED/PLED >= 50 %, no artifact   (eval and train partitions reported separately)
  PM    artifact = any PhysioMotion artifact >= 50 %;  clean = baseline (open/close eyes) >= 50 %, no artifact;
        rest = un-annotated task time (reported separately; not assumed clean)
Metrics per feature (higher = more artifact-like): AUROC artifact vs clean, per-class AUROC, AUROC artifact vs
  pathology, and at the threshold giving 80 % artifact sensitivity (set on the same dataset; descriptive):
  false-positive rate on clean and on pathology units.
OUT results/energy_baselines.csv, results/energy_baselines.txt
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import common as K

CACHE = HERE / (sys.argv[1] if len(sys.argv) > 1 else "cache"); OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
FEATS = K.FEATS + [f + "_rel" for f in K.FEATS]
t0 = time.time()


def collect(ds):
    F = {f: [] for f in FEATS}; C, U, P, S = [], [], [], []
    for u in K.iter_units(CACHE / f"{ds}.h5"):
        n = u["cov"].shape[0] * (1 if u["tuev"] else 20) if not u["tuev"] else u["cov"].shape[0]
        for f in FEATS: F[f].append(u["feats"][f].reshape(-1))
        C.append(u["cov"].reshape(-1, 15)); U.append(u["union"].reshape(-1))
        P += [u["attrs"]["patient"]] * len(U[-1]); S += [u["attrs"]["split"]] * len(U[-1])
    print(f"{ds}: {sum(len(x) for x in U):,} units | {time.time()-t0:.0f}s", flush=True)
    return {f: np.concatenate(v) for f, v in F.items()}, np.concatenate(C), np.concatenate(U), np.array(P), np.array(S)


def has(C, names, thr=0.5): return np.any(np.stack([C[:, K.BIT[c]] >= thr for c in names], 1), 1)
def none(U, mask): return (U & mask) == 0


def auc(score, pos, neg):
    if pos.sum() == 0 or neg.sum() == 0: return np.nan
    return roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[score[pos], score[neg]])


rows = []
def evaluate(ds, part, F, C, U, art_cls, pos, clean, path, extra=None):
    print(f"  {ds}/{part}: artifact {pos.sum():,} | clean {clean.sum():,} | pathology {path.sum():,}", flush=True)
    for f in FEATS:
        s = F[f]; t80 = np.quantile(s[pos], 0.20) if pos.any() else np.nan
        r = {"dataset": ds, "part": part, "feature": f, "n_art": int(pos.sum()), "n_clean": int(clean.sum()),
             "n_path": int(path.sum()), "AUROC art vs clean": auc(s, pos, clean), "AUROC art vs path": auc(s, pos, path),
             "FPR clean @sens80": float((s[clean] >= t80).mean()) if clean.any() else np.nan,
             "FPR path @sens80": float((s[path] >= t80).mean()) if path.any() else np.nan}
        for c in art_cls:
            pc = has(C, [c]) & pos
            if pc.sum() >= 50: r[f"AUROC {c}"] = auc(s, pc, clean)
        if extra is not None: r["FPR rest @sens80"] = float((s[extra] >= t80).mean())
        rows.append(r)


# ---------------------------------------------------------------- TUAR
F, C, U, P, S = collect("tuar")
TA = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]
mask_ap = K.ANY_ART | K.ANY_PATH
evaluate("TUAR", "all", F, C, U, TA, has(C, TA), none(U, mask_ap), has(C, ["SEIZ"]) & none(U, K.ANY_ART))
del F, C, U
# ---------------------------------------------------------------- TUEV
F, C, U, P, S = collect("tuev")
for part in ["eval", "train"]:
    m = S == part
    evaluate("TUEV", part, {f: v[m] for f, v in F.items()}, C[m], U[m], ["EYEM", "ARTF"],
             has(C[m], ["EYEM", "ARTF"]) & none(U[m], K.ANY_PATH), has(C[m], ["BCKG"]) & none(U[m], mask_ap),
             has(C[m], ["SPSW", "GPED", "PLED"]) & none(U[m], K.ANY_ART))
del F, C, U
# ---------------------------------------------------------------- PhysioMotion
F, C, U, P, S = collect("pm")
PA = ["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]
evaluate("PhysioMotion", "all", F, C, U, PA, has(C, PA), has(C, ["BCKG"]) & none(U, K.ANY_ART),
         np.zeros(len(U), bool), extra=(U == 0))

R = pd.DataFrame(rows); R.to_csv(OUT / "energy_baselines.csv", index=False)
cols = ["dataset", "part", "feature", "AUROC art vs clean", "AUROC art vs path", "FPR clean @sens80", "FPR path @sens80"] + \
       [c for c in R.columns if c.startswith("AUROC ") and c not in ("AUROC art vs clean", "AUROC art vs path")] + \
       [c for c in R.columns if c == "FPR rest @sens80"]
txt = R[cols].round(3).to_string(index=False); (OUT / "energy_baselines.txt").write_text(txt, encoding="utf-8")
print(txt); print(f"Done in {(time.time()-t0)/60:.1f} min")
