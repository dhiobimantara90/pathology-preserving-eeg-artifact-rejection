"""
29_peh2022_vepiset.py -- vEpiSet: published detector (Peh et al. 2022, script 27) without retraining, same units, events and
thresholds as script 21 (events and bootstrap design taken from its source). 'val' = threshold of 80 % sensitivity on the
TUAR validation set; 'matched' = the joint detector set to the share of units without discharges that Peh rejects at 'val'.
The saved detectors are reloaded and the combination refitted; the saved TUEV scores must be reproduced.
OUT runs_peh/fold<f>_run1/test_vepi.npz (s, thr), results/peh_vepiset.csv     RUN python 29_peh2022_vepiset.py
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, h5py, torch
from scipy.signal import sosfiltfilt, resample_poly
H = Path(__file__).resolve().parent; NBOOT = 10000; t0 = time.time()
S27 = (H / "27_peh2022_train.py").read_text(encoding="utf-8"); S21 = (H / "21_vepiset_external.py").read_text(encoding="utf-8")
for f in range(1, 6):
    OUTF = H / f"runs_peh/fold{f}_run1/test_vepi.npz"
    if OUTF.exists(): continue
    sys.argv = ["27_peh2022_train.py", "--fold", str(f)]; n = {"__file__": str(H / "27_peh2022_train.py"), "__name__": "peh"}
    exec(S27[: S27.index("t00 = time.time(); lim")], n); DET = {}
    for c in n["FAM"]:
        cand = [(L, *n["train_one"](c, L, None, None)) for L in n["LS"]]
        DET[c] = max(cand, key=lambda q: (-1 if np.isnan(q[2]) else q[2], q[0]))[:2]
    sc = lambda D: np.stack([n["logit"](m, D, torch.arange(len(D["t"]), device="cuda"), L) for L, m in DET.values()], 1)
    VA = n["load"]("tuar", "val"); Zv = np.clip(sc(VA), -20, 20); art, clean, _ = n["sets"]("tuar", VA); full = art.copy()
    art &= (VA["union"] & n["K"].ANY_PATH) == 0; q = art | clean
    clf = n["LogisticRegression"](class_weight="balanced", max_iter=1000).fit(Zv[q], art[q]); thr = np.quantile(clf.decision_function(Zv)[full], 0.2)
    TE = n["load"]("tuev", "test"); d = np.abs(clf.decision_function(np.clip(sc(TE), -20, 20)) - np.load(OUTF.with_name("test_tuev.npz"))["s"]).max()
    print(f"fold {f}: max |ds| on saved TUEV scores {d:.5f} | threshold {thr:.3f} | {time.time() - t0:.0f}s", flush=True); assert d < 0.02
    out = []; PAD = n["PAD"]
    with h5py.File(H / "cache" / "vepi.h5", "r") as h:
        for k in sorted(h.keys()):
            sig = h[k]["sig"][:].astype(np.float32); de, t = n["grid"]("vepi", np.zeros((20, sig.shape[1] // 25), np.uint16), sig.shape[1])
            x = sosfiltfilt(n["SOS"], resample_poly(sig, 64, 125, axis=1), axis=1)
            x = np.pad(np.arcsinh(x / 10.0), ((0, 0), (PAD, PAD)), mode="reflect").astype(np.float16)
            D = dict(x=torch.from_numpy(x.ravel()).cuda(), t=t, pos=torch.from_numpy(de * x.shape[1] + PAD + np.round(t * 12.8).astype(np.int64)).cuda())
            out.append(clf.decision_function(np.clip(sc(D), -20, 20)))
    np.savez_compressed(OUTF, s=np.concatenate(out).astype(np.float32), thr=thr); print(f"fold {f} scored | {time.time() - t0:.0f}s", flush=True)

i0 = S21.index("# ------------------------------------------------------------------ vEpiSet units"); i1 = S21.index("rows, per, reg_rows = [], {}, []")
code = S21[S21.index("import argparse"): S21.index("ap = argparse")] + S21[S21.index("B = K.BIT; FAM"): S21.index('dev = torch.device("cuda")')] + "\nt0 = 0; import time\n" + S21[S21.index("def run_dir"): S21.index("def load_model")] + S21[i0:i1]
code = "\n".join(l for l in code.splitlines() if ".to_csv(" not in l).replace('(H / "results" / "vepiset_events.txt").write_text(cnt, encoding="utf-8"); ', "")
v = {"__file__": str(H / "x.py")}; sys.argv = ["x"]; exec(code, v)
from types import SimpleNamespace; v["A"] = SimpleNamespace(skip_predict=True)
EV, PE, NORMAL, W = v["EV"], v["PATH_EV"], v["NORMAL"], v["W"]; pe, pu = EV.rec.values, EV.rec.values[PE]
ARCHS = ["main", "cnn", "eegnet", "shallow", "conformer"]; per, vol = {}, {}


def add(tn, k, f, s, thr):
    rej, pr, lost, touched = v["outcomes"](s, thr); vol.setdefault((tn, k), []).append(rej[NORMAL].mean())
    for m, (p, x) in dict(units=(pu, pr), complete=(pe, lost), any_channel=(pe, touched)).items(): per[(tn, k, m, f)] = (p, x * 1.0)


for f in range(1, 6):
    z = np.load(H / f"runs_peh/fold{f}_run1/test_vepi.npz"); s, thr = z["s"].astype(np.float64), float(z["thr"]); assert len(s) == v["N"]
    q = (s[NORMAL] >= thr).mean()
    for tn in ("val", "matched"): add(tn, "peh", f, s, thr)
    for a in ARCHS:
        w = float(W.query("arch==@a and cfg=='tuar+tuev+pm_path-neg' and fold==@f and score=='pathology-aware'").w.iloc[0])
        sj = v["vepi_scores"](v["JOINT"], a, f, w).astype(np.float64)
        add("val", a, f, sj, v["tuar_val_threshold"](v["run_dir"](v["JOINT"], a, f), w))
        add("matched", a, f, sj, np.quantile(sj[NORMAL], 1 - q))
ALLP = np.array(sorted(EV.rec.unique())); rng = np.random.default_rng(42)
C = np.stack([np.bincount(rng.integers(0, len(ALLP), len(ALLP)), minlength=len(ALLP)) for _ in range(NBOOT)]); rows = []


def rate(tn, k, m):
    pt, bs = [], []
    for f in range(1, 6):
        p, x = per[(tn, k, m, f)]; i = np.searchsorted(ALLP, p); pt.append(x.mean())
        bs.append((C @ np.bincount(i, x, len(ALLP))) / np.maximum(C @ np.bincount(i, minlength=len(ALLP)), 1))
    return np.mean(pt), np.mean(bs, 0)


for tn in ("val", "matched"):
    for m in ("complete", "any_channel", "units"):
        p0, b0 = rate(tn, "peh", m); rows.append(dict(threshold=tn, metric=m, model="peh", rej_normal=np.mean(vol[(tn, "peh")]), value=p0, lo=np.quantile(b0, .025), hi=np.quantile(b0, .975)))
        R = []
        for a in ARCHS:
            x, b = rate(tn, a, m); d = b - b0
            R.append(dict(threshold=tn, metric=m, model=a + " joint", rej_normal=np.mean(vol[(tn, a)]), value=x, lo=np.quantile(b, .025), hi=np.quantile(b, .975), diff=x - p0,
                          d_lo=np.quantile(d, .025), d_hi=np.quantile(d, .975), p=min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
        o = np.argsort([r["p"] for r in R]); run = 0.0
        for i, j in enumerate(o): run = max(run, min(1.0, (5 - i) * R[j]["p"])); R[j]["p_holm"] = run
        rows += R
R = pd.DataFrame(rows); R.to_csv(H / "results" / "peh_vepiset.csv", index=False); pd.set_option("display.width", 260, "display.max_columns", 30); print(R.round(4).to_string(index=False))
