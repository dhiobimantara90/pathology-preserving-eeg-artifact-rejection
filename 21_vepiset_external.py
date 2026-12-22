"""
21_vepiset_external.py -- External test on vEpiSet (cache of 20_vepiset_cache.py): rejection of interictal epileptiform
discharges (IEDs) from a second hospital and recording system by the trained detectors, without any retraining or tuning.
External test: isolated interictal discharges of a second hospital and recording system.

MODELS   per architecture (main = CNN-transformer, cnn, eegnet, shallow, conformer) and fold 1-5 the saved model.pt of the
         joint detector (tuar+tuev+pm_path-neg, pathology-aware score with the w chosen on validation, from
         results/architectures_per_fold.csv) and of the TUAR-only detector (tuar_path-none, plain score); energy 30-100 Hz
         (hf) and max|x| (maxabs) as training-free baselines. Model classes are taken unchanged from 04_train_detector.py.
         A check reproduces the saved TUAR test predictions of fold 1 before vEpiSet is scored.
UNITS    every whole second of each recording and each of the 20 derivations, predicted in consecutive non-overlapping
         10-s segments (as TUAR and PhysioMotion test recordings); the tail shorter than 10 s is not scored.
EVENTS   (fixed before any result was seen) '!' marks an IED at time t -> second floor(t); '!start' ... next '!end'
         -> every second of the interval. An epileptiform event = the seconds with a mark in one recording (as TUEV).
         The spatial category of the 4-s IED epoch that contains the second (vepi_epochs.csv; nearest IED epoch of the
         same recording within 4 s if the mark lies on an epoch edge) gives the derivations of the event:
         generalized -> all 20; frontal -> derivations with FP1/FP2/F3/F4/F7/F8; temporal -> F7/F8/T3/T4/T5/T6;
         centro-parietal -> C3/C4/CZ/P3/P4; occipital -> O1/O2 (a derivation belongs to a region when one of its two
         electrodes does). Laterality is not annotated, so focal regions include both sides. Pathological units = the
         region derivations in the event seconds. Complete rejection = all units of an event rejected; any-channel = >= 1.
THRESH   no artifact labels exist in vEpiSet, so the artifact sensitivity cannot be fixed on the test set.
         (1) 'val': the threshold of 80 % artifact sensitivity on the TUAR validation set of the same fold (as in use
             without test labels; manuscript Section 2.9, script 15).
         (2) 'matched': per architecture and fold, the joint detector's threshold is set so that it rejects the same share
             of units in the 32 recordings without IEDs as the TUAR-only detector at its 'val' threshold (equal
             rejection volume on EEG without discharges).
STATS    patient-cluster bootstrap over the 52 recordings with IEDs (one patient each), B = 10000, seed 42, one shared draw
         for all folds (same test set in every fold, as TUEV in script 14); value = mean over the 5 folds; joint - TUAR-only
         per architecture with two-sided bootstrap p, Holm over the five architectures.
OUT      runs/<run>_fold<f>_run1/test_vepi.npz (P float16 per unit), cache/vepi_units.npz (unit index + energy features),
         results/vepiset_external.csv/.txt, results/vepiset_per_fold.csv, results/vepiset_per_region.csv,
         results/vepiset_events.txt (counts)
RUN      python 21_vepiset_external.py [--folds 1] [--archs cnn] [--skip-predict]
"""
import argparse, re, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, h5py, torch, torch.nn as nn, torch.nn.functional as Fn

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
import partition as PS
ap = argparse.ArgumentParser()
ap.add_argument("--folds", default="1,2,3,4,5"); ap.add_argument("--archs", default="main,cnn,eegnet,shallow,conformer")
ap.add_argument("--skip-predict", action="store_true", help="reuse existing test_vepi.npz files")
A = ap.parse_args()
FOLDS = [int(f) for f in A.folds.split(",")]; ARCHS = A.archs.split(",")
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; FS, LR, SEG, NB = 250, 10, 10, 100; NBOOT = 10000
JOINT, TONLY = "tuar+tuev+pm_path-neg", "tuar_path-none"
W = pd.read_csv(H / "results" / "architectures_per_fold.csv")
dev = torch.device("cuda"); t0 = time.time()
print("device:", torch.cuda.get_device_name(0), flush=True)

# ------------------------------------------------------------------ model classes of script 04 (source, unchanged)
SRC = (H / "04_train_detector.py").read_text(encoding="utf-8").splitlines()
i0 = next(i for i, l in enumerate(SRC) if l.startswith("# =") and l.rstrip().endswith("model"))
i1 = next(i for i, l in enumerate(SRC) if l.startswith("model = ("))
MODEL_SRC = "\n".join(SRC[i0:i1])


def build(arch):
    ns = dict(np=np, torch=torch, nn=nn, Fn=Fn, FS=FS, LR=LR, SEG=SEG, NB=NB, K=K, a=SimpleNamespace(arch=arch))
    exec(MODEL_SRC, ns)
    cls = {"eegnet": "EEGNet", "shallow": "ShallowNet", "conformer": "Conformer"}.get(arch, "Net")
    return ns[cls]().to(dev)


def xin(sig): return np.arcsinh(sig.astype(np.float32) / 10.0)


@torch.no_grad()
def predict(model, sig):
    """sig (20, n) uV -> P (n_seg * 20 * 10, 7) in the unit order (segment, derivation, second) of script 04."""
    n10 = sig.shape[1] // 25; starts = np.arange(0, n10 - NB + 1, NB); out = []
    for i in range(0, len(starts), 64):
        x = np.stack([xin(sig[:, s * 25: s * 25 + SEG * FS]) for s in starts[i:i + 64]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(torch.from_numpy(x).to(dev))
        out.append(torch.sigmoid(z.float()).cpu().numpy())
    return np.concatenate(out).reshape(-1, 7), starts


def run_dir(cfg, arch, fold): return H / "runs" / f"{cfg}{'' if arch == 'main' else '_' + arch}_fold{fold}_run1"


def load_model(cfg, arch, fold):
    m = build(arch); m.load_state_dict(torch.load(run_dir(cfg, arch, fold) / "model.pt", map_location=dev, weights_only=True))
    return m.eval()


# ------------------------------------------------------------------ check: reproduce saved TUAR test predictions (fold 1)
S1 = PS.splits(1)
with h5py.File(H / "cache" / "tuar.h5", "r") as f:
    k_chk = next(k for k in f.keys() if S1[k][2] == "test" and min(f[k]["lab"].shape[1], f[k]["sig"].shape[1] // 25) >= NB)
    sig_chk = f[k_chk]["sig"][:]
for arch in ARCHS:
    for cfg in (JOINT, TONLY):
        if not run_dir(cfg, arch, 1).exists(): continue
        P, _ = predict(load_model(cfg, arch, 1), sig_chk)
        ref = np.load(run_dir(cfg, arch, 1) / "test_tuar.npz")["P"][: len(P)].astype(np.float32)
        d = np.abs(P - ref).max()
        print(f"check {cfg} {arch} fold 1 ({k_chk}, {len(P)} units): max |dP| = {d:.4f}", flush=True)
        assert d < 0.02, "saved TUAR predictions not reproduced"

# ------------------------------------------------------------------ vEpiSet units, energy features, events
with h5py.File(H / "cache" / "vepi.h5", "r") as f:
    RECS = sorted(f.keys()); SIG = {k: f[k]["sig"][:] for k in RECS}
    EVT = {k: [(float(t), x.decode().replace(" ", "").lower()) for t, x in f[k]["events"][:]] for k in RECS}
    HAS = {k: bool(f[k].attrs["has_ied"]) for k in RECS}
print(f"vEpiSet: {len(RECS)} recordings, {sum(HAS.values())} with IED marks | {time.time() - t0:.0f} s", flush=True)
UF = H / "cache" / "vepi_units.npz"
if UF.exists():
    U = dict(np.load(UF))
else:
    rec_i, der, sec, hf, mx = [], [], [], [], []
    for i, k in enumerate(RECS):
        n10 = SIG[k].shape[1] // 25; starts = np.arange(0, n10 - NB + 1, NB)
        s_, d_, j_ = np.meshgrid(starts, np.arange(20), np.arange(SEG), indexing="ij")
        rec_i.append(np.full(s_.size, i, np.int16)); der.append(d_.ravel().astype(np.int8)); sec.append((s_ // LR + j_).ravel().astype(np.int32))
        seg = np.stack([SIG[k][:, s * 25: s * 25 + SEG * FS].reshape(20, SEG, FS) for s in starts]).astype(np.float32).reshape(-1, FS)
        F = K.unit_features(seg); hf.append(F["hf"].astype(np.float32)); mx.append(F["maxabs"].astype(np.float32))
    U = dict(rec=np.concatenate(rec_i), der=np.concatenate(der), sec=np.concatenate(sec), hf=np.concatenate(hf), maxabs=np.concatenate(mx))
    np.savez_compressed(UF, **U)
N = len(U["rec"]); print(f"units: {N:,} | {time.time() - t0:.0f} s", flush=True)

DER = [d for d in ["FP1-F7", "F7-T3", "T3-T5", "T5-O1", "FP2-F8", "F8-T4", "T4-T6", "T6-O2", "A1-T3", "T3-C3", "C3-CZ",
                   "CZ-C4", "C4-T4", "T4-A2", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2"]
       if "A1" not in d and "A2" not in d]
REGION_EL = {"frontal": {"FP1", "FP2", "F3", "F4", "F7", "F8"}, "temporal": {"F7", "F8", "T3", "T4", "T5", "T6"},
             "centro-parietal": {"C3", "C4", "CZ", "P3", "P4"}, "occipital": {"O1", "O2"}}
REGION_D = {r: np.array([i for i, d in enumerate(DER) if set(d.split("-")) & el]) for r, el in REGION_EL.items()}
REGION_D["generalized"] = np.arange(20)
EP = pd.read_csv(H / "cache" / "vepi_epochs.csv")

ev_rows, nmark, nskip = [], 0, []
for i, k in enumerate(RECS):
    if not HAS[k]: continue
    ep = EP[EP.rec == k]; ep_t = (ep.start.values / 500.0); nsec = int(U["sec"][U["rec"] == i].max()) + 1
    secs, iso = {}, set()
    marks = sorted(EVT[k]); open_t = None
    for t, x in marks:
        if not x.startswith("!"): continue
        nmark += 1
        if x == "!start": open_t = t; continue
        if x == "!end":
            if open_t is None: rng_ = [int(t)]
            else: rng_ = list(range(int(open_t), int(t) + 1)); open_t = None
        else: rng_ = [int(t)]; iso.add(int(t))
        for s in rng_:
            inside = np.flatnonzero((ep_t <= s + 0.5) & (s + 0.5 < ep_t + 4.0))
            j = inside[0] if len(inside) else (np.argmin(np.abs(ep_t + 2.0 - (s + 0.5))) if len(ep_t) else None)
            if j is None or abs(ep_t[j] + 2.0 - (s + 0.5)) > 6.0: nskip.append((k, s, x)); continue
            if s >= nsec: nskip.append((k, s, "tail")); continue
            secs.setdefault(s, set()).add(ep.region.values[j])
    if open_t is not None: nskip.append((k, open_t, "!start without !end"))
    for s, regs in secs.items():
        ev_rows.append(dict(rec_i=i, rec=k, sec=s, isolated=s in iso, region="generalized" if "generalized" in regs else "+".join(sorted(regs)),
                            ders=np.unique(np.concatenate([REGION_D[r] for r in regs]))))
EV = pd.DataFrame(ev_rows)
EV.drop(columns="ders").assign(n_units=EV.ders.map(len)).to_csv(H / "results" / "vepiset_events.csv", index=False)
key = (U["rec"].astype(np.int64) * 100000 + U["sec"]) * 32 + U["der"]
pkeys = np.concatenate([(np.int64(r.rec_i) * 100000 + r.sec) * 32 + r.ders for r in EV.itertuples()])
pev = np.concatenate([np.full(len(r.ders), j) for j, r in enumerate(EV.itertuples())])
order = np.argsort(key); pos = order[np.searchsorted(key, pkeys, sorter=order)]
assert np.all(key[pos] == pkeys)
PATH_IDX, PATH_EV = pos, pev                                                    # pathological units and their event
NORMAL = np.isin(U["rec"], [i for i, k in enumerate(RECS) if not HAS[k]])
PAT_OF_EV = EV.rec.values
cnt = (f"IED marks: {nmark}; events (recording-seconds): {len(EV)} in {EV.rec.nunique()} recordings; "
       f"pathological units: {len(PATH_IDX):,}; marks/seconds not placed: {len(nskip)}\n"
       f"events with an isolated mark: {EV.isolated.mean():.3f}\n"
       f"events per region: {EV.region.value_counts().to_dict()}\n"
       f"units in the {int((~pd.Series(HAS)).sum())} recordings without IED: {NORMAL.sum():,}\n"
       f"not placed (first 20): {nskip[:20]}\n")
(H / "results" / "vepiset_events.txt").write_text(cnt, encoding="utf-8"); print(cnt, flush=True)

# ------------------------------------------------------------------ scores per model
def tuar_val_threshold(run, w):
    zv = np.load(run / "val_tuar.npz"); cov = zv["cov"].astype(np.float32); Uu = zv["union"]
    art = np.any(np.stack([cov[:, B[c]] >= 0.5 for c in FAM], 1), 1)
    sv = zv[w].astype(np.float64) if isinstance(w, str) else zv["P"][:, 5].astype(np.float32) * (1 - zv["P"][:, 6].astype(np.float32)) ** w
    return float(np.quantile(sv[art], 0.2))


def vepi_scores(cfg, arch, fold, w):
    d = run_dir(cfg, arch, fold); fz = d / "test_vepi.npz"
    if not fz.exists() or not A.skip_predict:
        m = load_model(cfg, arch, fold); P = np.concatenate([predict(m, SIG[k])[0] for k in RECS]).astype(np.float16)
        assert len(P) == N; np.savez_compressed(fz, P=P); del m; torch.cuda.empty_cache()
    P = np.load(fz)["P"].astype(np.float32)
    return P[:, 5] * (1 - P[:, 6]) ** w


def outcomes(s, thr):
    rej = s >= thr; pr = rej[PATH_IDX]
    lost = np.ones(len(EV), bool); touched = np.zeros(len(EV), bool)
    np.logical_and.at(lost, PATH_EV, pr); np.logical_or.at(touched, PATH_EV, pr)
    return rej, pr, lost, touched


rows, per, reg_rows = [], {}, []
for fold in FOLDS:
    models = {}
    for arch in ARCHS:
        w = W.query("arch == @arch and cfg == @JOINT and fold == @fold and score == 'pathology-aware'").w
        if len(w) and run_dir(JOINT, arch, fold).exists(): models[(arch, "joint")] = (JOINT, float(w.iloc[0]))
        if run_dir(TONLY, arch, fold).exists(): models[(arch, "TUAR-only")] = (TONLY, 0.0)
    S, THR = {}, {}
    for (arch, mdl), (cfg, w) in models.items():
        S[(arch, mdl)] = vepi_scores(cfg, arch, fold, w); THR[(arch, mdl, "val")] = tuar_val_threshold(run_dir(cfg, arch, fold), w)
        print(f"fold {fold} {arch:9s} {mdl:9s} w={w:<5} scored | {time.time() - t0:.0f} s", flush=True)
    for e in ("hf", "maxabs"):
        S[("energy", e)] = U[e].astype(np.float64); THR[("energy", e, "val")] = tuar_val_threshold(run_dir(JOINT, "main", fold), e)
    for arch in ARCHS:                                                         # matched rejection volume on IED-free EEG
        if (arch, "joint") in S and (arch, "TUAR-only") in S:
            THR[(arch, "TUAR-only", "matched")] = THR[(arch, "TUAR-only", "val")]
            q = (S[(arch, "TUAR-only")][NORMAL] >= THR[(arch, "TUAR-only", "val")]).mean()
            THR[(arch, "joint", "matched")] = float(np.quantile(S[(arch, "joint")][NORMAL], 1 - q))
    for (arch, mdl, tn), thr in THR.items():
        rej, pr, lost, touched = outcomes(S[(arch, mdl)], thr)
        r = dict(arch=arch, model=mdl, fold=fold, threshold=tn, thr=thr, rej_normal=rej[NORMAL].mean(),
                 rej_units=pr.mean(), complete=lost.mean(), any_channel=touched.mean())
        rows.append(r)
        pu = PAT_OF_EV[PATH_EV]
        for m_, (p, v) in dict(rej_units=(pu, pr), complete=(PAT_OF_EV, lost), any_channel=(PAT_OF_EV, touched)).items():
            per.setdefault((tn, (arch, mdl), m_), {})[fold] = (np.asarray(p), v.astype(float))
        if tn == "val":
            for rg, g in EV.groupby(EV.region.where(EV.region == "generalized", "focal")):
                reg_rows.append(dict(arch=arch, model=mdl, fold=fold, region=rg, n_events=len(g),
                                     complete=lost[g.index].mean(), any_channel=touched[g.index].mean()))
R = pd.DataFrame(rows); R.to_csv(H / "results" / "vepiset_per_fold.csv", index=False)
pd.DataFrame(reg_rows).groupby(["arch", "model", "region"]).mean(numeric_only=True).drop(columns="fold").reset_index() \
    .to_csv(H / "results" / "vepiset_per_region.csv", index=False)

# ------------------------------------------------------------------ bootstrap (design of script 14)
rng = np.random.default_rng(42)
ALLP = np.array(sorted(EV.rec.unique()))
C = np.stack([np.bincount(rng.integers(0, len(ALLP), len(ALLP)), minlength=len(ALLP)) for _ in range(NBOOT)])


def boot(key):
    pt, bs = [], []
    for f, (p, v) in per[key].items():
        idx = np.searchsorted(ALLP, p)
        sm = np.bincount(idx, weights=v, minlength=len(ALLP)); n = np.bincount(idx, minlength=len(ALLP)).astype(float)
        pt.append(v.mean()); num, den = C @ sm, C @ n
        bs.append(np.where(den > 0, num / np.maximum(den, 1), np.nan))
    return float(np.mean(pt)), np.nanmean(np.stack(bs), 0)


def holm(p):
    o = np.argsort(p); out = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); out[j] = run
    return out


out, DIST = [], {}
for (tn, mk, m_) in sorted(per, key=str):
    v, bs = boot((tn, mk, m_)); DIST[(tn, mk, m_)] = bs
    rn = R[(R.threshold == tn) & (R.arch == mk[0]) & (R.model == mk[1])].rej_normal.mean()
    out.append(dict(threshold=tn, metric=m_, arch=mk[0], model=mk[1], value=v, ci_lo=np.nanquantile(bs, 0.025),
                    ci_hi=np.nanquantile(bs, 0.975), rej_normal=rn, folds=len(per[(tn, mk, m_)])))
for tn in ("val", "matched"):
    for m_ in ("rej_units", "complete", "any_channel"):
        for arch in ARCHS:
            j, t_ = (tn, (arch, "joint"), m_), (tn, (arch, "TUAR-only"), m_)
            if j not in DIST or t_ not in DIST: continue
            d = DIST[j] - DIST[t_]; d = d[np.isfinite(d)]
            out.append(dict(threshold=tn, metric=m_, arch=arch, model="DIFF joint - TUAR-only",
                            value=boot(j)[0] - boot(t_)[0], ci_lo=np.quantile(d, 0.025), ci_hi=np.quantile(d, 0.975),
                            p_boot=min(1.0, max(1 / NBOOT, 2 * min((d <= 0).mean(), (d >= 0).mean())))))
O = pd.DataFrame(out); O["p_holm"] = np.nan
for _, g in O[O.model.str.startswith("DIFF")].groupby(["threshold", "metric"]): O.loc[g.index, "p_holm"] = holm(g.p_boot.values)
O.to_csv(H / "results" / "vepiset_external.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
txt = cnt + "\n" + O.round(4).to_string(index=False)
(H / "results" / "vepiset_external.txt").write_text(txt, encoding="utf-8"); print(txt)
print(f"done | {time.time() - t0:.0f} s")
