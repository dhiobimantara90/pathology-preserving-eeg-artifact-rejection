"""
27_peh2022_train.py -- Published artifact detector as comparator: re-implementation of the channel-level CNN-transformer of
Peh, Yao and Dauwels (EMBC 2022, doi 10.1109/EMBC48229.2022.9871916), trained on TUAR only, on the SAME patient splits
and evaluated on the SAME units as every other detector (partition.py; order of runs/*/test_<ds>.npz, checked).

FROM PEH ET AL.    single-channel windows of L = 1, 3 or 5 s at 128 Hz, 1-Hz high-pass (4th order); 0.5-s local segments
                   with 25 % overlap; CNN 8-16-32-64-128 filters of size 3, ReLU, max-pooling 2; transformer encoder with
                   8 heads and 1024 hidden units; refined features concatenated -> FC 100 -> dropout 0.5 -> FC 2;
                   one binary detector per artifact type (type vs background); belief matching loss; Adam 1e-4; batch 1000.
NOT STATED THERE   (choices made here) one encoder layer, dropout 0.1, learned position embedding; lambda = 0.01 and
                   prior 1 (official code of Joo et al. 2020); asinh(x / 10 uV) input as for the other networks;
                   class balance by equal sampling (Peh et al.: class weights); gradient clipping 1.0; notch filter taken
                   from the cache (02_build_cache.py); early stopping on validation AUROC (patience 5).
UNIT               the window is centred on the evaluated second (one derivation x one second).
L PER TYPE         chosen on the TUAR validation patients (Peh et al. report a different best L per type).
ANY ARTIFACT       Peh et al. join the five detectors with CatBoost on multi-channel segments, which gives no channel-level
                   output. Here: logistic regression on the five channel-level logits, fitted on the TUAR validation
                   patients ("peh"); the maximum of the five probabilities is reported as a check ("peh_max").
PATHOLOGY          TUAR seconds with seizures are left out of training, as for the TUAR-only models (path-none).
OUT                runs_peh/fold<f>_run<r>/ {<TYPE>_L<L>.pt, test_<ds>.npz, val.csv, log.txt}, results/peh_fold<f>_run<r>.csv
NEEDS              steps 2, 4 (tuar_path-none and joint CNN, run 1 of the fold), and 6 to 8 (results/architectures_per_fold.csv)
RUN                python 27_peh2022_train.py --fold 1        (--smoke = short check)
"""
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd, h5py, torch, torch.nn as nn
from scipy.signal import butter, sosfiltfilt, resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import common as K, partition as PS

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=1); ap.add_argument("--run", type=int, default=1)
ap.add_argument("--L", default="1,3,5"); ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--steps", type=int, default=500); ap.add_argument("--patience", type=int, default=5)
ap.add_argument("--coeff", type=float, default=0.01); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
H = Path(__file__).resolve().parent; dev = torch.device("cuda"); SEED = 42
OUT = H / "runs_peh" / (f"fold{a.fold}_run{a.run}" + ("_SMOKE" if a.smoke else "")); OUT.mkdir(parents=True, exist_ok=True)
json.dump(vars(a), open(OUT / "config.json", "w"), indent=1); logf = open(OUT / "log.txt", "a", encoding="utf-8")
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]; LS = [int(v) for v in a.L.split(",")]
FS, F2, LR, SEG, NB, PAD = 250, 128, 10, 10, 100, 256          # PAD: 2 s on each side for the 5-s window
REF = f"tuar_path-none_cnn_fold{a.fold}_run1"                    # existing run that holds the units and labels
if a.smoke: a.epochs, a.steps = 2, 30


def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x); print(s, flush=True); logf.write(s + "\n"); logf.flush()


# ================================================================================================ data
SPLIT = PS.splits(a.fold); SOS = butter(4, 1.0, "highpass", fs=F2, output="sos")


def grid(ds, lab, nsig):
    """(derivation, start bin) of every unit of one recording, in the order of runs/*/test_<ds>.npz."""
    n10 = min(lab.shape[1], nsig // (FS // LR)); D, T = [], []
    if n10 < NB: return np.zeros(0, int), np.zeros(0, int)
    if ds != "tuev":
        s_, d_, j_ = np.meshgrid(np.arange(0, n10 - NB + 1, NB), np.arange(20), np.arange(SEG), indexing="ij")
        return d_.ravel(), (s_ + j_ * LR).ravel()
    ann = lab[:, :n10] != 0; z = np.zeros((20, 1), bool)
    st, en = ann & ~np.concatenate([z, ann[:, :-1]], 1), ann & ~np.concatenate([ann[:, 1:], z], 1)
    ok = np.zeros((20, n10 + NB), bool)
    for d in range(20):
        for s0, e0 in zip(np.flatnonzero(st[d]), np.flatnonzero(en[d])): ok[d, np.arange(s0, e0 - LR + 2, LR)] = True
    for o in np.unique(np.flatnonzero(st.any(0)) % LR):
        starts = np.arange(o, n10 - NB + 1, NB)
        if len(starts) == 0: continue
        s_, d_, j_ = np.meshgrid(starts, np.arange(20), np.arange(SEG), indexing="ij"); t = s_ + j_ * LR
        keep = ok[d_, t]; D.append(d_[keep]); T.append(t[keep])
    return (np.concatenate(D), np.concatenate(T)) if D else (np.zeros(0, int), np.zeros(0, int))


def load(ds, split, limit=0):
    """signals (one flat float16 vector on the GPU) and units of one split."""
    X, pos, cov, uni, rec, tb, pat = [], [], [], [], [], [], []; off = 0
    with h5py.File(H / "cache" / f"{ds}.h5", "r") as f:
        keys = [k for k in f.keys() if SPLIT[k][2] == split]
        for k in keys[: limit or None]:
            lab, sig = f[k]["lab"][:], f[k]["sig"][:].astype(np.float32); d, t = grid(ds, lab, sig.shape[1])
            if len(d) == 0: continue
            x = sosfiltfilt(SOS, resample_poly(sig, 64, 125, axis=1), axis=1)
            x = np.pad(np.arcsinh(x / 10.0), ((0, 0), (PAD, PAD)), mode="reflect").astype(np.float16)
            lb = lab[d[:, None], t[:, None] + np.arange(LR)]
            X.append(x.ravel()); pos.append(off + d * x.shape[1] + PAD + np.round(t * F2 / LR).astype(np.int64)); off += x.size
            cov.append(np.stack([((lb >> j) & 1).mean(-1) for j in range(15)], -1).astype(np.float16))
            uni.append(np.bitwise_or.reduce(lb, -1)); rec += [k] * len(d); tb.append(t); pat += [SPLIT[k][1]] * len(d)
    return dict(x=torch.from_numpy(np.concatenate(X)).to(dev), pos=torch.from_numpy(np.concatenate(pos)).to(dev),
                cov=np.concatenate(cov), union=np.concatenate(uni), rec=np.array(rec), t=np.concatenate(tb), patient=np.array(pat))


def windows(D, idx, L):
    p = D["pos"][idx] - (L - 1) * F2 // 2
    return D["x"][p[:, None] + torch.arange(L * F2, device=dev)].float()


# ================================================================================================ model + loss
class Peh(nn.Module):
    def __init__(s, L, w=64, hop=48):
        super().__init__(); s.w, s.hop = w, hop; n = (L * F2 - w) // hop + 1; c = [1, 8, 16, 32, 64, 128]
        s.cnn = nn.Sequential(*[m for i in range(5) for m in (nn.Conv2d(c[i], c[i + 1], (1, 3), padding=(0, 1)), nn.ReLU(), nn.MaxPool2d((1, 2)))])
        d = 128 * (w // 32); s.posemb = nn.Parameter(torch.randn(n, d) * 0.02)
        s.enc = nn.TransformerEncoderLayer(d, 8, 1024, 0.1, batch_first=True)
        s.fc = nn.Sequential(nn.Linear(n * d, 100), nn.ReLU(), nn.Dropout(0.5), nn.Linear(100, 2))

    def forward(s, x):                                                          # (N, L * 128)
        u = x.unfold(1, s.w, s.hop)[:, None]                                    # (N, 1, n, w): the same 1-D convolution per
        h = s.cnn(u).permute(0, 2, 1, 3).flatten(2)                             # local segment, as Conv2d (twice as fast)
        return s.fc(s.enc(h + s.posemb).flatten(1))


def bm_loss(z, y, lam):
    """belief matching loss (Joo et al. 2020, official loss.py), prior 1; logits clamped at +-10 against overflow."""
    al = torch.exp(z.float().clamp(-10, 10)); a0 = al.sum(-1); dg0 = torch.digamma(a0)
    ll = torch.digamma(al.gather(-1, y[:, None])[:, 0]) - dg0
    kl = torch.lgamma(a0) - torch.lgamma(al).sum(-1) + ((al - 1) * (torch.digamma(al) - dg0[:, None])).sum(-1)
    return (lam * kl - ll).mean()


@torch.no_grad()
def logit(m, D, idx, L, bs=8192):
    """log odds of the artifact class (posterior mean = softmax of the logits)."""
    m.eval(); out = []
    for i in range(0, len(idx), bs):
        z = m(windows(D, idx[i:i + bs], L)); out.append((z[:, 1] - z[:, 0]).float().cpu())
    return torch.cat(out).numpy()


def auc(s, p, n): return roc_auc_score(np.r_[np.ones(p.sum()), np.zeros(n.sum())], np.r_[s[p], s[n]]) if p.any() and n.any() else np.nan
def is_clean(D): return (D["union"] & (K.ANY_ART | K.ANY_PATH)) == 0


def train_one(c, L, TR, VA):
    f = OUT / f"{c}_L{L}.pt"; m = Peh(L).to(dev)
    if f.exists() and not a.smoke:
        ck = torch.load(f, map_location=dev, weights_only=True)
        if ck["done"]: m.load_state_dict(ck["model"]); return m, ck["auc"]
    torch.manual_seed(SEED + 1000 * a.run + 10 * FAM.index(c) + L); m = Peh(L).to(dev)
    nop = (TR["union"] & K.ANY_PATH) == 0
    P = torch.from_numpy(np.flatnonzero((TR["cov"][:, B[c]] >= 0.5) & nop)).to(dev); N = torch.from_numpy(np.flatnonzero(is_clean(TR))).to(dev)
    vp = np.flatnonzero((VA["cov"][:, B[c]] >= 0.5) & ((VA["union"] & K.ANY_PATH) == 0)); vn = np.flatnonzero(is_clean(VA))
    r = np.random.default_rng(SEED); cap = lambda v, n: v if len(v) <= n else r.choice(v, n, replace=False)
    vp, vn = cap(vp, 50000), cap(vn, 100000); vi = torch.from_numpy(np.r_[vp, vn]).to(dev); vy = np.r_[np.ones(len(vp), bool), np.zeros(len(vn), bool)]
    if len(P) == 0: log(f"  {c} L={L}: no training units, detector skipped"); return None, np.nan
    opt = torch.optim.Adam(m.parameters(), 1e-4, fused=True); best, wait, t0 = -1.0, 0, time.time(); y = torch.cat([torch.ones(500), torch.zeros(500)]).long().to(dev)
    epochs = a.epochs if len(vp) >= 20 else min(a.epochs, 10)                    # too few validation units: fixed length
    for ep in range(1, epochs + 1):
        m.train(); tot = 0.0
        for _ in range(a.steps):
            i = torch.cat([P[torch.randint(len(P), (500,), device=dev)], N[torch.randint(len(N), (500,), device=dev)]])
            with torch.autocast("cuda", dtype=torch.bfloat16): z = m(windows(TR, i, L))
            loss = bm_loss(z, y, a.coeff); opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); tot += loss.detach()
        v = auc(logit(m, VA, vi, L), vy, ~vy) if len(vp) >= 20 else np.nan
        if np.isnan(v) or v > best:
            best = v if not np.isnan(v) else best; wait = 0; torch.save(dict(model=m.state_dict(), auc=float(v), done=False), f)
        else: wait += 1
        if wait >= a.patience: break
    ck = torch.load(f, map_location=dev, weights_only=True); ck["done"] = True; torch.save(ck, f); m.load_state_dict(ck["model"])
    log(f"  {c} L={L}: {len(P):,} training units | loss {float(tot) / a.steps:.3f} | {ep} epochs | val AUROC {ck['auc']:.4f} | {time.time() - t0:.0f}s")
    return m, ck["auc"]


# ================================================================================================ evaluation
def sets(ds, D):
    cov, u = D["cov"].astype(np.float32), D["union"]; has = lambda n: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in n], 1), 1)
    if ds == "tuar": return has(FAM), is_clean(D), has(["SEIZ"]) & ((u & K.ANY_ART) == 0)
    if ds == "tuev": return (has(["EYEM", "ARTF"]) & ((u & K.ANY_PATH) == 0), has(["BCKG"]) & is_clean(D),
                             has(["SPSW", "GPED", "PLED"]) & ((u & K.ANY_ART) == 0))
    return has(["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"]), has(["BCKG"]) & ((u & K.ANY_ART) == 0), np.zeros(len(u), bool)


def row(ds, name, s, D):
    art, clean, path = sets(ds, D); rej = s >= np.quantile(s[art], 0.2)
    r = dict(dataset=ds, model=name, auc_art_clean=auc(s, art, clean), auc_art_path=auc(s, art, path),
             clean_rejected=rej[clean].mean(), path_rejected=rej[path].mean() if path.any() else np.nan)
    if ds == "tuev" and path.any():
        g = pd.DataFrame(dict(rec=D["rec"][path], t=D["t"][path], rej=rej[path])).groupby(["rec", "t"]).rej
        r.update(events=g.ngroups, ev_all_channels=g.all().mean(), ev_any_channel=g.any().mean())
    return r


t00 = time.time(); lim = lambda n: n if a.smoke else 0
TR, VA = load("tuar", "train", lim(12)), load("tuar", "val", lim(4))
log(f"fold {a.fold}: train {len(TR['t']):,} units / {len(set(TR['patient']))} patients | val {len(VA['t']):,} / {len(set(VA['patient']))} | {time.time() - t00:.0f}s"
    f" | parameters " + ", ".join(f"L={L}: {sum(p.numel() for p in Peh(L).parameters()):,}" for L in LS))
DET, V = {}, []
for c in FAM:
    cand = [(L, *train_one(c, L, TR, VA)) for L in LS]; cand = [q for q in cand if q[1] is not None]
    V += [dict(type=c, L=L, val_auc=v) for L, _, v in cand]
    if cand: DET[c] = max(cand, key=lambda q: (-1 if np.isnan(q[2]) else q[2], q[0]))[:2]   # no AUROC: longest window
pd.DataFrame(V).to_csv(OUT / "val.csv", index=False); log("window per type:", {c: L for c, (L, _) in DET.items()})
del TR["x"]; torch.cuda.empty_cache()
scores = lambda D: np.stack([logit(m, D, torch.arange(len(D["t"]), device=dev), L) for L, m in DET.values()], 1)
Zv = scores(VA); art, clean, _ = sets("tuar", VA); art &= (VA["union"] & K.ANY_PATH) == 0; q = art | clean
CLF = LogisticRegression(class_weight="balanced", max_iter=1000).fit(np.clip(Zv[q], -20, 20), art[q])
log("combination weights:", dict(zip(DET, CLF.coef_[0].round(3))))

R = []; W = pd.read_csv(H / "results" / "architectures_per_fold.csv")
for ds in ["tuar", "tuev", "pm"]:
    D = load(ds, "test", lim(3)); n = len(D["t"]); z = np.load(H / "runs" / REF / f"test_{ds}.npz"); u = z["union"]
    assert (a.smoke or len(u) == n) and np.array_equal(u[:n], D["union"]), f"{ds}: units differ from {REF}"
    assert np.array_equal(z["patient"][:n].astype(str), D["patient"].astype(str)), f"{ds}: patients differ"
    log(f"test {ds}: {n:,} units, identical to {REF}")
    Z = scores(D); s = CLF.decision_function(np.clip(Z, -20, 20)); del D["x"]; torch.cuda.empty_cache()
    np.savez_compressed(OUT / f"test_{ds}.npz", Z=Z.astype(np.float32), s=s.astype(np.float32), types=list(DET), cov=D["cov"],
                        union=D["union"], patient=D["patient"], hf=z["hf"][:n], maxabs=z["maxabs"][:n])
    if not sets(ds, D)[0].any(): log(f"  {ds}: no artifact units in this subset"); continue
    R += [row(ds, "peh", s, D), row(ds, "peh_max", Z.max(1), D), row(ds, "energy_hf", z["hf"][:n].astype(float), D)]
    for lbl, cfg, score in [("cnn_TUAR-only", "tuar_path-none", "plain"), ("cnn_joint", "tuar+tuev+pm_path-neg", "pathology-aware")]:
        P = np.load(H / "runs" / f"{cfg}_cnn_fold{a.fold}_run1" / f"test_{ds}.npz")["P"][:n].astype(np.float32)
        w = 0.0 if score == "plain" else float(W.query("arch=='cnn' and cfg==@cfg and fold==@a.fold and dataset==@ds and score==@score").w.iloc[0])
        R.append(row(ds, lbl, P[:, 5] * (1 - P[:, 6]) ** w, D))
R = pd.DataFrame(R); (H / "results").mkdir(exist_ok=True)
R.to_csv(OUT / "summary.csv" if a.smoke else H / "results" / f"peh_fold{a.fold}_run{a.run}.csv", index=False)
pd.set_option("display.width", 200); log("\n" + R.round(4).to_string(index=False)); log(f"done in {(time.time() - t00) / 60:.1f} min")
