"""
04_train_detector.py -- Channel-level artifact detector trained on one or more of TUAR, TUEV and PhysioMotion, with
partial (set-valued) labels and pathology as an explicit negative. New pipeline (cache of 02_build_cache.py).

INPUT    10-s segments, 20 TCP derivations, 250 Hz, microvolts -> asinh(x / 10 uV) (amplitude kept, outliers compressed)
MODEL    per-derivation 1-D CNN (shared weights; stride 250 -> one frame per second), dilated temporal convs over the
         10 frames, one Transformer layer across the 20 derivations per frame (learned derivation embedding),
         7 logits per derivation and second: EYEM CHEW MUSC ELEC SHIV | ANY artifact | PATH (pathology)
TARGETS  per derivation-second, from the 10-Hz label bitmask (common bits); 'covers' = >= 50 % of the second.
         ANY   1 if any artifact covers; 0 if no artifact bit in the second (TUAR: exhaustive annotation;
               TUEV: only annotated seconds; PhysioMotion: only baseline seconds, un-annotated task time is masked)
         FAM   1 if the family covers; 0 if the second is clean, or annotated with other known families only;
               TUEV ARTF -> CHEW/MUSC/ELEC/SHIV masked + partial target "at least one of them" (marginal loss,
               Shi et al. 2021); PhysioMotion tongue/swallow/head movement -> families masked (ANY = 1);
         PhysioMotion ELEC/SHIV masked in artifact units, 0 in clean units (no such labels).
         PATH  --path neg: 1 if SPSW/GPED/PLED (TUEV) or seizure (TUAR, recordings with a _seiz file) covers;
               0 in annotated non-pathological seconds and in PhysioMotion (healthy); else masked.
               --path none: PATH masked and every second containing pathology is masked for ANY/FAM (no exposure).
LOSS     focal BCE (gamma 2) on ANY, FAM, PATH + partial-label term -log(1 - prod_{c in S}(1 - p_c)).
SPLITS   TUAR: 5 patient folds (seed 42; rarest content first: SHIV, seizure, CHEW), validation = 15 % of training
         patients; TUEV: official train (minus 3 TUAR-overlap patients) -> 85 % train / 15 % validation patients,
         official eval = test; PhysioMotion: 30 subjects -> 17 train / 3 validation / 10 test (seed 42).
         Splits do NOT depend on --run (runs differ only in initialisation and sampling).
SAMPLER  per dataset: equal probability per segment group (rarest content: SHIV, CHEW, PATH, ELEC, EYEM, MUSC, OTHER,
         CLEAN); dataset shares: TUAR 0.5, the rest split equally.
SELECT   early stopping on the mean validation AUROC (ANY, artifact vs clean) over the training datasets (patience 5).
TEST     TUAR fold test patients (all seconds), TUEV eval (annotated seconds), PhysioMotion test subjects (all seconds)
         -> per-unit predictions saved (npz) + metrics (03-style) incl. paired energy features of the same units.
RUN      python 04_train_detector.py --train tuar,tuev --path neg --run 1 [--smoke]
"""
import argparse, glob, json, time
from pathlib import Path
import numpy as np, pandas as pd, h5py, torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
import sys; sys.path.insert(0, str(HERE)); sys.path.insert(1, str(ROOT)); import common as K

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="tuar,tuev"); ap.add_argument("--path", choices=["neg", "none"], default="neg")
ap.add_argument("--fold", type=int, default=1); ap.add_argument("--run", type=int, default=1)
ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--steps", type=int, default=1000)
ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--patience", type=int, default=5); ap.add_argument("--smoke", action="store_true")
ap.add_argument("--test-only", action="store_true", help="skip training; evaluate the saved model.pt of this run")
ap.add_argument("--arch", choices=["main", "cnn", "eegnet", "shallow", "conformer"], default="main",
                help="main = per-channel CNN + dilated temporal conv + cross-channel transformer; cnn = same without the "
                     "cross-channel transformer (ablation); eegnet = EEGNet-8,2 (Lawhern 2018) with a per-channel head; "
                     "shallow = ShallowConvNet (Schirrmeister et al. 2017) and conformer = EEG Conformer (Song et al. 2023), "
                     "both with a per-channel head")
a = ap.parse_args()
TRAIN = a.train.split(","); SEED = 42; dev = torch.device("cuda")
name = f"{'+'.join(TRAIN)}_path-{a.path}{'' if a.arch == 'main' else '_' + a.arch}_fold{a.fold}_run{a.run}"
OUT = HERE / "runs" / (name + ("_SMOKE" if a.smoke else "")); OUT.mkdir(parents=True, exist_ok=True)
logf = open(OUT / "log.txt", "a", encoding="utf-8")
def log(*x):
    s = time.strftime("%H:%M:%S ") + " ".join(str(v) for v in x); print(s, flush=True); logf.write(s + "\n"); logf.flush()
json.dump(vars(a), open(OUT / "config.json", "w"), indent=1)
torch.manual_seed(SEED + 1000 * a.run); rng = np.random.default_rng(SEED + 1000 * a.run)
FS, LR, SEG, NB = 250, 10, 10, 100                      # Hz, label Hz, segment seconds, label bins per segment
B = K.BIT; FAM = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV"]
ART_MASK = K.ANY_ART; PATH_MASK = K.ANY_PATH; OTHER_PM = (1 << B["TONGUE"]) | (1 << B["SWALLOW"]) | (1 << B["HEADM"])
t_start = time.time()

# ================================================================================================ data + splits
seiz_recs = {Path(f).stem.replace("_seiz", "") for f in glob.glob(str(ROOT / "edf" / "**" / "*_seiz.csv"), recursive=True)}


def load(ds, limit=0):
    D = {}
    with h5py.File(HERE / "cache" / f"{ds}.h5", "r") as H:
        keys = list(H.keys())[: limit or None]
        for k in keys:
            g = H[k]; D[k] = dict(sig=g["sig"][:], lab=g["lab"][:], ds=ds, patient=g.attrs["patient"],
                                  split=g.attrs["split"], has_seiz=(ds == "tuar" and k in seiz_recs))
    return D


def tuar_folds(D):
    pats = sorted({r["patient"] for r in D.values()})
    content = {p: 0 for p in pats}
    for r in D.values():
        u = np.bitwise_or.reduce(r["lab"].reshape(-1))
        c = 3 if u & (1 << B["SHIV"]) else 2 if u & (1 << B["SEIZ"]) else 1 if u & (1 << B["CHEW"]) else 0
        content[r["patient"]] = max(content[r["patient"]], c)
    r0 = np.random.default_rng(SEED); order = list(r0.permutation(pats))
    order.sort(key=lambda p: -content[p])                                     # stable: rarest content first
    fold = {p: i % 5 + 1 for i, p in enumerate(order)}
    train = [p for p in order if fold[p] != a.fold]
    val = set(train[i] for i in range(len(train)) if i % 7 == 3)              # ~15 %, spread over content groups
    return fold, val


SPLIT = {}                                                                       # rec -> train / val / test / unused
DATA = {}
need = set(TRAIN) | {"tuar", "tuev", "pm"}                                      # all three are needed for testing
lim = 6 if a.smoke else 0
for ds in ["tuar", "tuev", "pm"]:
    D = load(ds, lim); DATA.update(D)
    if ds == "tuar":
        fold, val = tuar_folds(D)
        for k, r in D.items(): SPLIT[k] = "test" if fold[r["patient"]] == a.fold else ("val" if r["patient"] in val else "train")
    elif ds == "tuev":
        tp = sorted({r["patient"] for r in D.values() if r["split"] == "train"})
        vp = set(np.random.default_rng(SEED).permutation(tp)[: max(1, int(0.15 * len(tp)))])
        for k, r in D.items():
            SPLIT[k] = "test" if r["split"] == "eval" else "unused" if r["split"] != "train" else ("val" if r["patient"] in vp else "train")
    else:
        subs = sorted({r["patient"] for r in D.values()}); perm = np.random.default_rng(SEED).permutation(subs)
        te, va = set(perm[:10]), set(perm[10:13])
        for k, r in D.items(): SPLIT[k] = "test" if r["patient"] in te else "val" if r["patient"] in va else "train"
    if a.smoke:                                                                  # make every split non-empty
        ks = list(D); SPLIT[ks[0]] = "test"; SPLIT[ks[1]] = "val"
        for k in ks[2:]: SPLIT[k] = "train"
log(f"{name}: loaded {len(DATA)} recordings in {time.time()-t_start:.0f}s; split counts",
    pd.Series({k: f"{DATA[k]['ds']}/{v}" for k, v in SPLIT.items()}).value_counts().to_dict())

# ================================================================================================ targets


def targets(lab, ds, has_seiz):
    """lab (20, 100) uint16 -> any (20,10), fam (20,10,5), path (20,10), pset (20,10) bitmask; NaN = masked."""
    lb = lab.reshape(20, SEG, LR)
    covb = lambda m: ((lb & m) != 0).mean(-1)
    anyb = lambda m: ((lb & m) != 0).any(-1)
    art_c, art_a = covb(ART_MASK), anyb(ART_MASK); path_a = anyb(PATH_MASK); ann = (lb != 0).mean(-1) >= 0.5
    ANY = np.full((20, SEG), np.nan, np.float32); FAMT = np.full((20, SEG, 5), np.nan, np.float32)
    PATH = np.full((20, SEG), np.nan, np.float32); PSET = np.zeros((20, SEG), np.int64)
    if ds == "tuar": clean_ok = np.ones_like(ann)
    elif ds == "tuev": clean_ok = ann
    else: clean_ok = covb(1 << B["BCKG"]) >= 0.5
    ANY[art_c >= 0.5] = 1; ANY[(~art_a) & clean_ok] = 0
    known = ANY == 1
    for j, c in enumerate(FAM):
        fc = covb(1 << B[c])
        FAMT[..., j][ANY == 0] = 0
        FAMT[..., j][known & (fc == 0)] = 0
        FAMT[..., j][fc >= 0.5] = 1
    if ds == "tuev":
        artf = covb(1 << B["ARTF"]) >= 0.5
        for j in (1, 2, 3, 4): FAMT[..., j][artf & (FAMT[..., j] != 1)] = np.nan
        PSET[artf] = 0b11110
    if ds == "pm":
        oth = anyb(OTHER_PM)
        for j in range(5): FAMT[..., j][oth & (FAMT[..., j] != 1)] = np.nan
        FAMT[..., 3] = np.where(ANY == 0, 0, np.nan); FAMT[..., 4] = np.where(ANY == 0, 0, np.nan)
    if a.path == "neg":
        if ds == "tuev":
            PATH[covb(PATH_MASK) >= 0.5] = 1; PATH[ann & ~path_a] = 0
        elif ds == "tuar" and has_seiz:
            PATH[covb(1 << B["SEIZ"]) >= 0.5] = 1; PATH[~anyb(1 << B["SEIZ"])] = 0
        elif ds == "pm":
            PATH[:] = 0
    else:
        ANY[path_a] = np.nan; FAMT[path_a] = np.nan
    return ANY, FAMT, PATH, PSET


# ================================================================================================ segments + sampler
def segments(k):
    r = DATA[k]; n10 = r["lab"].shape[1]; n10 = min(n10, r["sig"].shape[1] // (FS // LR))
    if r["ds"] != "tuev":
        return np.arange(0, n10 - NB + 1, 50)
    ann = (r["lab"] != 0).any(0); b = np.flatnonzero(ann)                    # TUEV: grid of annotated events
    if len(b) == 0: return np.zeros(0, int)
    offs = np.unique(b % LR); st = []
    for o in offs:
        ev = b[b % LR == o]; ev = np.unique(ev - (ev - o) % LR)
        for e in ev:
            for j in range(0, SEG, 3): st.append(e - j * LR)
    st = np.unique(np.array(st)); return st[(st >= 0) & (st + NB <= n10)]


GROUPS = [("SHIV", 1 << B["SHIV"]), ("CHEW", 1 << B["CHEW"]), ("PATH", PATH_MASK), ("ELEC", 1 << B["ELEC"]),
          ("EYEM", 1 << B["EYEM"]), ("MUSC", 1 << B["MUSC"]), ("OTHER", (1 << B["ARTF"]) | OTHER_PM)]


def seg_group(lab):
    u = np.bitwise_or.reduce(lab.reshape(-1))
    for g, m in GROUPS:
        if u & m: return g
    return "CLEAN"


POOL = {}                                                                         # dataset -> (keys, starts, weights)
for ds in TRAIN:
    ks, ss, gs = [], [], []
    for k in [k for k in DATA if DATA[k]["ds"] == ds and SPLIT[k] == "train"]:
        for s in segments(k):
            ks.append(k); ss.append(s); gs.append(seg_group(DATA[k]["lab"][:, s:s + NB]))
    gs = np.array(gs); w = np.zeros(len(gs))
    for g in np.unique(gs): w[gs == g] = 1.0 / (gs == g).sum()
    POOL[ds] = (np.array(ks), np.array(ss), w / w.sum())
    log(f"  train pool {ds}: {len(ks):,} segments, groups", pd.Series(gs).value_counts().to_dict())
SHARE = {ds: (0.5 if ds == "tuar" else 0.5 / max(1, len(TRAIN) - 1)) if "tuar" in TRAIN else 1 / len(TRAIN) for ds in TRAIN}
if len(TRAIN) == 1: SHARE = {TRAIN[0]: 1.0}


def xin(sig): return np.arcsinh(sig.astype(np.float32) / 10.0)


def batch():
    X = np.zeros((a.batch, 20, SEG * FS), np.float32); T = [[], [], [], []]
    dss = rng.choice(list(SHARE), a.batch, p=list(SHARE.values()))
    for i, ds in enumerate(dss):
        ks, ss, w = POOL[ds]; j = rng.choice(len(ks), p=w); k, s = ks[j], ss[j]; r = DATA[k]
        x = xin(r["sig"][:, s * 25: s * 25 + SEG * FS]) * rng.uniform(0.8, 1.25)  # amplitude jitter
        X[i] = x
        for t, v in zip(T, targets(r["lab"][:, s:s + NB], ds, r["has_seiz"])): t.append(v)
    return torch.from_numpy(X), [torch.from_numpy(np.stack(t)) for t in T]


# ================================================================================================ model
class Net(nn.Module):
    def __init__(s, d=128):
        super().__init__()
        def blk(ci, co, k, st): return nn.Sequential(nn.Conv1d(ci, co, k, st, k // 2 if st < k else 0), nn.BatchNorm1d(co), nn.GELU())
        s.enc = nn.Sequential(blk(1, 32, 11, 1), blk(32, 64, 9, 5), blk(64, 64, 9, 1), blk(64, 128, 7, 5),
                              blk(128, 128, 7, 1), nn.Conv1d(128, d, 10, 10), nn.GELU())
        s.tconv = nn.ModuleList([nn.Conv1d(d, d, 3, padding=dl, dilation=dl) for dl in (1, 2)])
        s.tnorm = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        s.chemb = nn.Parameter(torch.zeros(20, d))
        if a.arch == "main": s.xch = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True, norm_first=True)
        s.head = nn.Linear(d, 7)

    def forward(s, x):                                                          # x (B, 20, 2500)
        Bn = x.shape[0]
        h = s.enc(x.reshape(Bn * 20, 1, -1))                                    # (B*20, d, 10)
        for c, n in zip(s.tconv, s.tnorm):
            h = h + Fn.gelu(c(h)); h = n(h.transpose(1, 2)).transpose(1, 2)
        h = h.reshape(Bn, 20, -1, SEG).permute(0, 3, 1, 2)                      # (B, 10, 20, d)
        if a.arch == "main": h = s.xch((h + s.chemb).reshape(Bn * SEG, 20, -1)).reshape(Bn, SEG, 20, -1)
        return s.head(h).permute(0, 2, 1, 3)                                    # (B, 20, 10, 7)


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al. 2018) at 250 Hz: temporal conv (fs/2 kernel) -> depthwise spatial conv over the 20
    derivations -> separable conv; pooling 5 x 50 gives one frame per second; a linear head maps each frame to
    20 derivations x 7 outputs (EEGNet has no per-channel stream, so channel resolution comes only from this head)."""
    def __init__(s, F1=8, D=2, F2=16, p=0.25):
        super().__init__()
        s.b1 = nn.Sequential(nn.Conv2d(1, F1, (1, 125), padding=(0, 62), bias=False), nn.BatchNorm2d(F1),
                             nn.Conv2d(F1, F1 * D, (20, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
                             nn.AvgPool2d((1, 5)), nn.Dropout(p))
        s.b2 = nn.Sequential(nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
                             nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(), nn.AdaptiveAvgPool2d((1, SEG)), nn.Dropout(p))
        s.head = nn.Linear(F2, 20 * 7)

    def forward(s, x):                                                          # x (B, 20, 2500)
        h = s.b2(s.b1(x[:, None])).squeeze(2).transpose(1, 2)                   # (B, 10, F2)
        return s.head(h).reshape(x.shape[0], SEG, 20, 7).permute(0, 2, 1, 3)    # (B, 20, 10, 7)


def focal_bce(z, t, g=2.0):
    m = ~torch.isnan(t)
    if m.sum() == 0: return z.sum() * 0
    z, t = z[m], t[m]; p = torch.sigmoid(z); pt = p * t + (1 - p) * (1 - t)
    return ((1 - pt) ** g * Fn.binary_cross_entropy_with_logits(z, t, reduction="none")).mean()


def partial_loss(zf, pset):
    m = pset > 0
    if m.sum() == 0: return zf.sum() * 0
    bits = torch.stack([(pset[m] >> j) & 1 for j in range(5)], -1).bool()
    log1mp = Fn.logsigmoid(-zf[m])                                              # log(1 - p)
    s = (log1mp * bits).sum(-1)                                                 # log prod(1 - p) over the set
    return -torch.log(-torch.expm1(s.clamp(max=-1e-6))).mean()


class ShallowNet(nn.Module):
    """ShallowConvNet (Schirrmeister et al. 2017) at 250 Hz: temporal conv (40 filters, 25 samples) -> spatial conv over
    the 20 derivations -> batch norm -> square -> mean pooling (75 samples, stride 15) -> log; the pooled sequence is
    averaged into one frame per second and a linear head maps each frame to 20 derivations x 7 outputs (like the
    EEGNet comparator, channel resolution comes only from this head)."""
    def __init__(s, F=40, p=0.5):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv2d(1, F, (1, 25)), nn.Conv2d(F, F, (20, 1), bias=False), nn.BatchNorm2d(F))
        s.pool = nn.AvgPool2d((1, 75), (1, 15)); s.drop = nn.Dropout(p); s.head = nn.Linear(F, 20 * 7)

    def forward(s, x):                                                          # x (B, 20, 2500)
        h = s.conv(x[:, None]).float().pow(2)
        h = torch.log(s.pool(h).clamp(min=1e-6))                                # (B, F, 1, T')
        h = Fn.adaptive_avg_pool2d(h, (1, SEG)).squeeze(2).transpose(1, 2)     # (B, 10, F)
        return s.head(s.drop(h)).reshape(x.shape[0], SEG, 20, 7).permute(0, 2, 1, 3)


class Conformer(nn.Module):
    """EEG Conformer (Song et al. 2023, IEEE TNSRE 31:710-719) at 250 Hz: patch embedding as in the original (temporal
    conv 40 x 25 samples -> spatial conv over the 20 derivations -> batch norm -> ELU -> mean pooling 75 / stride 15 ->
    dropout -> 1x1 projection to 40 dimensions), six transformer encoder layers with ten heads over the token sequence,
    then the tokens are averaged into one frame per second and a linear head maps each frame to 20 derivations x 7
    outputs (channel resolution comes from this head, as for EEGNet and ShallowConvNet)."""
    def __init__(s, emb=40, depth=6, heads=10, p=0.5):
        super().__init__()
        s.patch = nn.Sequential(nn.Conv2d(1, 40, (1, 25)), nn.Conv2d(40, 40, (20, 1)), nn.BatchNorm2d(40), nn.ELU(),
                                nn.AvgPool2d((1, 75), (1, 15)), nn.Dropout(p), nn.Conv2d(40, emb, 1))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(emb, heads, 4 * emb, p, batch_first=True), depth)
        s.head = nn.Linear(emb, 20 * 7)

    def forward(s, x):                                                          # x (B, 20, 2500)
        t = s.patch(x[:, None]).squeeze(2).transpose(1, 2)                      # (B, T', emb)
        t = s.enc(t).transpose(1, 2)                                            # (B, emb, T')
        h = Fn.adaptive_avg_pool1d(t, SEG).transpose(1, 2)                      # (B, 10, emb)
        return s.head(h).reshape(x.shape[0], SEG, 20, 7).permute(0, 2, 1, 3)


model = (EEGNet() if a.arch == "eegnet" else ShallowNet() if a.arch == "shallow"
         else Conformer() if a.arch == "conformer" else Net()).to(dev)
opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
log(f"parameters: {sum(p.numel() for p in model.parameters()):,} | shares {SHARE}")


# ================================================================================================ prediction
@torch.no_grad()
def predict_rec(k, starts):
    """probabilities (len(starts), 20, 10, 7) for segments starting at label bins `starts`."""
    model.eval(); r = DATA[k]; out = []
    for i in range(0, len(starts), 64):
        x = np.stack([xin(r["sig"][:, s * 25: s * 25 + SEG * FS]) for s in starts[i:i + 64]])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(torch.from_numpy(x).to(dev))
        out.append(torch.sigmoid(z.float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 20, SEG, 7), np.float32)


def eval_units(k):
    """all whole seconds (TUAR/PM) or annotated event seconds (TUEV) of recording k -> dict of unit arrays."""
    r = DATA[k]; n10 = min(r["lab"].shape[1], r["sig"].shape[1] // 25)
    empty = dict(P=np.zeros((0, 7), np.float16), union=np.zeros(0, np.uint16), cov=np.zeros((0, 15), np.float16),
                 hf=np.zeros(0, np.float32), maxabs=np.zeros(0, np.float32), lf=np.zeros(0, np.float32), patient=np.array([]))
    if n10 < NB: return empty                                                   # recording shorter than one segment
    if r["ds"] != "tuev":
        starts = np.arange(0, n10 - NB + 1, NB)
        P = predict_rec(k, starts)                                              # (n, 20, 10, 7)
        lab = np.stack([r["lab"][:, s:s + NB].reshape(20, SEG, LR) for s in starts])   # (n, 20, 10, 10)
        sig = np.stack([r["sig"][:, s * 25:s * 25 + SEG * FS].reshape(20, SEG, FS) for s in starts]).astype(np.float32)
        P, lab, sig = P.reshape(-1, 7), lab.reshape(-1, LR), sig.reshape(-1, FS)
    else:
        # grid offsets from event STARTS (first bin of each annotated run per derivation), not from every annotated bin
        ann = r["lab"][:, :n10] != 0
        st = ann & ~np.concatenate([np.zeros((20, 1), bool), ann[:, :-1]], 1)
        en = ann & ~np.concatenate([ann[:, 1:], np.zeros((20, 1), bool)], 1)
        ustart = np.zeros((20, n10 + NB), bool)                                 # valid unit start bins per derivation
        for d in range(20):
            for s0, e0 in zip(np.flatnonzero(st[d]), np.flatnonzero(en[d])):
                ustart[d, np.arange(s0, e0 + 1 - LR + 1, LR)] = True
        Ps, Ls, Ss = [], [], []
        for o in np.unique(np.flatnonzero(st.any(0)) % LR):
            starts = np.arange(o, n10 - NB + 1, NB)
            if len(starts) == 0: continue
            P = predict_rec(k, starts)
            lab = np.stack([r["lab"][:, s:s + NB].reshape(20, SEG, LR) for s in starts])
            sig = np.stack([r["sig"][:, s * 25:s * 25 + SEG * FS].reshape(20, SEG, FS) for s in starts]).astype(np.float32)
            P, lab, sig = P.reshape(-1, 7), lab.reshape(-1, LR), sig.reshape(-1, FS)
            # annotated event seconds only: unit starts at run_start + 10k inside each annotated run of that derivation
            uidx = np.array([[s + j * LR for j in range(SEG)] for s in starts])          # (n, 10) unit start bins
            keep = np.stack([ustart[d][uidx] for d in range(20)], 1).reshape(-1)          # (n, 20, 10) -> flat
            Ps.append(P[keep]); Ls.append(lab[keep]); Ss.append(sig[keep])
        if not Ps: return empty
        P, lab, sig = np.concatenate(Ps), np.concatenate(Ls), np.concatenate(Ss)
    F = K.unit_features(sig)
    return dict(P=P.astype(np.float16), union=np.bitwise_or.reduce(lab, -1),
                cov=np.stack([((lab >> j) & 1).mean(-1) for j in range(15)], -1).astype(np.float16),
                hf=F["hf"].astype(np.float32), maxabs=F["maxabs"].astype(np.float32), lf=F["lf"].astype(np.float32),
                patient=np.array([r["patient"]] * len(P)))


def sets(ds, cov, union):
    has = lambda names: np.any(np.stack([cov[:, B[c]] >= 0.5 for c in names], 1), 1)
    if ds == "tuar":
        art = has(FAM); clean = (union & (ART_MASK | PATH_MASK)) == 0; path = has(["SEIZ"]) & ((union & ART_MASK) == 0)
    elif ds == "tuev":
        art = has(["EYEM", "ARTF"]) & ((union & PATH_MASK) == 0)
        clean = has(["BCKG"]) & ((union & (ART_MASK | PATH_MASK)) == 0)
        path = has(["SPSW", "GPED", "PLED"]) & ((union & ART_MASK) == 0)
    else:
        art = has(["EYEM", "CHEW", "MUSC", "TONGUE", "SWALLOW", "HEADM"])
        clean = has(["BCKG"]) & ((union & ART_MASK) == 0); path = np.zeros(len(cov), bool)
    return art, clean, path


def auc(s, pos, neg):
    if pos.sum() == 0 or neg.sum() == 0: return np.nan
    return roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[s[pos], s[neg]])


def metrics(ds, U, tag):
    art, clean, path = sets(ds, U["cov"].astype(np.float32), U["union"]); rows = []
    for sname, s in [("model ANY", U["P"][:, 5].astype(np.float32)), ("energy hf", U["hf"]), ("energy maxabs", U["maxabs"])]:
        t80 = np.quantile(s[art], 0.2) if art.any() else np.nan
        r = {"set": tag, "dataset": ds, "score": sname, "n_art": int(art.sum()), "n_clean": int(clean.sum()), "n_path": int(path.sum()),
             "AUROC art vs clean": auc(s, art, clean), "AUROC art vs path": auc(s, art, path),
             "FPR clean @sens80": float((s[clean] >= t80).mean()) if clean.any() else np.nan,
             "FPR path @sens80": float((s[path] >= t80).mean()) if path.any() else np.nan}
        if sname == "model ANY":
            cv = U["cov"].astype(np.float32)
            for j, c in enumerate(FAM):
                pc = (cv[:, B[c]] >= 0.5) & art
                if pc.sum() >= 50: r[f"AUROC {c}"] = auc(U["P"][:, j].astype(np.float32), pc, clean)
            pa = U["P"][:, 6].astype(np.float32)
            r["AUROC PATH head path vs rest"] = auc(pa, path, art | clean)
        rows.append(r)
    return rows


VALKEYS = {ds: [k for k in DATA if DATA[k]["ds"] == ds and SPLIT[k] == "val"] for ds in TRAIN}


def validate():
    res = {}
    for ds, ks in VALKEYS.items():
        U = [eval_units(k) for k in ks[: (2 if a.smoke else 60)]]
        U = {f: np.concatenate([u[f] for u in U]) for f in U[0]}
        art, clean, _ = sets(ds, U["cov"].astype(np.float32), U["union"])
        res[ds] = auc(U["P"][:, 5].astype(np.float32), art, clean)
    return res


# ================================================================================================ training
best, wait, best_ep = -1, 0, 0
epochs = 0 if a.test_only else 2 if a.smoke else a.epochs; steps = 5 if a.smoke else a.steps
if a.test_only: log("test only: loading saved model.pt")
for ep in range(1, epochs + 1):
    model.train(); t0 = time.time(); L = []
    for it in range(steps):
        X, (ANY, FAMT, PATH, PSET) = batch()
        X = X.to(dev, non_blocking=True); ANY, FAMT, PATH, PSET = ANY.to(dev), FAMT.to(dev), PATH.to(dev), PSET.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(X)
        z = z.float()
        loss = focal_bce(z[..., 5], ANY) + focal_bce(z[..., :5], FAMT) + focal_bce(z[..., 6], PATH) + partial_loss(z[..., :5], PSET)
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        L.append(loss.item())
    sched.step()
    v = validate(); vm = float(np.nanmean(list(v.values()))); star = ""
    if vm > best:
        best, wait, best_ep, star = vm, 0, ep, " *"; torch.save(model.state_dict(), OUT / "model.pt")
    else:
        wait += 1
    log(f"ep {ep:>2} | loss {np.mean(L):.4f} | val AUROC ANY {json.dumps({k: round(x, 4) for k, x in v.items()})} | mean {vm:.4f} | {time.time()-t0:.0f}s{star}")
    if wait >= a.patience: break

# ================================================================================================ test
model.load_state_dict(torch.load(OUT / "model.pt", map_location=dev, weights_only=True))
rows = []
for ds in ["tuar", "tuev", "pm"]:
    ks = [k for k in DATA if DATA[k]["ds"] == ds and SPLIT[k] == "test"]
    U = [eval_units(k) for k in ks]; U = [u for u in U if len(u["P"])]
    U = {f: np.concatenate([u[f] for u in U]) for f in U[0]}
    np.savez_compressed(OUT / f"test_{ds}.npz", **U)
    rows += metrics(ds, U, "test" + ("" if ds in TRAIN else " (external)"))
    log(f"test {ds}: {len(U['P']):,} units")
for ds in TRAIN:                                                               # validation predictions (for choosing w)
    ks = [k for k in DATA if DATA[k]["ds"] == ds and SPLIT[k] == "val"]
    U = [u for u in (eval_units(k) for k in ks) if len(u["P"])]
    np.savez_compressed(OUT / f"val_{ds}.npz", **{f: np.concatenate([u[f] for u in U]) for f in U[0]})
    log(f"val {ds}: saved")
R = pd.DataFrame(rows); R.to_csv(OUT / "metrics.csv", index=False)
pd.set_option("display.width", 250)
log("\n" + R.round(3).to_string(index=False))
log(f"best epoch {best_ep}, val {best:.4f}; done in {(time.time()-t_start)/60:.1f} min -> {OUT}")
