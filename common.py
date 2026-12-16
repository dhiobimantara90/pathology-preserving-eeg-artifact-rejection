"""
common.py -- shared definitions for the channel-level paper: evaluation units, labels and simple signal features.

UNIT     one derivation x one second (250 samples).
         TUAR, PhysioMotion (exhaustively annotated): every whole second of the recording, t0 = 0, 1, 2, ... s.
         TUEV (only annotated seconds are labelled): one unit per annotated 1-s event, t0 = event start (0.1-s grid).
LABEL    from the 10-Hz bitmask (bits in 02_build_cache.py). For each unit and bit: covered fraction of its 10 bins.
         A unit HAS class c if c covers >= 50 % of the unit; it is CLEAN if no artifact or pathology bit occurs in any
         bin (units with only partial coverage < 50 % are 'ambiguous' and excluded from that comparison).
FEATURES (no training) per unit and derivation, from the microvolt signal:
         logpow   log variance                     linelen  mean |first difference|
         maxabs   max |x|                          hf       log power 30-100 Hz      lf  log power 0.5-4 Hz
         *_rel    the same minus the recording median of that derivation (robust per-recording normalisation)
"""
import numpy as np, h5py

FS, LR = 250, 10
BIT = dict(EYEM=0, CHEW=1, MUSC=2, ELEC=3, SHIV=4, ARTF=5, SPSW=6, GPED=7, PLED=8, SEIZ=9, TONGUE=10, SWALLOW=11,
           HEADM=12, BCKG=13, OTHER=14)
ART = ["EYEM", "CHEW", "MUSC", "ELEC", "SHIV", "ARTF", "TONGUE", "SWALLOW", "HEADM"]
PATH = ["SPSW", "GPED", "PLED", "SEIZ"]
ANY_ART = sum(1 << BIT[c] for c in ART); ANY_PATH = sum(1 << BIT[c] for c in PATH)
FEATS = ["logpow", "linelen", "maxabs", "hf", "lf"]
_f = np.fft.rfftfreq(FS, 1 / FS)
HF, LF = (_f >= 30) & (_f <= 100), (_f >= 0.5) & (_f <= 4)


def unit_features(seg):
    """seg (..., 250) float32 -> dict of (...) features."""
    P = np.abs(np.fft.rfft(seg - seg.mean(-1, keepdims=True), axis=-1)) ** 2 / FS
    return {"logpow": np.log(seg.var(-1) + 1e-6), "linelen": np.abs(np.diff(seg, axis=-1)).mean(-1),
            "maxabs": np.abs(seg).max(-1), "hf": np.log(P[..., HF].sum(-1) + 1e-6), "lf": np.log(P[..., LF].sum(-1) + 1e-6)}


def coverage(lab_bins):
    """lab_bins (..., 10) uint16 -> (cov (..., 15) fraction per bit, union (...) OR over bins)."""
    cov = np.stack([((lab_bins >> b) & 1).mean(-1, dtype=np.float32) for b in range(15)], -1)
    return cov, np.bitwise_or.reduce(lab_bins, axis=-1)


def iter_units(h5_path, tuev_events=None, recs=None):
    """Yield per recording: dict(rec, attrs, feats {name: (n_units, 20)}, cov (n_units, 20, 15), union (n_units, 20),
    t0 (n_units,), ch (n_units, 20) derivation index) for whole-second units, or for TUEV the annotated events
    (tuev_events: function rec -> array of (derivation, t0) pairs, or None to derive from the label array)."""
    with h5py.File(h5_path, "r") as H:
        for rec in (recs or list(H.keys())):
            g = H[rec]; sig = g["sig"][:].astype(np.float32); lab = g["lab"][:]
            nsec = min(sig.shape[1] // FS, lab.shape[1] // LR)
            if g.attrs["dataset"] != "tuev":
                seg = sig[:, :nsec * FS].reshape(20, nsec, FS).transpose(1, 0, 2)          # (nsec, 20, 250)
                lb = lab[:, :nsec * LR].reshape(20, nsec, LR).transpose(1, 0, 2)
                F = unit_features(seg); cov, uni = coverage(lb)
                for k in list(F): F[k + "_rel"] = F[k] - np.median(F[k], 0, keepdims=True)
                yield dict(rec=rec, attrs=dict(g.attrs), feats=F, cov=cov, union=uni, t0=np.arange(nsec), tuev=False)
            else:
                # TUEV: units = annotated 1-s events; event start = first bin of each run of 10 annotated bins
                ann = lab != 0
                pairs = []
                for d in range(20):
                    b = np.flatnonzero(ann[d]); k = 0
                    while k < len(b):
                        s = b[k]; pairs.append((d, s)); k += 1
                        while k < len(b) and b[k] < s + LR: k += 1
                pairs = [(d, s) for d, s in pairs if s + LR <= lab.shape[1] and (s + LR) * FS // LR <= sig.shape[1]]
                if not pairs: continue
                d_ = np.array([p[0] for p in pairs]); s_ = np.array([p[1] for p in pairs])
                seg = np.stack([sig[d, s * FS // LR: s * FS // LR + FS] for d, s in pairs])          # (n, 250)
                lb = np.stack([lab[d, s:s + LR] for d, s in pairs])
                F = unit_features(seg); cov, uni = coverage(lb)
                # per-recording normalisation from all whole seconds of the recording (annotated or not)
                whole = sig[:, :nsec * FS].reshape(20, nsec, FS).transpose(1, 0, 2)
                Fw = unit_features(whole)
                for k in list(F): F[k + "_rel"] = F[k] - np.median(Fw[k], 0)[d_]
                yield dict(rec=rec, attrs=dict(g.attrs), feats=F, cov=cov, union=uni, t0=s_ / LR, ch=d_, tuev=True)
