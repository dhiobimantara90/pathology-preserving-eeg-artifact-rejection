"""
partition.py -- the patient/subject splits of 04_train_detector.py as a reusable function (identical logic; the
training script's split is checked against this one by 05_train_lightgbm.py through runs/*/split.json when present).
"""
import glob
from pathlib import Path
import numpy as np, h5py

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
SEED = 42
BIT = dict(SHIV=4, SEIZ=9, CHEW=1)


def splits(fold=1):
    """-> dict rec -> (dataset, patient, split) with split in train / val / test / unused."""
    S = {}
    # TUAR
    with h5py.File(HERE / "cache" / "tuar.h5", "r") as H:
        recs = {k: (H[k].attrs["patient"], np.bitwise_or.reduce(H[k]["lab"][:].reshape(-1))) for k in H}
    pats = sorted({p for p, _ in recs.values()}); content = {p: 0 for p in pats}
    for p, u in recs.values():
        c = 3 if u & (1 << BIT["SHIV"]) else 2 if u & (1 << BIT["SEIZ"]) else 1 if u & (1 << BIT["CHEW"]) else 0
        content[p] = max(content[p], c)
    order = list(np.random.default_rng(SEED).permutation(pats)); order.sort(key=lambda p: -content[p])
    fold_of = {p: i % 5 + 1 for i, p in enumerate(order)}
    train = [p for p in order if fold_of[p] != fold]; val = set(train[i] for i in range(len(train)) if i % 7 == 3)
    for k, (p, _) in recs.items():
        S[k] = ("tuar", p, "test" if fold_of[p] == fold else "val" if p in val else "train")
    # TUEV
    with h5py.File(HERE / "cache" / "tuev.h5", "r") as H:
        recs = {k: (H[k].attrs["patient"], H[k].attrs["split"]) for k in H}
    tp = sorted({p for p, s in recs.values() if s == "train"})
    vp = set(np.random.default_rng(SEED).permutation(tp)[: max(1, int(0.15 * len(tp)))])
    for k, (p, s) in recs.items():
        S[k] = ("tuev", p, "test" if s == "eval" else "unused" if s != "train" else "val" if p in vp else "train")
    # PhysioMotion
    with h5py.File(HERE / "cache" / "pm.h5", "r") as H:
        recs = {k: H[k].attrs["patient"] for k in H}
    subs = sorted(set(recs.values())); perm = np.random.default_rng(SEED).permutation(subs)
    te, va = set(perm[:10]), set(perm[10:13])
    for k, p in recs.items(): S[k] = ("pm", p, "test" if p in te else "val" if p in va else "train")
    return S


if __name__ == "__main__":
    import collections
    S = splits(1); print(collections.Counter((d, s) for d, _, s in S.values()))
