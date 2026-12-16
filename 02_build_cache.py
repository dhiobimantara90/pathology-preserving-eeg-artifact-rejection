"""
02_build_cache.py -- New signal + label cache for the channel-level paper (independent of the old 125-Hz pipeline).

SIGNAL   20 TCP derivations common to TUAR, TUEV and PhysioMotion (TCP without A1-T3 and T4-A2; PhysioMotion has no
         ear electrodes). Referential electrodes (10-10 names T7/T8/P7/P8 -> T3/T4/T5/T6) -> notch (60 Hz TUH,
         50 Hz PhysioMotion; harmonics below the low-pass) -> zero-phase band-pass 0.5-100 Hz (upper edge
         min(100, fs/2 - 1)) -> resample to 250 Hz -> bipolar derivations. Stored in microvolts, float16,
         FULL recordings (normalisation is applied at load time; per-recording median and IQR per derivation stored).
LABELS   uint16 bitmask per derivation at 10 Hz (0.1-s bins; a bit is set if an annotation overlaps the bin):
           0 EYEM  1 CHEW  2 MUSC  3 ELEC  4 SHIV  5 ARTF (untyped, TUEV)  6 SPSW  7 GPED  8 PLED  9 SEIZ (TUAR seizure)
          10 TONGUE 11 SWALLOW 12 HEADM (PhysioMotion, no TUAR class)  13 BCKG (explicitly annotated background /
          PhysioMotion baseline)  14 OTHER (unmapped label, logged)
         TUAR: label tokens split at '_' (eyem, chew, musc, elec/elpp/elst/elsp, shiv, *sz -> SEIZ, bckg -> BCKG).
         TUEV: .rec codes 1 SPSW 2 GPED 3 PLED 4 EYEM 5 ARTF 6 BCKG, channel index in TUH TCP order (0..21).
         PhysioMotion: Manual_Annotations; blink/hor_eyem/ver_eyem -> EYEM, chew -> CHEW, eyebrow -> MUSC,
           tongue/swallow/hor_headm/ver_headm -> own bits, open_base/close_base -> BCKG; channel 'ALL' -> every
           derivation; reversed bipolar names (F7-Fp1) are matched to the TCP derivation; non-TCP channels ignored.
         Annotation coverage: TUAR and PhysioMotion are annotated exhaustively for artifacts (un-annotated = no
         artifact, by dataset design); TUEV only on annotated channel-seconds (un-annotated time is NOT clean).
OUTPUT   cache/{tuar,tuev,pm}.h5 : group per recording with sig (20, n) float16 uV, lab (20, n10) uint16,
         attrs dataset, patient, split, orig_sfreq, med, iqr; plus cache/recordings.csv and cache/label_counts.csv
RUN      python 02_build_cache.py [--limit 3] [--only tuar,tuev,pm]
"""
import argparse, glob, re, time
from collections import Counter
import os
from pathlib import Path
import numpy as np, pandas as pd, h5py, mne

mne.set_log_level("ERROR")
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; PM = Path(os.environ.get("PHYSIOMOTION_DIR", ROOT.parents[2] / "ds006386"))
ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--only", default="tuar,tuev,pm")
a = ap.parse_args()
CACHE = HERE / ("cache" if not a.limit else "cache_SMOKE"); CACHE.mkdir(exist_ok=True)

FS, LR = 250, 10                                       # signal rate, label rate (Hz)
TCP22 = ["FP1-F7", "F7-T3", "T3-T5", "T5-O1", "FP2-F8", "F8-T4", "T4-T6", "T6-O2", "A1-T3", "T3-C3", "C3-CZ",
         "CZ-C4", "C4-T4", "T4-A2", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2"]
DER = [d for d in TCP22 if "A1" not in d and "A2" not in d]          # 20 derivations
DI = {d: i for i, d in enumerate(DER)}
ELEC = sorted({e for d in DER for e in d.split("-")})
ALIAS = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
BIT = dict(EYEM=0, CHEW=1, MUSC=2, ELEC=3, SHIV=4, ARTF=5, SPSW=6, GPED=7, PLED=8, SEIZ=9, TONGUE=10, SWALLOW=11,
           HEADM=12, BCKG=13, OTHER=14)
unmapped = Counter()


def norm(ch):
    c = ch.upper().replace("EEG ", "").strip()
    c = re.sub(r"-(REF|LE|AVG|AR)$", "", c)
    return ALIAS.get(c, c)


def der_of(name):
    """bipolar annotation channel name -> derivation index or None (reversed order accepted)."""
    parts = [norm(x) for x in name.split("-")]
    if len(parts) != 2: return None
    return DI.get("-".join(parts), DI.get("-".join(parts[::-1])))


def load_signal(edf, notch):
    raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
    pick = {}
    for c in raw.ch_names:
        n = norm(c)
        if n in ELEC and n not in pick: pick[n] = c
    if set(pick) != set(ELEC): return None, None, sorted(set(ELEC) - set(pick))
    raw.pick([pick[e] for e in ELEC]); raw.load_data()
    sf = raw.info["sfreq"]; hi = min(100.0, sf / 2 - 1)
    nf = [f for f in np.arange(notch, hi, notch)]
    if nf: raw.notch_filter(nf, phase="zero", verbose=False)
    raw.filter(0.5, hi, phase="zero", verbose=False)
    if sf != FS: raw.resample(FS, verbose=False)
    x = raw.get_data() * 1e6                                           # V -> uV
    idx = {e: i for i, e in enumerate(ELEC)}
    sig = np.stack([x[idx[d.split("-")[0]]] - x[idx[d.split("-")[1]]] for d in DER]).astype(np.float32)
    return sig, sf, []


def mark(lab, di, t0, t1, bits):
    a0, a1 = max(0, int(np.floor(t0 * LR))), min(lab.shape[1], int(np.ceil(t1 * LR)))
    if a1 > a0: lab[di, a0:a1] |= bits


# ------------------------------------------------------------------------------------------- label parsers
def tuar_bits(label):
    b = 0
    for t in label.lower().split("_"):
        if t in ("eyem",): b |= 1 << BIT["EYEM"]
        elif t == "chew": b |= 1 << BIT["CHEW"]
        elif t == "musc": b |= 1 << BIT["MUSC"]
        elif t in ("elec", "elpp", "elst", "elsp", "elet", "elpop"): b |= 1 << BIT["ELEC"]
        elif t == "shiv": b |= 1 << BIT["SHIV"]
        elif t.endswith("sz") or t == "seiz": b |= 1 << BIT["SEIZ"]
        elif t == "bckg": b |= 1 << BIT["BCKG"]
        else: b |= 1 << BIT["OTHER"]; unmapped[f"tuar:{t}"] += 1
    return b


TUEV_BIT = {1: "SPSW", 2: "GPED", 3: "PLED", 4: "EYEM", 5: "ARTF", 6: "BCKG"}
PM_TOK = [("hor_eyem", "EYEM"), ("ver_eyem", "EYEM"), ("hor_headm", "HEADM"), ("ver_headm", "HEADM"),
          ("open_base", "BCKG"), ("close_base", "BCKG"), ("blink", "EYEM"), ("chew", "CHEW"), ("eyebrow", "MUSC"),
          ("tongue", "TONGUE"), ("swallow", "SWALLOW")]


def pm_bits(label):
    s, b = label.lower(), 0
    for tok, cls in PM_TOK:
        if tok in s: b |= 1 << BIT[cls]; s = s.replace(tok, "")
    if s.strip("_"): b |= 1 << BIT["OTHER"]; unmapped[f"pm:{s}"] += 1
    return b


# ------------------------------------------------------------------------------------------- datasets
def items_tuar():
    for e in sorted(glob.glob(str(ROOT / "edf" / "**" / "*.edf"), recursive=True)):
        e = Path(e); yield dict(dataset="tuar", rec=e.stem, edf=e, ann=e.with_suffix(".csv"),
                                patient=e.stem.split("_")[0], split="tuar", notch=60.0)


def items_tuev():
    tuar_pat = {Path(e).stem.split("_")[0] for e in glob.glob(str(ROOT / "edf" / "**" / "*.edf"), recursive=True)}
    for sp in ["Train", "Eval"]:
        recs = {Path(f).stem: Path(f) for f in glob.glob(str(ROOT / "TUEV" / sp / "**" / "*.rec"), recursive=True)}
        for e in sorted(glob.glob(str(ROOT / "TUEV" / sp / "**" / "*.edf"), recursive=True)):
            e = Path(e); subj = e.parent.name
            assert e.stem in recs, f"no .rec for {e}"            # .rec files may sit in another archive part
            yield dict(dataset="tuev", rec=f"{sp.lower()}_{e.stem}", edf=e, ann=recs[e.stem],
                       patient=f"{sp.lower()}/{subj}", notch=60.0,
                       split=("excluded_tuar_overlap" if sp == "Train" and subj in tuar_pat else sp.lower()))


def items_pm():
    for e in sorted(glob.glob(str(PM / "sub-*" / "eeg" / "*_eeg.edf"))):
        e = Path(e); m = re.match(r"sub-(\d+)_task-artifact_run-(\d+)_eeg", e.stem)
        s, r = int(m.group(1)), int(m.group(2))
        yield dict(dataset="pm", rec=e.stem, edf=e, ann=PM / "derivatives" / "Manual_Annotations" / f"sub{s}_run{r:02d}.csv",
                   patient=f"sub-{s}", split="pm", notch=50.0)


def labels(it, n10):
    lab = np.zeros((len(DER), n10), np.uint16)
    if it["dataset"] == "tuar":
        if it["ann"].exists() and it["ann"].stat().st_size:
            try: A = pd.read_csv(it["ann"], comment="#")
            except pd.errors.EmptyDataError: A = pd.DataFrame(columns=["channel", "start_time", "stop_time", "label"])
            for r in A.itertuples():
                d = DI.get(r.channel.upper())
                if d is not None: mark(lab, d, r.start_time, r.stop_time, tuar_bits(r.label))
        sz = it["ann"].with_name(it["ann"].stem + "_seiz.csv")             # seizure annotations (42 recordings)
        if sz.exists():
            Z = pd.read_csv(sz, comment="#", header=None, names=["channel", "start_time", "stop_time", "label", "conf"])
            Z = Z[pd.to_numeric(Z.start_time, errors="coerce").notna()]
            for r in Z.itertuples():                                        # 'bckg' here = no seizure, NOT no artifact
                d = DI.get(str(r.channel).upper())
                if d is not None and str(r.label).lower() != "bckg":
                    mark(lab, d, float(r.start_time), float(r.stop_time), 1 << BIT["SEIZ"])
    elif it["dataset"] == "tuev":
        A = pd.read_csv(it["ann"], header=None, names=["ch", "start", "stop", "code"])
        for r in A.itertuples():
            d = DI.get(TCP22[int(r.ch)])
            if d is not None: mark(lab, d, r.start, r.stop, 1 << BIT[TUEV_BIT[int(r.code)]])
    else:
        if it["ann"].exists():
            A = pd.read_csv(it["ann"])
            for r in A.itertuples():
                b = pm_bits(r.label)
                if r.channel.upper() == "ALL":
                    for d in range(len(DER)): mark(lab, d, r.start_time, r.stop_time, b)
                else:
                    d = der_of(r.channel)
                    if d is not None: mark(lab, d, r.start_time, r.stop_time, b)
        else:
            unmapped["pm:missing_annotation_file"] += 1
    return lab


rows, t0 = [], time.time()
for ds, gen in [("tuar", items_tuar), ("tuev", items_tuev), ("pm", items_pm)]:
    if ds not in a.only.split(","): continue
    items = list(gen())[: a.limit or None]
    with h5py.File(CACHE / f"{ds}.h5", "w") as H:
        H.attrs["derivations"] = DER; H.attrs["fs"] = FS; H.attrs["label_rate"] = LR
        H.attrs["bits"] = [f"{k}={v}" for k, v in BIT.items()]
        for k, it in enumerate(items):
            sig, sf, miss = load_signal(it["edf"], it["notch"])
            if sig is None:
                rows.append({**{x: it[x] for x in ("dataset", "rec", "patient", "split")}, "status": f"missing {miss}"})
                continue
            n10 = int(np.ceil(sig.shape[1] / FS * LR)); lab = labels(it, n10)
            g = H.create_group(it["rec"])
            clip = float((np.abs(sig) > 6e4).mean())                         # saturated/disconnected electrodes
            g.create_dataset("sig", data=np.clip(sig, -6e4, 6e4).astype(np.float16), compression="lzf")
            g.create_dataset("lab", data=lab, compression="lzf")
            med = np.median(sig, 1); iqr = np.subtract(*np.percentile(sig, [75, 25], 1))
            for kk, v in dict(dataset=ds, patient=it["patient"], split=it["split"], orig_sfreq=sf).items(): g.attrs[kk] = v
            g.attrs["med"] = med; g.attrs["iqr"] = iqr
            cnt = {f"n10_{b}": int(((lab >> v) & 1).sum()) for b, v in BIT.items()}
            rows.append({"dataset": ds, "rec": it["rec"], "patient": it["patient"], "split": it["split"], "status": "ok",
                         "orig_sfreq": sf, "dur_s": sig.shape[1] / FS, "iqr_median_uV": float(np.median(iqr)),
                         "clip_frac": clip, **cnt})
            if (k + 1) % 25 == 0 or k + 1 == len(items):
                print(f"{ds} {k+1}/{len(items)} | {time.time()-t0:.0f}s", flush=True)

R = pd.DataFrame(rows)
for ds, g_ in R.groupby("dataset"): g_.to_csv(CACHE / f"recordings_{ds}.csv", index=False)   # one file per dataset
R = pd.concat([pd.read_csv(f) for f in sorted(CACHE.glob("recordings_*.csv"))], ignore_index=True)
R.to_csv(CACHE / "recordings.csv", index=False)
print(R.groupby(["dataset", "split", "status"]).size().to_string())
num = [c for c in R.columns if c.startswith("n10_")]
C = R.groupby("dataset")[num].sum().T / LR; C.columns = [f"{c} (channel-seconds)" for c in C.columns]
C.to_csv(CACHE / "label_counts.csv"); print(C.round(0).to_string())
print("unmapped labels:", dict(unmapped)); print(f"Done in {(time.time()-t0)/60:.1f} min -> {CACHE}")
