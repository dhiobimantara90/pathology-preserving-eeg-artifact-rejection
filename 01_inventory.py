"""
01_inventory.py -- Inventory of the three datasets for the channel-level paper (no signal processing, headers only).
TUAR (edf/), TUEV (TUEV/Train, TUEV/Eval), PhysioMotion (../../../ds006386: raw BIDS + Manual_Annotations).
Reports: sampling rates, electrodes available for the 22-derivation TCP montage, annotation formats, label sets,
channel names used in annotations, durations. Output: results/inventory.txt
"""
import glob, re
from collections import Counter
import os
from pathlib import Path
import numpy as np, pandas as pd, mne

mne.set_log_level("ERROR")
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
PM = Path(os.environ.get("PHYSIOMOTION_DIR", ROOT.parents[2] / "ds006386"))
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
TCP = ["FP1-F7", "F7-T3", "T3-T5", "T5-O1", "FP2-F8", "F8-T4", "T4-T6", "T6-O2", "A1-T3", "T3-C3", "C3-CZ",
       "CZ-C4", "C4-T4", "T4-A2", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2"]
ELEC = sorted({e for d in TCP for e in d.split("-")})
ALIAS = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6", "M1": "A1", "M2": "A2"}
lines = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)


def norm(ch):
    c = ch.upper().replace("EEG ", "").strip()
    c = re.sub(r"-(REF|LE|AVG|AR)$", "", c)
    return ALIAS.get(c, c)


def edf_info(paths):
    rows = []
    for f in paths:
        r = mne.io.read_raw_edf(f, preload=False, verbose=False)
        names = {norm(c) for c in r.ch_names}
        rows.append({"file": Path(f).stem, "sfreq": r.info["sfreq"], "dur": r.n_times / r.info["sfreq"],
                     "missing": ",".join(e for e in ELEC if e not in names)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- TUAR
p("=" * 30, "TUAR")
tuar = edf_info(sorted(glob.glob(str(ROOT / "edf" / "**" / "*.edf"), recursive=True)))
p("recordings", len(tuar), "| patients", tuar.file.str.split("_").str[0].nunique(), "| hours", round(tuar.dur.sum() / 3600, 1))
p("sfreq", dict(Counter(tuar.sfreq)))
p("missing TCP electrodes", dict(Counter(tuar.missing)))
labs = Counter(); chans = Counter(); empty = 0
for f in glob.glob(str(ROOT / "edf" / "**" / "*.csv"), recursive=True):
    try: a = pd.read_csv(f, comment="#")
    except pd.errors.EmptyDataError: empty += 1; continue
    labs.update(a.label); chans.update(a.channel)
p("annotation files without rows", empty)
p("annotation labels", dict(labs.most_common()))
p("annotation channels not in TCP", {c: n for c, n in chans.items() if c not in TCP})

# ---------------------------------------------------------------- TUEV
p("=" * 30, "TUEV")
for sp in ["Train", "Eval"]:
    t = edf_info(sorted(glob.glob(str(ROOT / "TUEV" / sp / "**" / "*.edf"), recursive=True)))
    subj = {Path(f).parent.name for f in glob.glob(str(ROOT / "TUEV" / sp / "**" / "*.edf"), recursive=True)}
    p(sp, "recordings", len(t), "| subjects", len(subj), "| hours", round(t.dur.sum() / 3600, 1),
      "| sfreq", dict(Counter(t.sfreq)), "| missing", dict(Counter(t.missing)))
    codes = Counter(); chidx = Counter(); seglen = Counter()
    for f in glob.glob(str(ROOT / "TUEV" / sp / "**" / "*.rec"), recursive=True):
        r = pd.read_csv(f, header=None, names=["ch", "start", "stop", "code"])
        codes.update(r.code); chidx.update(r.ch); seglen.update(np.round(r.stop - r.start, 2))
    p("  codes (1 SPSW 2 GPED 3 PLED 4 EYEM 5 ARTF 6 BCKG)", dict(sorted(codes.items())))
    p("  channel indices", sorted(chidx), "| segment lengths", dict(seglen.most_common(3)))

# ---------------------------------------------------------------- PhysioMotion
p("=" * 30, "PhysioMotion")
raw_edf = sorted(glob.glob(str(PM / "sub-*" / "eeg" / "*_eeg.edf")))
pre_edf = sorted(glob.glob(str(PM / "derivatives" / "preprocessed_BIDS" / "sub-*" / "eeg" / "*_eeg.edf")))
pm = edf_info(raw_edf)
p("raw recordings", len(pm), "| hours", round(pm.dur.sum() / 3600, 1), "| sfreq", dict(Counter(pm.sfreq)),
  "| missing TCP electrodes", dict(Counter(pm.missing)))
r0 = mne.io.read_raw_edf(raw_edf[0], preload=False); p("raw channels", len(r0.ch_names), r0.ch_names)
if pre_edf:
    r1 = mne.io.read_raw_edf(pre_edf[0], preload=False)
    p("preprocessed recordings", len(pre_edf), "| sfreq", r1.info["sfreq"], "| channels", len(r1.ch_names), r1.ch_names)
ann = sorted(glob.glob(str(PM / "derivatives" / "Manual_Annotations" / "*.csv")))
labs = Counter(); chans = Counter(); n = 0; dur = []
for f in ann:
    a = pd.read_csv(f); n += len(a); labs.update(a.label); chans.update(a.channel); dur += list(a.stop_time - a.start_time)
p("annotation files", len(ann), "| rows", n, "| median duration s", round(float(np.median(dur)), 2))
p("labels", dict(labs.most_common()))
p("annotation channels", len(chans), sorted(chans))
tcp_like = {c for c in chans if "-".join(norm(x) for x in c.split("-")) in TCP}
rev = {c for c in chans if "-".join(norm(x) for x in reversed(c.split("-"))) in TCP}
p("annotation channels matching TCP:", len(tcp_like), "| reversed TCP:", len(rev),
  "| TCP derivations covered:", len({'-'.join(norm(x) for x in c.split('-')) for c in tcp_like} |
                                     {'-'.join(norm(x) for x in reversed(c.split('-'))) for c in rev}))
(OUT / "inventory.txt").write_text("\n".join(lines), encoding="utf-8")
