"""
20_vepiset_cache.py -- External test set vEpiSet (Lin et al., Sci Data 12:229, 2025; Figshare 10.6084/m9.figshare.28069568,
CC BY 4.0): 84 recordings of 20 min from 84 patients of Peking Union Medical College Hospital (Nihon Kohden EEG-1200C,
500 Hz), 52 with interictal epileptiform discharges (IEDs) marked by at least three experts, 32 with normal EEG.
External test: isolated interictal discharges of a second hospital and recording system.
No model is trained or tuned on vEpiSet.

SOURCE   the Figshare zip (16.9 GB) is read by HTTP range requests; only MAT_Files/*.mat (11.8 GB) are fetched, one at a
         time, converted and deleted (the disk has too little space to keep them). The names of the 4-s IED epochs in
         the folders Generalized-/Frontal-/Temporal-/Centro-Parietal-/Occipital-IED give the spatial category of each
         epoch (file name <rec>_<start>_<end>_500__<cat>.npy; 1 generalized, 2 frontal, 3 temporal, 4 centro-parietal,
         5 occipital); only the names are read.
SIGNAL   identical to 02_build_cache.py: the 17 electrodes of the 20 TCP derivations (10-20 names; MAT channel order
         of the dataset README) -> notch 50 Hz -> zero-phase band-pass 0.5-100 Hz -> resample to 250 Hz -> bipolar
         derivations, microvolts (MAT values are volts), float16, clipped at +-6e4 uV.
EVENTS   the MAT 'events' rows (time s, -, text): '!' = IED at that time, '!start'/'!end' = continuous or periodic
         discharge, 'Waking'/'Sleeping' = state. Stored unchanged per recording.
OUTPUT   cache/vepi.h5 (group per recording: sig (20, n) float16, events (m, 2) str [time, text];
         attrs dataset='vepi', patient, sex, age, has_ied, orig_sfreq, med, iqr), cache/vepi_epochs.csv (IED epochs and
         their category), cache/vepi_recordings.csv. Resumable: recordings already in vepi.h5 are skipped.
RUN      python 20_vepiset_cache.py [--limit 2] [--workers 3]
"""
import argparse, io, re, time, zipfile, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, h5py, mne, scipy.io

mne.set_log_level("ERROR")
HERE = Path(__file__).resolve().parent; CACHE = HERE / "cache"
ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=3)
a = ap.parse_args()

URL = "https://ndownloader.figshare.com/files/53623010"          # vepiset-dataset.zip, Figshare item 28069568 v2
UA = {"User-Agent": "dataset-download/1.0"}
FS = 250
TCP22 = ["FP1-F7", "F7-T3", "T3-T5", "T5-O1", "FP2-F8", "F8-T4", "T4-T6", "T6-O2", "A1-T3", "T3-C3", "C3-CZ",
         "CZ-C4", "C4-T4", "T4-A2", "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2"]
DER = [d for d in TCP22 if "A1" not in d and "A2" not in d]                  # the 20 derivations of 02_build_cache.py
ELEC = sorted({e for d in DER for e in d.split("-")})
MATCH = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'Fz', 'Cz',
         'Pz', 'PG1', 'PG2', 'A1', 'A2', 'ECG1', 'ECG2', 'EMG1', 'EMG2', 'EMG3', 'EMG4']   # vEpiSet README order
CAT = {1: "generalized", 2: "frontal", 3: "temporal", 4: "centro-parietal", 5: "occipital"}


class RangeFile(io.RawIOBase):
    """seekable view of the remote zip; the signed redirect URL expires, so it is re-resolved on errors."""
    def __init__(self): self.resolve(); self.pos = 0
    def resolve(self):
        with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD", headers=UA), timeout=60) as r:
            self.url = r.geturl(); self.size = int(r.headers["Content-Length"])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}", **UA})
                with urllib.request.urlopen(req, timeout=120) as r: data = r.read()
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError, OSError):
                if attempt == 7: raise
                time.sleep(3 * (attempt + 1)); self.resolve()
        self.pos += len(data); return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def open_zip(): return zipfile.ZipFile(io.BufferedReader(RangeFile(), buffer_size=8 << 20))


def preprocess(x_volt):
    """(29, n) volts at 500 Hz -> (20, n') float32 uV at 250 Hz, steps of 02_build_cache.load_signal."""
    sf = 500.0; idx = {c.upper(): i for i, c in enumerate(MATCH)}
    raw = mne.io.RawArray(x_volt[[idx[e] for e in ELEC]].astype(np.float64), mne.create_info(ELEC, sf, "eeg"), verbose=False)
    hi = min(100.0, sf / 2 - 1)
    raw.notch_filter([f for f in np.arange(50.0, hi, 50.0)], phase="zero", verbose=False)
    raw.filter(0.5, hi, phase="zero", verbose=False)
    raw.resample(FS, verbose=False)
    x = raw.get_data() * 1e6; e = {n: i for i, n in enumerate(ELEC)}
    return np.stack([x[e[d.split("-")[0]]] - x[e[d.split("-")[1]]] for d in DER]).astype(np.float32), sf


t0 = time.time()
z = open_zip(); infos = z.infolist()
# IED epochs and categories from the file names (contents not read)
ep = []
for i in infos:
    m = re.match(r".*/([A-Za-z0-9]+)_(\d+)_(\d+)_500__(\d)\.npy$", i.filename)
    if m and "Non-IED" not in i.filename:
        ep.append(dict(rec=m.group(1), start=int(m.group(2)), end=int(m.group(3)), cat=int(m.group(4)),
                       region=CAT[int(m.group(4))], folder=i.filename.split("/")[1]))
EP = pd.DataFrame(ep); EP.to_csv(CACHE / "vepi_epochs.csv", index=False)
print(f"IED epochs: {len(EP)} in {EP.rec.nunique()} recordings;", EP.region.value_counts().to_dict(), flush=True)
info = pd.read_csv(io.BytesIO(z.read("opensource-dataset/MAT_Files/base_info.csv")))
mats = sorted([i for i in infos if i.filename.lower().endswith(".mat")], key=lambda i: i.filename)
if a.limit: mats = mats[: a.limit]
H5 = CACHE / "vepi.h5"
done = set()
if H5.exists():
    with h5py.File(H5, "r") as f: done = set(f.keys())
todo = [i for i in mats if Path(i.filename).stem not in done]
print(f"{len(mats)} MAT files, {len(done)} already cached, {len(todo)} to fetch", flush=True)


def fetch(i):
    zz = open_zip()                                                         # one remote handle per worker
    return Path(i.filename).stem, zz.read(i.filename)


rows = []
with ThreadPoolExecutor(a.workers) as ex, h5py.File(H5, "a") as f:
    f.attrs["derivations"] = DER; f.attrs["fs"] = FS
    for n, (rec, blob) in enumerate(ex.map(fetch, todo), 1):
        m = scipy.io.loadmat(io.BytesIO(blob)); del blob
        x = m["eeg_data"]; assert x.shape[0] == 29, (rec, x.shape)
        evs = np.array([[str(e[0]).strip(), str(e[-1]).strip()] for e in m["events"]], dtype="S64") if m["events"].size else np.zeros((0, 2), "S64")
        sig, sf = preprocess(x)
        g = f.create_group(rec)
        g.create_dataset("sig", data=np.clip(sig, -6e4, 6e4).astype(np.float16), compression="lzf")
        g.create_dataset("events", data=evs)
        has_ied = bool(any(t.decode().startswith("!") for t in evs[:, 1])) if len(evs) else False
        r = info[info.file_name == rec]
        for k, v in dict(dataset="vepi", patient=rec, split="test", orig_sfreq=sf, has_ied=has_ied,
                         sex=str(r.sex.iloc[0]) if len(r) else "", age=float(r.age.iloc[0]) if len(r) else np.nan).items():
            g.attrs[k] = v
        g.attrs["med"] = np.median(sig, 1); g.attrs["iqr"] = np.subtract(*np.percentile(sig, [75, 25], 1))
        f.flush()
        print(f"[{n}/{len(todo)}] {rec}: {sig.shape[1] / FS / 60:.1f} min, {len(evs)} events, IED={has_ied} "
              f"| {time.time() - t0:.0f} s", flush=True)

with h5py.File(H5, "r") as f:
    R = pd.DataFrame([dict(rec=k, has_ied=bool(f[k].attrs["has_ied"]), dur_s=f[k]["sig"].shape[1] / FS,
                           n_events=len(f[k]["events"]), n_ied_marks=int(sum(t.decode().startswith("!") for t in f[k]["events"][:, 1])) if len(f[k]["events"]) else 0,
                           sex=f[k].attrs["sex"], age=f[k].attrs["age"]) for k in f.keys()])
R.to_csv(CACHE / "vepi_recordings.csv", index=False)
print(f"cached {len(R)} recordings ({R.has_ied.sum()} with IED marks), {R.dur_s.sum() / 3600:.1f} h, "
      f"{R.n_ied_marks.sum()} IED marks | {time.time() - t0:.0f} s")
