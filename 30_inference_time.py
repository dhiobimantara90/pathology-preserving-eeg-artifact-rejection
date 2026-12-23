"""
30_inference_time.py -- Inference time of the five deep learning detectors for one hour of 20-derivation EEG.

WHAT     360 ten-second segments (20 derivations x 2500 samples, 250 Hz) held in memory -> asinh -> GPU -> logits ->
         pathology-aware score s_w (w = 0.5) on the CPU. Batch of 32 segments, 5 warm-up passes, 50 timed passes, median.
         Filtering, resampling, and file reading are NOT included. Timing does not depend on the signal content.
MODELS   saved model.pt of the joint detector, fold 1, run 1 (architectures taken from 04_train_detector.py).
OUTPUT   results/inference_time.csv
RUN      python 30_inference_time.py
"""
import sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn

H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); import common as K
dev = torch.device("cuda")
SRC = (H / "04_train_detector.py").read_text(encoding="utf-8").splitlines()
i0 = next(i for i, l in enumerate(SRC) if l.startswith("# =") and l.rstrip().endswith("model")); i1 = next(i for i, l in enumerate(SRC) if l.startswith("model = ("))
MODEL_SRC = "\n".join(SRC[i0:i1])
def build(arch):
    ns = dict(np=np, torch=torch, nn=nn, Fn=Fn, FS=250, LR=10, SEG=10, NB=100, K=K, a=SimpleNamespace(arch=arch))
    exec(MODEL_SRC, ns)
    return ns[{"eegnet": "EEGNet", "shallow": "ShallowNet", "conformer": "Conformer"}.get(arch, "Net")]().to(dev)

rng = np.random.default_rng(42)
hour = (rng.standard_normal((360, 20, 2500)) * 30).astype(np.float32)          # microvolts, 1 h
rows = []
for arch, label in [("cnn", "CNN"), ("main", "CNN-transformer"), ("eegnet", "EEGNet"), ("shallow", "ShallowConvNet"), ("conformer", "EEG Conformer")]:
    m = build(arch)
    m.load_state_dict(torch.load(H / "runs" / f"tuar+tuev+pm_path-neg{'' if arch == 'main' else '_' + arch}_fold1_run1" / "model.pt",
                                 map_location=dev, weights_only=True)); m.eval()
    ts = []
    with torch.no_grad():
        for r in range(55):
            torch.cuda.synchronize(); t = time.perf_counter(); n = 0
            for b in range(0, 360, 32):
                with torch.autocast("cuda", dtype=torch.bfloat16): z = m(torch.from_numpy(np.arcsinh(hour[b:b + 32] / 10.0)).to(dev))
                p = torch.sigmoid(z.float()).cpu().numpy()
                s = p[..., 5] * (1 - p[..., 6]) ** 0.5; n += s.size
            if r >= 5: ts.append(time.perf_counter() - t)
    assert n == 360 * 10 * 20, n
    rows.append(dict(arch=label, params=sum(q.numel() for q in m.parameters()), median_s=np.median(ts), min_s=min(ts), max_s=max(ts)))
d = pd.DataFrame(rows); d.to_csv(H / "results" / "inference_time.csv", index=False)
print(torch.cuda.get_device_name(0)); print(d.to_string(index=False))
