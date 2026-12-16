import glob, sys
from pathlib import Path
import pandas as pd
pd.set_option("display.width", 260)
H = Path(__file__).resolve().parent
rows = []
for f in sorted(glob.glob(str(H / "runs" / "*" / "metrics.csv"))):
    if "SMOKE" in f: continue
    r = pd.read_csv(f); r.insert(0, "cfg", Path(f).parent.name); rows.append(r)
for f in sorted(glob.glob(str(H / "runs_lgbm" / "*" / "metrics.csv"))):
    r = pd.read_csv(f); r.insert(0, "cfg", "LGBM " + Path(f).parent.name); rows.append(r)
R = pd.concat(rows, ignore_index=True)
R = R[~((R.cfg.str.startswith("LGBM") == False) & R.score.str.startswith("energy") & ~R.cfg.str.contains("tuar_path-none"))]
R.to_csv(H / "results" / "summary_fold1.csv", index=False)
c = ["cfg", "dataset", "score", "AUROC art vs clean", "AUROC art vs path", "FPR clean @sens80", "FPR path @sens80",
     "AUROC EYEM", "AUROC CHEW", "AUROC MUSC", "AUROC ELEC", "AUROC SHIV", "AUROC PATH head path vs rest"]
for ds in ["tuar", "tuev", "pm"]:
    print(f"\n===== {ds}"); print(R[R.dataset == ds][[x for x in c if x in R]].round(3).to_string(index=False))
