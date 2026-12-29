"""Both sets of eight real datasets together, 10% labels (exploratory; PREREG amendment 7 tests the second set alone). The unit is the dataset:
mean over dataset means with a 95% t-interval, for the first eight, the fresh eight and all 16. Reads the per-dataset files of the frozen analyses.
  python experiments/analyze_pooled.py --out outputs/tests/fresh
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

R = Path("results/transfer_analysis")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    x = pd.concat([pd.read_csv(R / "confirm_heldout/per_dataset.csv"), pd.read_csv(R / "posthoc/routing_by_dataset.csv").query("arm == 'pick+scratch'"),
                   pd.read_csv(R / "scores/scores_by_dataset.csv").rename(columns={"choice": "arm"})])
    old, new = (d[np.isclose(d.budget, .1)].set_index(["arm", "minus", "dataset"])["diff"] for d in (x, pd.read_csv(R / "fresh/per_dataset.csv")))
    rows = []
    for arm, o in (("val-select", "sup-all-x3"), ("val-select", "sup-all"), ("val-select", "rule"), ("val-select", "scratch"), ("pick+scratch", "val-select"), ("pick+scratch", "scratch"), ("probe", "val-select"), ("probe", "rule"), ("probe", "scratch"), ("mix-val", "val-select")):
        A, B = old[arm, o], new[arm, o]; assert len(A) == len(B) == 8 and not set(A.index) & set(B.index)
        for n, v in (("first", A.values), ("fresh", B.values), ("all", np.concatenate([A, B]))):
            h = student.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); rows.append(dict(arm=arm, minus=o, datasets=n, n=len(v), diff=v.mean(), t_lo=v.mean() - h, t_hi=v.mean() + h, ahead=int((v > 0).sum())))
    d = pd.DataFrame(rows).round(6); a.out.mkdir(parents=True, exist_ok=True); d.to_csv(a.out / "pooled.csv", index=False); print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
