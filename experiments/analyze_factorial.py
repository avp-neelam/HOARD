"""A1 (docs/PREREG.md): information source vs graph family, from the factorial checkpoints (expF: sup-{F,N,C} pretrained on
community = sbm/hsbm or hub-spatial = pa/geo graphs only). Per task: dV = matched view - mean of the other two views (same
family), dP = matched family - other family (same view), key = matched view on the OTHER family - mismatched views on
the matching family. Accuracy x100, averaged over pretraining seeds; 95% bootstrap over graphs.
  python experiments/analyze_factorial.py results/transfer_eval/heldout_factorial <out.csv>
"""
import glob
import sys

import numpy as np
import pandas as pd

FAM = {"sbm": "community", "hsbm": "community", "pa": "hub-spatial", "geo": "hub-spatial"}
OTHER = {"community": "hub-spatial", "hub-spatial": "community"}


def boot(x, rng, n=2000):
    x = np.asarray(x); return np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)], [2.5, 97.5])


def main(path, dest):
    d = pd.concat(pd.read_csv(f) for f in glob.glob(f"{path}/*.csv*"))
    d = d[d["mode"] == "ft"]
    ck = d.ckpt.str.extract(r"sup-([FNC])_sage_([a-z-]+)_s\d")
    d = d.assign(cv=ck[0], cf=ck[1]).dropna(subset=["cv"])
    d["fam"] = d.structure.map(FAM)
    acc = d.groupby(["teacher", "task", "graph", "budget", "seed", "fam", "cv", "cf"]).test.mean().mul(100).unstack(["cv", "cf"])
    rows = []
    for (teacher, task, graph, budget, seed, fam), r in acc.iterrows():
        v, o = task[0], OTHER[fam]
        others = [u for u in "FNC" if u != v]
        dV = r[(v, fam)] - np.mean([r[(u, fam)] for u in others])
        dP = r[(v, fam)] - r[(v, o)]
        key = r[(v, o)] - np.mean([r[(u, fam)] for u in others])
        rows.append(dict(teacher=teacher, view=v, fam=fam, graph=graph, budget=budget, dV=dV, dP=dP, diff=dV - dP, key=key))
    t = pd.DataFrame(rows).groupby(["teacher", "view", "fam", "graph", "budget"])[["dV", "dP", "diff", "key"]].mean().reset_index()
    rng = np.random.default_rng(0)
    out = []
    for (teacher, budget), g in t.groupby(["teacher", "budget"]):
        for view in ["all", "F", "N", "C"]:
            gg = g if view == "all" else g[g.view == view]
            gg = gg.groupby(["view", "fam", "graph"]).mean(numeric_only=True)  # one value per task graph
            row = dict(teacher=teacher, budget=budget, view=view, graphs=len(gg))
            for m in ["dV", "dP", "diff", "key"]:
                lo, hi = boot(gg[m].values, rng)
                row[m] = round(gg[m].mean(), 2); row[m + "_ci"] = f"[{lo:.2f}, {hi:.2f}]"
            out.append(row)
    out = pd.DataFrame(out)
    print(out.to_string(index=False))
    out.to_csv(dest, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
