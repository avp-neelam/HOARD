"""A4c (docs/PREREG.md): at matched difficulty. On the difficulty-matched subgraphs (real edges/features, labels Fd/Nd/Cd matched to the
real labels in classes, imbalance and scratch normalized gain; R = real labels): per subgraph and view v whose matching
succeeded, gain(sup-v on vd labels) - max over checkpoints of gain(ckpt on R labels); gains = ft minus scratch, x100,
mean over pretraining and split seeds. 95% bootstrap over subgraph-view pairs. Also reported over all pairs.
  python experiments/analyze_matched.py results/transfer_eval/heldout_semireal_v4 data/semireal_test_v4 <out.csv>
"""
import glob
import json
import sys

import numpy as np
import pandas as pd


def main(path, meta_dir, dest):
    metas = []
    for f in sorted(glob.glob(f"{meta_dir}/*-[0-9][0-9][0-9].meta.json")):
        metas += json.load(open(f))
    d = pd.concat(pd.read_csv(f) for f in glob.glob(f"{path}/*.csv*"))
    d = d[d["mode"] == "ft"]
    st = d.groupby("graph").structure.first()
    assert all(st[i] == metas[i]["structure"] for i in st.index), "graph index does not line up with meta order"
    acc = d.groupby(["task", "graph", "budget", "seed", "config"]).test.mean().mul(100).unstack("config")
    gain = acc.drop(columns="scratch").sub(acc["scratch"], axis=0).groupby(["task", "graph", "budget"]).mean()
    rng = np.random.default_rng(0)
    rows = []
    for budget in sorted(d.budget.unique()):
        best_R = gain.xs(("R", budget), level=("task", "budget")).max(axis=1)  # best checkpoint on real labels
        recs = []
        for v in "FNC":
            g = gain.xs((v + "d", budget), level=("task", "budget"))[f"sup-{v}"]
            for i in g.index:
                recs.append(dict(view=v, graph=i, dataset=metas[i]["dataset"], matched=bool(metas[i]["teachers"][v + "d"]["matched"]),
                                 synth=g[i], bestR=best_R[i], diff=g[i] - best_R[i]))
        r = pd.DataFrame(recs)
        for sub, rr in [("matched pairs", r[r.matched]), ("all pairs", r)] + [(f"matched, {ds}", r[r.matched & (r.dataset == ds)]) for ds in sorted(r.dataset.unique())]:
            if len(rr) < 3:
                rows.append(dict(budget=budget, subset=sub, pairs=len(rr))); continue
            x = rr["diff"].values
            lo, hi = np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)], [2.5, 97.5])
            rows.append(dict(budget=budget, subset=sub, pairs=len(rr), synth_gain=round(rr.synth.mean(), 2),
                             best_real_gain=round(rr.bestR.mean(), 2), diff=round(x.mean(), 2), ci=f"[{lo:.2f}, {hi:.2f}]"))
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(dest, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
