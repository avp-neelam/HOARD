"""Exploratory table for the gate variants (the pre-registered tests H1-H3 are in analyze_confirm.py): learned gate over the F/N/C specialists. Paired per task, split and pretraining seed:
mix-learn minus generalist (sup-all; sup-all x3 when present), rule (the specialist argmax prof_F/N/C), uniform average
(mix-avg), per-node gate (mix-node), oracle specialist (best of sup-F/N/C on test) and scratch. Accuracy x100.
Synthetic: mean over split and pretraining seeds per graph, 95% bootstrap over graphs, by teacher group.
Real: per dataset, mean over pretraining seeds per split, mean +- SE over splits.
  python experiments/analyze_mixture.py [--ref=mix-val] results/transfer_eval/mixture_dev [more result dirs, paired]
"""
import glob
import sys

import numpy as np
import pandas as pd

GROUP = {"F0": "MLP", "N0": "MLP", "C0": "MLP", "Ft": "tree", "Nt": "tree", "Ct": "tree", "FN": "mixed", "NC": "mixed"}


def load(paths):
    d = pd.concat(pd.read_csv(f) for p in paths for f in glob.glob(f"{p}/*.csv*"))
    d = d[d["mode"] == "ft"].copy()
    d.loc[d.ckpt.astype(str).str.contains("_x3_"), "config"] = "sup-all-x3"
    return d


def table(d):
    keys = ["task", "graph", "budget", "seed"]
    sc = d[d.config == "scratch"].groupby(keys).test.mean()
    p = d[d.config != "scratch"].pivot_table(index=keys + ["pt_seed"], columns="config", values="test", aggfunc="mean")
    prof = d.groupby(keys)[["prof_F", "prof_N", "prof_C"]].first()
    ok = prof.notna().any(axis=1)  # the profile is missing when a split leaves too few labels for the probe
    pick = prof[ok].fillna(-np.inf).idxmax(axis=1).str[-1].map(lambda v: f"sup-{v}")
    p = p.join(pick.rename("pick"), on=keys)
    p["rule"] = [r[r["pick"]] if isinstance(r["pick"], str) else np.nan for _, r in p.iterrows()]
    p["oracle"] = p[["sup-F", "sup-N", "sup-C"]].max(axis=1)
    sp = d[d.config.isin(["sup-F", "sup-N", "sup-C"])]
    va = sp.pivot_table(index=keys + ["pt_seed"], columns="config", values="val", aggfunc="mean")[["sup-F", "sup-N", "sup-C"]]
    tie = va.eq(va.max(axis=1), axis=0)  # validation-selected specialist; ties share the average
    p["val-select"] = (p[["sup-F", "sup-N", "sup-C"]] * tie).sum(axis=1) / tie.sum(axis=1)
    p = p.drop(columns="pick").astype(float)
    p["scratch"] = sc.reindex(p.index.droplevel("pt_seed")).values
    return p * 100, None


REF = "mix-learn"


def main(paths):
    d = load(paths)
    p, gate = table(d)
    ref = REF
    others = [c for c in ["mix-learn", "val-select", "sup-all", "sup-all-x3", "rule", "mix-avg", "mix-node", "mix-val", "mix-frz", "oracle", "scratch"] if c in p and c != ref]
    diff = pd.concat({o: p[ref] - p[o] for o in others}, axis=1)
    out = []
    real = d.kind.iloc[0] == "real"
    for budget in sorted(d.budget.unique()):
        db = diff.xs(budget, level="budget")
        groups = [(t, [t]) for t in sorted(db.index.get_level_values("task").unique())] if real else \
            [("all", list(GROUP))] + [(g, [k for k, v in GROUP.items() if v == g]) for g in ("MLP", "tree", "mixed")]
        for name, tasks in groups:
            x = db[db.index.get_level_values("task").isin(tasks)]
            row = dict(budget=budget, group=name, acc=round(p[ref].xs(budget, level="budget")[lambda s: s.index.get_level_values("task").isin(tasks)].mean(), 2))
            if real:
                per = x.groupby("seed").mean()
                row["n"] = len(per)
                for o in others:
                    row[o] = f"{per[o].mean():+.2f} ± {per[o].std() / np.sqrt(len(per)):.2f}"
            else:
                per = x.groupby(["task", "graph"]).mean()
                row["n"] = len(per)
                for o in others:
                    v = per[o].dropna().values
                    boot = v[np.random.default_rng(0).integers(0, len(v), (10_000, len(v)))].mean(1)  # as analyze_confirm.py: order-independent
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    row[o] = f"{v.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"
            out.append(row)
    out = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(f"{ref} minus each comparator (accuracy points)\n", out.to_string(index=False))
    for g in [c for c in ("mix-learn", "mix-val", "mix-frz") if c in p]:
        gw = d[d.config == g].groupby(["task", "budget"])[["gate_F", "gate_N", "gate_C"]].mean()
        print(f"\n{g} gate weights (mean over graphs, splits, seeds)")
        print(gw.round(2).unstack("budget").to_string())
    out.to_csv(f"{paths[0]}_h6.csv", index=False)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0].startswith("--ref="):
        REF = args.pop(0).split("=", 1)[1]
    main(args)
