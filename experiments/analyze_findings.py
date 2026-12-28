"""Confirmatory tests A2, A3, A4a, A4b and A5 of docs/PREREG.md (revision 6). A1: analyze_factorial.py; A4c: analyze_matched.py.

  A2  matched minus mean of mismatched specialists > 0 on at least 2 of 3 views (MLP teachers, 10%), and matched minus the
      random-label control > 0 on the same views
  A3  that alignment gain is smaller under tree teachers: MLP minus tree, mean over the 3 views, > 0
  A4a teacher labels on real subgraphs: matched specialist minus scratch > 0, for each of the 3 views (10%)
  A4b the same subgraphs' real labels: no checkpoint's gain over scratch has its interval above +0.5 (10%)
  A5  matched minus generic AND matched minus mismatched GraphPFN continuation > 0, mean over the targets
95% bootstrap intervals, 10,000 resamples, fixed seed per comparison. A2-A4: over graphs (splits and pretraining seeds averaged
within a graph; A3 resamples a graph with all its tasks, since the views and teachers share graphs). A5: over the 10
splits within each target, then averaged over targets, so it speaks for these targets.

  python experiments/analyze_findings.py a23 results/transfer_eval/heldout_expI --out results/transfer_analysis/findings_heldout
  python experiments/analyze_findings.py a4ab results/transfer_eval/heldout_semireal_v1 --out results/transfer_analysis/findings_heldout
  python experiments/analyze_findings.py a5 --cases amazon-photo=<generic>:<matched>:<mismatched> ... --out <dir>
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_confirm import B, interval



def a23(path, out):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{path}/*.csv*"))], ignore_index=True)
    d = d[(d["mode"] == "ft") & d.task.isin([v + t for v in "FNC" for t in "0t"])]
    p = d.groupby(["budget", "task", "graph", "seed", "config"]).test.mean().mul(100).unstack("config")
    p = p.groupby(["budget", "task", "graph"]).mean()
    rows, gam = [], []
    for (budget, task), x in p.groupby(["budget", "task"]):
        v, x = task[0], x.droplevel(["budget", "task"])
        m, mis = x[f"sup-{v}"], x[[f"sup-{o}" for o in "FNC" if o != v]].mean(axis=1)
        gam.append(pd.DataFrame(dict(budget=budget, view=v, tree=task[1] == "t", graph=x.index, g=(m - mis).values)))
        for name, y in dict(align=m - mis, vs_random=m - x["random"], spec=m - x["sup-all"], trans=m - x["scratch"]).items():
            rows.append((budget, task, name, len(y), *interval([y.values], .95)))
        for c in x.columns.drop("scratch"):
            rows.append((budget, task, f"{c} - scratch", len(x), *interval([(x[c] - x["scratch"]).values], .95)))
    R = pd.DataFrame(rows, columns=["budget", "task", "gain", "graphs", "diff", "lo95", "hi95"])
    gam, a3 = pd.concat(gam), []
    for budget, g in gam.groupby("budget"):
        w = g.pivot_table(index="graph", columns=["tree", "view"], values="g")  # graph x 6 tasks, NaN where not drawn
        a, sgn = w.values, np.where(w.columns.get_level_values("tree"), -1, 1)
        ok, a0 = ~np.isnan(a), np.nan_to_num(a)
        i = np.random.default_rng(0).integers(0, len(a), (B, len(a)))
        mean = a0[i].sum(1) / ok[i].sum(1)
        bt = (mean * sgn).sum(1) / 3
        pt = (a0.sum(0) / ok.sum(0) * sgn).sum() / 3
        a3.append((budget, len(a), pt, *np.percentile(bt, [2.5, 97.5])))
    A3 = pd.DataFrame(a3, columns=["budget", "graphs", "diff", "lo95", "hi95"])
    lo = R[R.budget == .1].set_index(["task", "gain"]).lo95
    views = {v: dict(align=bool(lo[v + "0", "align"] > 0), vs_random=bool(lo[v + "0", "vs_random"] > 0)) for v in "FNC"}
    V = dict(A2=dict(holds=sum(all(x.values()) for x in views.values()) >= 2, views=views),
             A3=dict(holds=bool(A3[A3.budget == .1].lo95.iloc[0] > 0)))
    R.round(4).to_csv(out / "a2_gains.csv", index=False); A3.round(4).to_csv(out / "a3.csv", index=False)
    (out / "verdict_a23.json").write_text(json.dumps(V, indent=1))
    print(R[R.gain.isin(["align", "vs_random", "spec", "trans"])].round(2).to_string(index=False))
    s = R[R.gain.str.endswith("- scratch")]
    print("\ngain over scratch\n", s.pivot(index=["budget", "task"], columns="gain", values="diff").round(2).to_string())
    print("\nA3\n", A3.round(2).to_string(index=False)); print(json.dumps(V))


def a4ab(path, out):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{path}/*.csv*"))], ignore_index=True)
    d = d[(d["mode"] == "ft") & d.task.isin(["F0", "N0", "C0", "R"])]
    d["dataset"] = d.structure.str.replace("real:", "", regex=False)
    p = d.groupby(["budget", "task", "dataset", "graph", "seed", "config"]).test.mean().mul(100).unstack("config")
    p = p.groupby(["budget", "task", "dataset", "graph"]).mean()
    g = p.drop(columns="scratch").sub(p["scratch"], axis=0)
    rows = []
    for (budget, task), x in g.groupby(["budget", "task"]):
        for ds in ["all"] + sorted(x.index.unique("dataset")):
            y = x if ds == "all" else x.xs(ds, level="dataset")
            rows += [(budget, task, ds, c, len(y), *interval([y[c].values], .95)) for c in y.columns]
    R = pd.DataFrame(rows, columns=["budget", "task", "dataset", "ckpt", "subgraphs", "gain", "lo95", "hi95"])
    q = R[(R.budget == .1) & (R.dataset == "all")].set_index(["task", "ckpt"]).lo95
    a = {v: bool(q[v + "0", f"sup-{v}"] > 0) for v in "FNC"}
    b = {c: bool(lo > .5) for c, lo in q["R"].items()}
    V = dict(A4a=dict(holds=all(a.values()), views=a), A4b=dict(holds=not any(b.values()), above_half_point=b))
    R.round(4).to_csv(out / "a4ab.csv", index=False); (out / "verdict_a4ab.json").write_text(json.dumps(V, indent=1))
    A = R[R.dataset == "all"].drop(columns="dataset")
    print(A[[t == "R" or c == f"sup-{t[0]}" for t, c in zip(A.task, A.ckpt)]].round(2).to_string(index=False))
    r = R[(R.budget == .1) & (R.dataset != "all") & (R.task == "R")]
    print("\nreal labels, 10%, gain by dataset\n", r.pivot(index="dataset", columns="ckpt", values="gain").round(2).to_string())
    m = R[(R.budget == .1) & (R.dataset != "all") & (R.ckpt == "sup-" + R.task.str[0])]
    print("\nteacher labels, 10%, matched gain by dataset\n", m.pivot(index="dataset", columns="task", values="gain").round(2).to_string())
    print(json.dumps(V))


def a5(cases, out):
    vals = {}
    for c in cases:
        ds, dirs = c.split("=")
        for arm, n in zip(("generic", "matched", "mismatched"), dirs.split(":")):
            x = pd.read_csv(f"results/graphpfn_eval/{n}/scores.csv")
            x = x[x.dataset == ds].set_index("seed").value
            assert len(x) == 10 and x.index.is_unique and x.notna().all(), (ds, arm)
            vals[ds, arm] = x * (100 if x.max() <= 1 else 1)
    T = pd.DataFrame(vals); rows = []
    for o in ("generic", "mismatched"):
        s = {ds: (T[ds]["matched"] - T[ds][o]) for ds in T.columns.levels[0]}
        for ds, y in s.items():
            rows.append((ds, "matched - " + o, *interval([y.values], .95), y.std(ddof=1) / np.sqrt(len(y)), int((y > 0).sum()), len(y)))
        rows.append(("average", "matched - " + o, *interval([y.values for y in s.values()], .95), np.nan, np.nan, 10 * len(s)))
    for ds in T.columns.levels[0]:
        y = T[ds]["mismatched"] - T[ds]["generic"]
        rows.append((ds, "mismatched - generic", *interval([y.values], .95), y.std(ddof=1) / np.sqrt(len(y)), int((y > 0).sum()), len(y)))
    R = pd.DataFrame(rows, columns=["target", "comparison", "diff", "lo95", "hi95", "se", "splits_ahead", "splits"])
    avg = R[R.target == "average"].set_index("comparison").lo95 > 0
    V = dict(A5=dict(holds=bool(avg.all()), detail={k: bool(v) for k, v in avg.items()}))
    T.round(4).to_csv(out / "a5_scores.csv"); R.round(4).to_csv(out / "a5.csv", index=False)
    (out / "verdict_a5.json").write_text(json.dumps(V, indent=1))
    print(T.mean().round(2).to_string()); print(R.round(2).to_string(index=False)); print(json.dumps(V))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["a23", "a4ab", "a5"]); ap.add_argument("path", nargs="?")
    ap.add_argument("--cases", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    a5(a.cases, out) if a.what == "a5" else {"a23": a23, "a4ab": a4ab}[a.what](a.path, out)
