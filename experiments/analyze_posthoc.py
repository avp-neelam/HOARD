"""Post hoc checks on the held-out runs (2026-12-29, after every held-out result had been seen). No new runs, no verdict changes.
Writes to --out (default results/transfer_analysis/posthoc/):
  symmetric.csv   A4c with the SAME checkpoint selection on teacher and real labels (the pre-registered test compares the
                  matched expert with the best of eight checkpoints on test data). 95% bootstrap over subgraph-view pairs, and
                  over whole subgraphs (lo_g, hi_g). *_before: the same pairs with teacher labels before difficulty matching. symmetric_by_dataset.csv: matched pairs, 10% labels.
  routing.csv     other ways to route: "top2" fine-tunes the rule's two best experts and picks on validation; "pick+scratch"
                  adds the scratch model to PICK's candidates. routing_by_dataset.csv: against scratch.
  mixed.csv       PICK and GATE against the generalists on the two mixed problems (50 graphs each).
  cost.csv        wall-clock of one fine-tuning run relative to a scratch run of the same task, budget and split.
  python experiments/analyze_posthoc.py [--out <folder>] [--meta data/semireal_test_v4]
Which pairs met their difficulty target is read from the released matched_pairs.csv. --meta rebuilds that file from the relabeled
subgraphs (scripts/01_data.sh relabel).
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT); sys.path.insert(0, str(ROOT / "experiments"))
from analyze_confirm import interval, strata  # noqa: E402
from analyze_mixture import load, table  # noqa: E402

PH, EV = Path("results/transfer_analysis/posthoc"), "results/transfer_eval/"
SP, KEYS, BUDGETS = ["sup-F", "sup-N", "sup-C"], ["task", "graph", "budget", "seed"], (.01, .05, .1)


def picked(test, val):
    """Test score of the candidate with the best validation score, ties averaged (as val-select)."""
    t = val.eq(val.max(axis=1), axis=0)
    return (test[val.columns] * t).sum(axis=1, min_count=1) / t.sum(axis=1).replace(0, np.nan)


def symmetric(meta):
    d, d1 = load([EV + "heldout_semireal_v4"]), load([EV + "heldout_semireal_v1"]); st = d.groupby("graph").structure.first(); f = PH / "matched_pairs.csv"
    if meta:
        m = [x for p in sorted(glob.glob(f"{meta}/*-[0-9][0-9][0-9].meta.json")) for x in json.load(open(p))]
        assert len(m) == len(st) and all(st[i] == m[i]["structure"] for i in st.index), "graph index does not line up with meta order"
        pd.DataFrame([dict(graph=i, dataset=x["dataset"], view=v, matched=bool(x["teachers"][v + "d"]["matched"])) for i, x in enumerate(m) for v in "FNC"]).to_csv(f, index=False)
    pairs = pd.read_csv(f)
    assert st.equals(d1.groupby("graph").structure.first()) and d.groupby("graph").n.first().equals(d1.groupby("graph").n.first()), "v1 and v4 subgraphs differ"
    d = pd.concat([d, d1[d1.task != "R"]], ignore_index=True)  # adds the same subgraphs' teacher labels BEFORE matching (F0, N0, C0)
    m = d[d.config != "scratch"].groupby(KEYS + ["config"])[["test", "val"]].mean()
    gain = m.test.unstack().sub(d[d.config == "scratch"].groupby(KEYS).test.mean(), axis=0) * 100; val = m.val.unstack()
    mean = lambda s: s.groupby(["task", "graph", "budget"]).mean()
    g = mean(gain)
    est = {"best of 8, test": g.max(axis=1), "best of 3 experts, test": g[SP].max(axis=1),
           "best of 8, validation": mean(picked(gain, val)), "best of 3 experts, validation": mean(picked(gain, val[SP]))}
    matched = pd.concat([g.xs(v + "d", level="task")[f"sup-{v}"] for v in "FNC"] + [g.xs(v + "0", level="task")[f"sup-{v}"] for v in "FNC"], keys=[v + "d" for v in "FNC"] + [v + "0" for v in "FNC"], names=["task"])
    rows, per = [], []
    for b in (.01, .1, 1.):
        for sub, q in (("matched pairs", pairs[pairs.matched]), ("matched pairs without actor", pairs[pairs.matched & (pairs.dataset != "actor")]), ("all pairs", pairs)):
            for sel, t, r in [("pre-registered", matched, est["best of 8, test"])] + [(k, s, s) for k, s in est.items()]:
                T = np.array([t[(v + "d", i, b)] for v, i in zip(q["view"], q.graph)]); R = np.array([r[("R", i, b)] for i in q.graph]); x = T - R
                B0 = t.reindex([(v + "0", i, b) for v, i in zip(q["view"], q.graph)]).values; _, bl, bh = interval([B0 - R], .95)
                a = pd.Series(x).groupby(q.graph.values).agg(["sum", "size"]).values
                z = a[np.random.default_rng(0).integers(0, len(a), (10_000, len(a)))].sum(1); lo, hi = np.percentile(z[:, 0] / z[:, 1], [2.5, 97.5])
                _, l, h = interval([x], .95)
                rows.append(dict(budget=b, subset=sub, selection=sel, pairs=len(q), teacher=T.mean(), real=R.mean(), diff=x.mean(), lo95=l, hi95=h, lo_g=lo, hi_g=hi,
                                 n_before=int((~np.isnan(B0)).sum()), teacher_before=np.nanmean(B0), diff_before=np.nanmean(B0 - R), before_lo=bl, before_hi=bh))
                if b == .1 and sub == "matched pairs":
                    per += [dict(selection=sel, dataset=k, pairs=len(y), diff=y.mean()) for k, y in pd.Series(x).groupby(q.dataset.values)]
    old = pd.read_csv("results/transfer_analysis/findings_heldout/a4c.csv").set_index(["budget", "subset"])["diff"]
    for r in rows:  # the pre-registered rows must reproduce the frozen analysis
        assert r["selection"] != "pre-registered" or "without" in r["subset"] or abs(r["diff"] - old[(r["budget"], r["subset"])]) < .006, r
    return pd.DataFrame(rows), pd.DataFrame(per)


def held_out():
    rows, per, mixed, cost = [], [], [], []
    for dom, dirs in (("synthetic", ["heldout_synth", "budget5_synth"]), ("real", ["heldout_real", "budget5_real"])):
        d = load([EV + x for x in dirs]); p = table(d)[0]; real = dom == "real"
        val = d[d.config.isin(SP)].pivot_table(index=KEYS + ["pt_seed"], columns="config", values="val")[SP]
        at = lambda s: s.reindex(p.index.droplevel("pt_seed")).values
        val = val.reindex(p.index); v4 = val.assign(scratch=at(d[d.config == "scratch"].groupby(KEYS).val.mean()))
        p["pick+scratch"] = picked(p, v4)
        prof = at(d.groupby(KEYS)[["prof_F", "prof_N", "prof_C"]].first()); order = np.argsort(-np.nan_to_num(prof, nan=-1), axis=1, kind="stable")
        keep = np.zeros_like(prof, bool); np.put_along_axis(keep, order[:, :2], True, axis=1); keep[np.isnan(prof).all(axis=1)] = False
        p["top2"] = picked(p, val.where(keep))
        for b in BUDGETS:
            for a, o in (("rule", "sup-all"), ("rule", "sup-all-x3"), ("rule", "scratch"), ("top2", "rule"), ("top2", "val-select"), ("top2", "sup-all"), ("top2", "sup-all-x3"), ("top2", "scratch"),
                         ("pick+scratch", "scratch"), ("pick+scratch", "val-select"), ("pick+scratch", "sup-all"), ("pick+scratch", "sup-all-x3")):
                s = strata(p, a, o, b, real); m, lo, hi = interval(list(s.values()), .95)
                r = dict(domain=dom, budget=b, arm=a, minus=o, diff=m, lo95=lo, hi95=hi)
                if real:
                    r.update(zip(("no_tolokers", "no_tolokers_lo", "no_tolokers_hi"), interval([v for k, v in s.items() if k != "tolokers"], .95)))
                    per += [dict(budget=b, arm=a, minus=o, dataset=k, diff=np.nanmean(v)) for k, v in s.items()]
                rows.append(r)
            if not real:
                for t in ("FN", "NC"):
                    q = p.xs((t, b), level=("task", "budget")).groupby("graph").mean()
                    for a, o in (("val-select", "sup-all"), ("val-select", "sup-all-x3"), ("mix-val", "sup-all"), ("mix-val", "sup-all-x3"), ("mix-val", "val-select")):
                        mixed.append(dict(budget=b, task=t, arm=a, minus=o, n=len(q), **dict(zip(("diff", "lo95", "hi95"), interval([(q[a] - q[o]).values], .95)))))
        # paired on task, budget and split; medians, because the first run of every job includes start-up time
        sec = d.groupby(KEYS + ["config"]).sec.median().unstack("config")
        ratio = sec.div(sec.scratch, axis=0).assign(pick=sec[SP].sum(axis=1) / sec.scratch)
        cost += [dict(domain=dom, config=c, seconds=sec[c].median() if c in sec else sec[SP].sum(axis=1).median(), ratio=ratio[c].median()) for c in ("scratch", "sup-all", *SP, "pick", "mix-val", "mix-avg")]
    return map(pd.DataFrame, (rows, per, mixed, cost))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--meta"); ap.add_argument("--out", type=Path, default=PH); a = ap.parse_args(); OUT = a.out; OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    for n, x in zip(("symmetric", "symmetric_by_dataset", "routing", "routing_by_dataset", "mixed", "cost"), (*symmetric(a.meta), *held_out())):
        x.round(6).to_csv(OUT / f"{n}.csv", index=False)
        print(f"\n== {n}\n", (x.pivot_table(index=[c for c in ("selection", "budget", "arm", "minus") if c in x], columns="dataset", values="diff") if "dataset" in x else x).round(2).to_string())
