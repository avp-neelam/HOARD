"""Transferability scores against Pick and the rule (PREREG amendment 6, exploratory). Joins the scores of transfer_scores.py with the
fine-tuned results of the same experts, tasks, splits and pretraining seeds, after checking that the splits are the same.
Writes scores.csv (chosen expert minus each comparator), scores_by_dataset.csv and agreement.csv (accuracy of the choice, seconds).
  python experiments/analyze_scores.py --out results/transfer_analysis/scores
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_confirm import interval, strata
from analyze_mixture import load, table

EV, KEYS, SP = "results/transfer_eval/", ["task", "graph", "budget", "seed"], ["sup-F", "sup-N", "sup-C"]
SCORES = ("logme", "logme_tr", "hscore", "hscore_tr", "probe")
OTHERS = ("val-select", "rule", "sup-all-x3", "sup-all", "scratch")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=Path("results/transfer_analysis/scores")); a = ap.parse_args()
    rows, per, agr = [], [], []
    for dom, k in (("synthetic", "synth"), ("real", "real")):
        d = load([f"{EV}heldout_{k}", f"{EV}budget5_{k}"]); d["graph"] = d.graph.fillna(-1).astype(int); p = table(d)[0]
        s = pd.read_csv(f"{EV}scores_{k}/scores.csv.gz"); q = d.groupby(KEYS)[["n_train", "majority"]].first(); r = s.groupby(KEYS)[["n_train", "majority"]].first()
        assert not s.duplicated(KEYS + ["pt_seed", "config"]).any() and q.index.sort_values().equals(r.index.sort_values()), "tasks or splits differ"
        assert (q.n_train == r.n_train.reindex(q.index)).all() and np.allclose(q.majority, r.majority.reindex(q.index)), "splits differ"
        best = p[SP].eq(p[SP].max(axis=1), axis=0)
        val = d[d.config.isin(SP)].pivot_table(index=KEYS + ["pt_seed"], columns="config", values="val")[SP].reindex(p.index)
        T = {c: s.pivot_table(index=KEYS + ["pt_seed"], columns="config", values=c)[SP].reindex(p.index) for c in SCORES}
        assert all(t.notna().all().all() for c, t in T.items() if c != "probe")
        T["val-select"] = val; prof = d.groupby(KEYS)[["prof_F", "prof_N", "prof_C"]].first().reindex(p.index.droplevel("pt_seed")); T["rule"] = pd.DataFrame(prof.values, p.index, SP)
        for c, t in T.items():
            m = t.eq(t.max(axis=1), axis=0); w = m.div(m.sum(axis=1).replace(0, np.nan), axis=0)
            if c in SCORES:
                p[c] = (p[SP] * w).sum(axis=1, min_count=1)
            view = p.index.get_level_values("task").str[0]; single = p.index.get_level_values("task").str[1].isin(["0", "t"]) if k == "synth" else np.zeros(len(p), bool)
            for b in (.01, .05, .1):
                i = p.index.get_level_values("budget") == b; hit = (w * best).sum(axis=1).where(w.notna().any(axis=1))
                agr.append(dict(domain=dom, budget=b, choice=c, best_on_test=hit[i].mean(), matched=np.nanmean([w.at[x, f"sup-{x[0][0]}"] for x in p.index[i & single]]) if single.any() else np.nan,
                                same_as_pick=(w * val.eq(val.max(axis=1), axis=0).pipe(lambda z: z.div(z.sum(axis=1), axis=0))).sum(axis=1)[i].mean(), missing=int(w.isna().all(axis=1)[i].sum()),
                                **{f"share_{e[-1]}": w.loc[i, e].mean() for e in SP}))
        for b in (.01, .05, .1):
            for c in SCORES:
                for o in OTHERS + tuple(x for x in ("logme",) if x != c):
                    st = strata(p, c, o, b, dom == "real"); m, lo, hi = interval(list(st.values()), .95); r_ = dict(domain=dom, budget=b, choice=c, minus=o, diff=m, lo95=lo, hi95=hi)
                    if dom == "real":
                        x = [dict(budget=b, choice=c, minus=o, dataset=t, **dict(zip(("diff", "lo95", "hi95"), interval([v], .95)))) for t, v in st.items()]; per += x; r_["ahead"] = sum(y["diff"] > 0 for y in x)
                    rows.append(r_)
        print(dom, "median seconds per task and split, three experts: LogME", round(s.groupby(KEYS + ["pt_seed"]).sec_logme.sum().median(), 4), "probe", round(s.groupby(KEYS + ["pt_seed"]).sec_probe.sum().median(), 3))
    a.out.mkdir(parents=True, exist_ok=True); R, D, A = map(pd.DataFrame, (rows, per, agr))
    for n, x in (("scores", R), ("scores_by_dataset", D), ("agreement", A)):
        x.round(6).to_csv(a.out / f"{n}.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    print(R.round(2).to_string(index=False)); print(A.round(3).to_string(index=False))
    print(D[(D.budget == .1) & D.minus.isin(["val-select", "rule", "scratch"]) & (D.choice == "logme")].pivot_table(index="dataset", columns="minus", values="diff").round(2).to_string())


if __name__ == "__main__":
    main()
