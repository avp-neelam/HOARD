"""Tests on eight fresh real datasets (PREREG amendment 7). Decisions at 10% labels, 98.75% intervals (four questions):
  F1  Pick beats both generalists          val-select - sup-all-x3 and val-select - sup-all, both above 0
  F2  Pick beats the fixed rule            val-select - rule above 0
  F3  scratch belongs among the candidates pick+scratch - val-select and pick+scratch - scratch, both above 0
  F4  the linear probe is as good as Pick  probe - val-select above -MARGIN (non-inferiority)
Mean of the per-dataset means; bootstrap over splits within datasets, as analyze_confirm.py. Also written: all comparisons at 1%, 5% and
10%, per dataset, a t-interval over the dataset means (t_lo, t_hi), and the means without the two datasets from already used sources.
  python experiments/analyze_fresh.py --real results/transfer_eval/fresh_real --scores results/transfer_eval/fresh_scores/*.csv.gz --out outputs/tests/fresh
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

from analyze_confirm import interval, strata
from analyze_mixture import load, table

MARGIN, LEVEL, KEYS, SP = 0.25, 0.9875, ["task", "graph", "budget", "seed"], ["sup-F", "sup-N", "sup-C"]
RELATED = ("amazon-computers", "coauthor-physics")  # same sources as amazon-photo and coauthor-cs
GENERAL = ("sup-all-x3", "sup-all")
PAIRS = [("val-select", o) for o in (*GENERAL, "rule", "scratch", "oracle")] + [("pick+scratch", o) for o in ("val-select", "scratch", *GENERAL, "rule")] + \
    [(c, o) for c in ("probe", "logme") for o in ("val-select", *GENERAL, "rule", "scratch")] + [("rule", o) for o in (*GENERAL, "scratch")] + \
    [("mix-val", o) for o in ("val-select", *GENERAL, "rule", "scratch")] + [(o, "scratch") for o in GENERAL]
TESTS = {"F1": [("val-select", o, 0) for o in GENERAL], "F2": [("val-select", "rule", 0)],
         "F3": [("pick+scratch", "val-select", 0), ("pick+scratch", "scratch", 0)], "F4": [("probe", "val-select", -MARGIN)]}


def chosen(test, crit):
    """Test score of the candidate with the best criterion, ties averaged (as val-select)."""
    m = crit.eq(crit.max(axis=1), axis=0)
    return (test[crit.columns] * m).sum(axis=1, min_count=1) / m.sum(axis=1).replace(0, np.nan)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--real", nargs="+", required=True); ap.add_argument("--scores", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--datasets", type=int, default=8); a = ap.parse_args()
    d = load(a.real); d["graph"] = d.graph.fillna(-1).astype(int); s = pd.concat(map(pd.read_csv, a.scores), ignore_index=True); p = table(d)[0]
    q, r = (x.groupby(KEYS)[["n_train", "majority"]].first() for x in (d, s))
    assert not d.duplicated(KEYS + ["pt_seed", "config"]).any() and not s.duplicated(KEYS + ["pt_seed", "config"]).any()
    assert len(q) == a.datasets * 3 * 10 and len(p) == 3 * len(q) and p[SP + list(GENERAL) + ["mix-val", "scratch"]].notna().all().all(), "incomplete runs"
    assert q.index.equals(r.index) and (q.n_train == r.n_train).all() and np.allclose(q.majority, r.majority), "splits differ"
    wide = lambda x, c: x[x.config.isin(SP)].pivot_table(index=KEYS + ["pt_seed"], columns="config", values=c)[SP].reindex(p.index)
    val = wide(d, "val"); p["pick+scratch"] = chosen(p, val.assign(scratch=d[d.config == "scratch"].groupby(KEYS).val.mean().reindex(p.index.droplevel("pt_seed")).values))
    p["probe"], p["logme"] = chosen(p, wide(s, "probe")), chosen(p, wide(s, "logme"))
    rows, per = [], []
    for b in (.01, .05, .1):
        for x, o in PAIRS:
            st = strata(p, x, o, b, True); m, lo, hi = interval(list(st.values()), .95); _, l, h = interval(list(st.values()), LEVEL)
            mm = np.array([np.nanmean(v) for v in st.values()]); half = student.ppf(.975, len(mm) - 1) * mm.std(ddof=1) / np.sqrt(len(mm))
            per += [dict(budget=b, arm=x, minus=o, dataset=k, **dict(zip(("diff", "lo95", "hi95"), interval([v], .95)))) for k, v in st.items()]
            un = interval([v for k, v in st.items() if k not in RELATED], .95); loo = [np.delete(mm, i).mean() for i in range(len(mm))]
            rows.append(dict(budget=b, arm=x, minus=o, diff=m, lo95=lo, hi95=hi, lo9875=l, hi9875=h, ahead=int((mm > 0).sum()), datasets=len(mm), t_lo=m - half, t_hi=m + half,
                             loo_min=min(loo), loo_max=max(loo), unrelated=un[0], unrelated_lo=un[1], unrelated_hi=un[2]))
    R, D = pd.DataFrame(rows), pd.DataFrame(per); k = R[R.budget == .1].set_index(["arm", "minus"])
    V = {f: dict(holds=all(bool(k.lo9875[x, o] > c) for x, o, c in T), detail={f"{x} - {o} > {c}": [round(float(k.at[(x, o), z]), 4) for z in ("diff", "lo9875", "hi9875")] for x, o, c in T}) for f, T in TESTS.items()}
    M = p.groupby(["task", "budget"]).mean().round(4)
    w = val.eq(val.max(axis=1), axis=0); w = w.div(w.sum(axis=1), axis=0); share = w.groupby(["task", "budget"]).mean().round(3)
    a.out.mkdir(parents=True, exist_ok=True); R.round(6).to_csv(a.out / "comparisons.csv", index=False); D.round(6).to_csv(a.out / "per_dataset.csv", index=False)
    M.to_csv(a.out / "means.csv"); share.to_csv(a.out / "pick_shares.csv"); (a.out / "verdict.json").write_text(json.dumps(V, indent=1))
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 50)
    print(R.round(2).to_string(index=False)); print(D[D.budget == .1].assign(c=D.arm + " - " + D.minus).pivot_table(index="c", columns="dataset", values="diff").round(2).to_string())
    print(M.xs(.1, level="budget").round(1).to_string()); print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
