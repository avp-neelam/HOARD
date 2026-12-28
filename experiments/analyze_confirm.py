"""Primary tests H1-H3 of docs/PREREG.md (revision 6). Works on dev (rehearsal) and held-out results alike.

  H1  task-driven choice beats the generalist   10% labels, each arm minus sup-all-x3 AND minus sup-all
  H2  task-driven choice beats the rule         10% labels, each arm minus rule
  H3  the gate beats best-validation picking     1% labels, mix-val minus val-select

Task-driven choice = two arms, val-select and mix-val. "Either arm" is two chances, so H1 and H2 use 97.5% intervals per
arm (Bonferroni) and hold if at least one arm passes every comparison in both domains; H3 is one test at 95%.
Domains: synthetic = mean over graphs (bootstrap over graphs; splits and pretraining seeds averaged within a graph);
real = mean of the per-dataset means (bootstrap over splits within each dataset, so it speaks for these datasets).
Every interval has its own fixed-seed generator: the numbers do not depend on which comparisons are run together.

  python experiments/analyze_confirm.py --synth <dirs> --real <dirs> --out results/transfer_analysis/confirm_dev
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_mixture import load, table

ARMS = ("val-select", "mix-val")
COMPARATORS = ("sup-all-x3", "sup-all", "rule", "val-select", "mix-learn", "mix-avg", "mix-node", "oracle", "scratch")
B = 10_000


def interval(cells, level):
    """cells: list of 1-d arrays (one per stratum). Point = mean of stratum means; bootstrap resamples within strata."""
    cells = [np.asarray(c, float)[~np.isnan(c)] for c in cells]
    rng = np.random.default_rng(0)
    boot = np.mean([c[rng.integers(0, len(c), (B, len(c)))].mean(1) for c in cells], axis=0)
    a = 100 * (1 - level) / 2
    lo, hi = np.percentile(boot, [a, 100 - a])
    return float(np.mean([c.mean() for c in cells])), float(lo), float(hi)


def strata(p, arm, other, budget, real):
    d = (p[arm] - p[other]).xs(budget, level="budget")
    if real:
        s = d.groupby(["task", "seed"]).mean()
        return {t: s.xs(t, level="task").values for t in s.index.get_level_values("task").unique()}
    return {"synthetic": d.groupby(["task", "graph"]).mean().values}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", nargs="+", required=True); ap.add_argument("--real", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {"synthetic": table(load(a.synth))[0], "real": table(load(a.real))[0]}
    rows, per = [], []
    for dom, p in P.items():
        for budget in (0.01, 0.1):
            for arm in ARMS:
                for o in COMPARATORS:
                    if o == arm or o not in p:
                        continue
                    s = strata(p, arm, o, budget, dom == "real")
                    m, lo, hi = interval(list(s.values()), 0.95)
                    _, lo2, hi2 = interval(list(s.values()), 0.975)
                    r = dict(domain=dom, budget=budget, arm=arm, minus=o, diff=m, lo95=lo, hi95=hi, lo975=lo2, hi975=hi2,
                             n=sum(len(v) for v in s.values()))
                    if dom == "real":
                        for t, v in s.items():
                            mm, l, h = interval([v], 0.95)
                            per.append(dict(dataset=t, budget=budget, arm=arm, minus=o, diff=mm, lo95=l, hi95=h, n=len(v)))
                        q = [x for x in per if (x["budget"], x["arm"], x["minus"]) == (budget, arm, o)]
                        r.update(ahead=sum(x["diff"] > 0 for x in q), clearly_ahead=sum(x["lo95"] > 0 for x in q), datasets=len(q))
                    rows.append(r)
    R, D = pd.DataFrame(rows), pd.DataFrame(per)

    def passes(arm, o, budget, col):
        x = R[(R.arm == arm) & (R.minus == o) & (R.budget == budget)]
        assert set(x.domain) == {"synthetic", "real"}, (arm, o, budget)
        return {d: bool(v > 0) for d, v in zip(x.domain, x[col])}

    V = {}
    for h, others in (("H1", ("sup-all-x3", "sup-all")), ("H2", ("rule",))):
        det = {arm: {o: passes(arm, o, 0.1, "lo975") for o in others} for arm in ARMS}
        V[h] = dict(holds=any(all(all(c.values()) for c in x.values()) for x in det.values()), detail=det)
    c = passes("mix-val", "val-select", 0.01, "lo95")
    V["H3"] = dict(holds=all(c.values()), detail=c)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R.round(6).to_csv(out / "comparisons.csv", index=False); D.round(6).to_csv(out / "per_dataset.csv", index=False)
    (out / "verdict.json").write_text(json.dumps(V, indent=1))
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 500)
    print(R.round(2).to_string(index=False)); print(D[D.minus.isin(["sup-all-x3", "sup-all", "rule", "val-select", "scratch"])].round(2).to_string(index=False)); print(json.dumps(V, indent=1))


if __name__ == "__main__":
    main()
