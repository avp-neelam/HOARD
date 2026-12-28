"""H1-H3 comparisons at 5% labels (PREREG amendment 4; exploratory). Same arms, statistics and intervals as analyze_confirm.py;
only the budget differs, and it applies to all three comparisons. --budget 0.1 on the held-out dirs reproduces the H1/H2 numbers.
  python experiments/analyze_budget5.py --synth <dir> --real <dir> --out <dir> [--budget 0.05]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from analyze_confirm import ARMS, interval, strata
from analyze_mixture import load, table

TESTS = [("H1", a, o, .975) for a in ARMS for o in ("sup-all-x3", "sup-all")] + [("H2", a, "rule", .975) for a in ARMS] + \
    [("H3", "mix-val", "val-select", .95)] + [("reported", a, "scratch", .95) for a in ARMS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True); ap.add_argument("--real", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--budget", type=float, default=0.05)
    a = ap.parse_args()
    P = {"synthetic": table(load([a.synth]))[0], "real": table(load([a.real]))[0]}
    rows, per = [], []
    for test, arm, other, level in TESTS:
        for dom, p in P.items():
            s = strata(p, arm, other, a.budget, dom == "real")
            m, lo, hi = interval(list(s.values()), level)
            r = dict(test=test, arm=arm, minus=other, domain=dom, diff=m, lo=lo, hi=hi, level=level, n=sum(map(len, s.values())))
            if dom == "real":
                q = [dict(test=test, arm=arm, minus=other, dataset=t, **dict(zip(("diff", "lo95", "hi95"), interval([v], .95)))) for t, v in s.items()]
                per += q; r.update(ahead=sum(x["diff"] > 0 for x in q), clearly=sum(x["lo95"] > 0 for x in q), datasets=len(q))
            rows.append(r)
    R = pd.DataFrame(rows)
    ok = R.assign(ok=R.lo > 0).groupby(["test", "arm", "minus"]).ok.all()
    V = {h: {arm: bool(ok[h][arm].all()) for arm in ok[h].index.unique("arm")} for h in ("H1", "H2", "H3")}
    V = dict(budget=a.budget, status="exploratory", **{h: dict(met=any(v.values()), arms=v) for h, v in V.items()})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R.round(6).to_csv(out / "comparisons.csv", index=False); pd.DataFrame(per).round(6).to_csv(out / "per_dataset.csv", index=False)
    (out / "verdict.json").write_text(json.dumps(V, indent=1))
    print(R.round(2).to_string(index=False)); print(json.dumps(V))


if __name__ == "__main__":
    main()
