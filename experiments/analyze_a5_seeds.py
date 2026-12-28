"""A5 with several training seeds (PREREG amendment 5; exploratory). The unit is the training seed: per seed, the paired difference is
averaged over the 10 splits and then the 2 targets; mean and 95% t-interval over seeds (df = seeds - 1). Seed 0 is the original
confirmatory run, already seen, so the new seeds are also reported alone. A comparison is "supported" if the interval over all seeds
is above 0 and the mean of the new seeds alone is above 0.
  python experiments/analyze_a5_seeds.py --seeds 0 1 2 3 4 --out results/transfer_analysis/a5_seeds
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as tdist

TARGETS = ("amazon-photo", "lastfm-asia")


def scores(ds, arm, s):
    n = ("heldout_generic" if arm == "generic" else f"heldout_{ds}_{arm}") + (f"_s{s}" if s else "")
    x = pd.read_csv(f"results/graphpfn_eval/{n}/scores.csv")
    x = x[x.dataset == ds].set_index("seed").value.sort_index()
    assert len(x) == 10 and x.index.is_unique and x.notna().all(), (ds, arm, s)
    return x * (100 if x.max() <= 1 else 1)


def stat(v):
    v = np.asarray(v, float); m = v.mean()
    if len(v) < 2:
        return dict(diff=m, lo95=np.nan, hi95=np.nan, sd=np.nan, ahead=int((v > 0).sum()), seeds=len(v))
    h = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return dict(diff=m, lo95=m - h, hi95=m + h, sd=v.std(ddof=1), ahead=int((v > 0).sum()), seeds=len(v))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = {(d, arm, s): scores(d, arm, s) for d in TARGETS for arm in ("generic", "matched", "mismatched") for s in a.seeds}
    rows, V = [], {}
    for x, o in (("matched", "generic"), ("matched", "mismatched"), ("mismatched", "generic")):
        D = pd.DataFrame({d: {s: (S[d, x, s] - S[d, o, s]).mean() for s in a.seeds} for d in TARGETS}); D["average"] = D.mean(axis=1)
        for c in ("average", *TARGETS):
            for lab, sel in (("all", a.seeds), ("new", [s for s in a.seeds if s])):
                if sel:
                    rows.append(dict(comparison=f"{x} - {o}", target=c, which=lab, **stat(D.loc[sel, c])))
        q = {r["which"]: r for r in rows if r["comparison"] == f"{x} - {o}" and r["target"] == "average"}
        V[f"{x} - {o}"] = bool(q["all"]["lo95"] > 0 and q.get("new", {"diff": 0})["diff"] > 0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    M = pd.Series({k: v.mean() for k, v in S.items()}).unstack(); M.round(4).to_csv(out / "accuracy_by_seed.csv")
    R = pd.DataFrame(rows); R.round(4).to_csv(out / "a5_seeds.csv", index=False)
    (out / "verdict.json").write_text(json.dumps(dict(status="exploratory", supported=V), indent=1))
    print(M.round(2).to_string()); print(R.round(2).to_string(index=False)); print(json.dumps(V))


if __name__ == "__main__":
    main()
