"""corpus_v2 = corpus_v1's graphs, unchanged, plus labels from the real-like teachers (S, L, H, M; teachers.py).
corpus_v4 = corpus_v1 plus θ-interpolation labels (--variant theta --splits dev --out data/corpus_v4): one teacher per
graph read through Z_θ = cos θ X + sin θ ÂX at 7 values of θ (keys Z0 ... Z6, teachers.theta_labels; seed 5000).
corpus_v3 = corpus_v2 plus faint labels (--variant faint --src data/corpus_v2 --out data/corpus_v3): every mechanism
F N C S L H M at low difficulty (FAINT_BAND) with heavy label noise (FAINT_FLIP); teacher seeds 3000 + j.

  python experiments/extend_corpus.py --jobs 32
Pretrain graphs get two teachers per new mechanism (S0 S1 L0 L1 H0 H1 M0 M1), dev graphs one (S0 L0 H0 M0); every
old key is kept. The eval split is not extended here (it stays untouched until docs/PREREG.md is frozen).
Teachers read the featurized x stored in the shards (as in build_semireal.py). Teacher j of graph i of split s is
drawn from SeedSequence([s, i, 2000 + j]), disjoint from corpus_v1's teacher seeds.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hoard.data import load_shard, save_shard  # noqa: E402
from hoard.teachers import FAINT_BAND, FAINT_FLIP, THETAS, label, theta_labels  # noqa: E402

SPLIT_ID = {"pretrain": 0, "dev": 1}
NEW = {"pretrain": [("S0", "S"), ("S1", "S"), ("L0", "L"), ("L1", "L"), ("H0", "H"), ("H1", "H"), ("M0", "M"), ("M1", "M")],
       "dev": [("S0", "S"), ("L0", "L"), ("H0", "H"), ("M0", "M")]}
# --variant faint: every mechanism again, at low difficulty and with heavy label noise (keys Ff0 Ff1 ... Mf1)
FAINT = {"pretrain": [(f"{m}f{j}", m) for m in "FNCSLHM" for j in (0, 1)], "dev": [(f"{m}f0", m) for m in "FNCSLHM"]}
THETA = {s: [(f"Z{j}", "Z") for j in range(len(THETAS))] for s in ("pretrain", "dev")}
VARIANT = {"real": (NEW, 2000, {}), "faint": (FAINT, 3000, dict(band=FAINT_BAND, flip_max=FAINT_FLIP)), "theta": (THETA, 5000, {})}


def relabel(split, g, L, variant="real"):
    keys, base, kw = VARIANT[variant]
    i = int(g.meta["idx"])
    A = sp.csr_matrix((np.ones(g.edge_index.shape[1], np.float32), (g.edge_index[0], g.edge_index[1])), shape=(g.n, g.n))
    L = dict(L); g.meta.setdefault("teachers", {})
    if variant == "theta":
        ys, inf = theta_labels(A, g.x, np.random.default_rng(np.random.SeedSequence([SPLIT_ID[split], i, base])))
        for j, (key, _) in enumerate(keys[split]):
            g.meta["teachers"][key] = dict(inf, **inf["per_theta"][j]) if ys is not None else inf
            if ys is not None:
                L[key] = ys[j]
        return g, L
    for j, (key, mech) in enumerate(keys[split]):
        y, inf = label(A, g.x, mech, np.random.default_rng(np.random.SeedSequence([SPLIT_ID[split], i, base + j])), **kw)
        g.meta["teachers"][key] = inf
        if y is not None:
            L[key] = y
    return g, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data/corpus_v1"))
    ap.add_argument("--out", default=str(ROOT / "data/corpus_v2"))
    ap.add_argument("--splits", default="dev:pretrain")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--variant", default="real", choices=list(VARIANT))
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0, summary = time.time(), {}
    for split in a.splits.split(":"):
        res = []
        for p in sorted(src.glob(f"{split}-*.npz")):
            if (out / p.name).exists():
                print("skip", p.name, flush=True); continue
            G, L = load_shard(p)
            r = Parallel(n_jobs=a.jobs)(delayed(relabel)(split, g, l, a.variant) for g, l in zip(G, L))
            save_shard(out / p.name, [g for g, _ in r], [l for _, l in r])
            res += r
            print(f"{split} {p.name}: {len(r)} graphs  {time.time() - t0:.0f}s", flush=True)
        for key, _ in VARIANT[a.variant][0][split]:
            inf = [g.meta["teachers"][key] for g, _ in res]
            ok = [x for x in inf if "gain" in x]
            summary[f"{split}/{key}"] = dict(kept=round(len(ok) / max(len(inf), 1), 3),
                                             gain=round(float(np.mean([x["gain"] for x in ok])), 3) if ok else None)
    if (src / "summary.json").exists():
        shutil.copy(src / "summary.json", out / "summary_v1.json")
    (out / f"summary_{a.variant}.json").write_text(json.dumps(dict(new_teachers=summary, seconds=round(time.time() - t0)), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
