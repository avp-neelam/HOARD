"""Build the frozen corpus: label-free base graphs, split into pretrain / dev / eval BEFORE any labeling,
then relabeled by mechanism teachers (hoard/teachers.py).

  python experiments/build_corpus.py --n-pretrain 4000 --n-dev 500 --n-eval 1000 --jobs 32
  python experiments/build_corpus.py --out data/corpus_smoke --n-pretrain 64 --n-dev 16 --n-eval 32

Teacher keys per graph:
  pretrain  F0 F1 N0 N1 C0 C1          (random-MLP teachers, two per mechanism)
  dev/eval  F0 N0 C0                    (same teacher family, new teacher instances)
            Ft Nt Ct                    (held-out teacher family: random trees)
            FN NC                       (held-out mixed mechanisms)
Graph i of split s is drawn from SeedSequence([s, i]) and its teacher j from SeedSequence([s, i, 1000 + j]), so any
graph can be rebuilt alone and adding teachers never changes the graphs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hoard.data import Graph, csr_to_edges, featurize, graph_stats, save_shard  # noqa: E402
from hoard.teachers import label, base_graph  # noqa: E402

SPLIT_ID = {"pretrain": 0, "dev": 1, "eval": 2}
KEYS = {"pretrain": [("F0", "F", "mlp"), ("F1", "F", "mlp"), ("N0", "N", "mlp"), ("N1", "N", "mlp"),
                     ("C0", "C", "mlp"), ("C1", "C", "mlp")],
        "held": [("F0", "F", "mlp"), ("N0", "N", "mlp"), ("C0", "C", "mlp"), ("Ft", "F", "tree"), ("Nt", "N", "tree"),
                 ("Ct", "C", "tree"), ("FN", "FN", "mlp"), ("NC", "NC", "mlp")]}


def make(split: str, i: int):
    rng = np.random.default_rng(np.random.SeedSequence([SPLIT_ID[split], i]))
    A, X, meta = base_graph(rng)
    labels, info = {}, {}
    for j, (key, mech, fam) in enumerate(KEYS["pretrain" if split == "pretrain" else "held"]):
        y, inf = label(A, X, mech, np.random.default_rng(np.random.SeedSequence([SPLIT_ID[split], i, 1000 + j])), fam)
        info[key] = inf
        if y is not None:
            labels[key] = y
    meta.update(split=split, idx=i, teachers=info, **graph_stats(A))
    return Graph(csr_to_edges(A), featurize(X, seed=i), meta), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "corpus_v1"))
    ap.add_argument("--n-pretrain", type=int, default=4000)
    ap.add_argument("--n-dev", type=int, default=500)
    ap.add_argument("--n-eval", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=-1)
    args = ap.parse_args()
    out = Path(args.out)
    t0 = time.time()
    summary = dict(sizes={}, kept=defaultdict(dict), gain=defaultdict(dict), C=defaultdict(dict))
    for split, N in [("pretrain", args.n_pretrain), ("dev", args.n_dev), ("eval", args.n_eval)]:
        res = []
        for s0 in range(0, N, args.shard):
            chunk = Parallel(n_jobs=args.jobs)(delayed(make)(split, i) for i in range(s0, min(N, s0 + args.shard)))
            save_shard(out / f"{split}-{s0 // args.shard:03d}.npz", [g for g, _ in chunk], [L for _, L in chunk])
            res += chunk
            print(f"{split}: {s0 + len(chunk)}/{N} graphs  {time.time() - t0:.0f}s", flush=True)
        summary["sizes"][split] = N
        for key in {k for _, L in res for k in L} | {k for g, _ in res for k in g.meta["teachers"]}:
            infos = [g.meta["teachers"][key] for g, _ in res if key in g.meta["teachers"]]
            ok = [x for x in infos if "gain" in x]
            summary["kept"][split][key] = round(len(ok) / max(len(infos), 1), 3)
            summary["gain"][split][key] = round(float(np.mean([x["gain"] for x in ok])), 3) if ok else None
            summary["C"][split][key] = round(float(np.mean([x["C"] for x in ok])), 2) if ok else None
    summary["seconds"] = round(time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
