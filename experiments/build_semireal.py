"""Semi-synthetic tasks on real graphs (A4): is the synthetic-to-real gap in the graphs or in the labels?

Subgraphs of the real DEV graphs (real structure, real features) are relabeled by the corpus's own F / N / C teachers at
the corpus's matched difficulty. If the specialists transfer to these tasks, the encoders cope with real graphs and the
gap is in the real labels' mechanism; if they don't, the gap is in the graphs and features themselves.
Each subgraph also keeps its real labels (key R), so the same subgraphs carry the real task too.

  python experiments/build_semireal.py --per-dataset 25 --jobs 32
Writes data/semireal_v1/dev-<k>.npz (one shard per dataset; load with load_corpus("dev", data/semireal_v1)) and
summary.json with per-dataset teacher acceptance and graph / feature / label statistics.
Dev datasets go to dev-<k>.npz. The final-test datasets are refused unless FINAL_EVAL=1 and go to eval-<k>.npz
(confirmatory A4 build, docs/PREREG.md, after the freeze). The two are never mixed in one build.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hoard.graph_ops import row_norm  # noqa: E402
from hoard.data import DEV_SETS, TEST_SETS, Graph, csr_to_edges, featurize, graph_stats, save_shard  # noqa: E402
from hoard.teachers import label  # noqa: E402

KEYS = [("F0", "F"), ("N0", "N"), ("C0", "C")]


def check_datasets(names) -> str:
    """Corpus split name for these datasets; test datasets need FINAL_EVAL=1 (same lock as hoard.data.load_real)."""
    if all(n in DEV_SETS for n in names):
        return "dev"
    if not all(n in TEST_SETS for n in names):
        raise ValueError(f"unknown datasets, or dev and test mixed: {names}")
    if os.environ.get("FINAL_EVAL") != "1":
        raise PermissionError("frozen final-test datasets (docs/PREREG.md); set FINAL_EVAL=1 only for the final run")
    return "eval"


def snowball(A: sp.csr_matrix, n_target: int, rng) -> np.ndarray:
    """Connected subgraph: BFS from a random seed, visiting each frontier in random order, until n_target nodes."""
    n = A.shape[0]
    for _ in range(20):
        seen = {int(rng.integers(n))}
        frontier = list(seen)
        while frontier and len(seen) < n_target:
            nxt = []
            for u in rng.permutation(frontier):
                for v in rng.permutation(A.indices[A.indptr[u]:A.indptr[u + 1]]):
                    if v not in seen:
                        seen.add(int(v)); nxt.append(int(v))
                        if len(seen) >= n_target:
                            break
                if len(seen) >= n_target:
                    break
            frontier = nxt
        if len(seen) >= min(n_target, 300):
            return np.array(sorted(seen))
    return np.array(sorted(seen))


def feature_smoothness(A, X):
    """Mean over feature dims of corr(x, mean of neighbors' x): how much features vary smoothly over edges."""
    PX = row_norm(A) @ X
    c = [np.corrcoef(X[:, j], PX[:, j])[0, 1] for j in range(X.shape[1]) if X[:, j].std() > 1e-6 and PX[:, j].std() > 1e-6]
    return float(np.nanmean(c)) if c else float("nan")


def homophily(A, y):
    A = A.tocoo()
    return float((y[A.row] == y[A.col]).mean()) if A.nnz else float("nan")


def make(name, k, i, A, X, y):
    rng = np.random.default_rng(np.random.SeedSequence([7, k, i]))
    n_t = int(np.exp(rng.uniform(np.log(300), np.log(2000))))
    idx = snowball(A, n_t, rng)
    As = A[idx][:, idx].tocsr(); As = ((As + As.T) > 0).astype(np.float32); As.setdiag(0); As.eliminate_zeros()
    Xs = featurize(X[idx], seed=i)  # same featurization the models see; teachers read it too
    labels, info = {}, {}
    for j, (key, mech) in enumerate(KEYS):
        yy, inf = label(As, Xs, mech, np.random.default_rng(np.random.SeedSequence([7, k, i, 1000 + j])), "mlp")
        info[key] = inf
        if yy is not None:
            labels[key] = yy
    yr = y[idx]
    _, yr = np.unique(yr, return_inverse=True)
    labels["R"] = yr.astype(np.int64)
    meta = dict(structure=f"real:{name}", dataset=name, idx=i, teachers=info, smooth_feat=feature_smoothness(As, Xs),
                homophily_R=homophily(As, yr), C_R=int(yr.max()) + 1, **graph_stats(As))
    for key in labels:
        meta[f"homophily_{key}"] = homophily(As, labels[key])
    return Graph(csr_to_edges(As), Xs, meta), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "semireal_v1"))
    ap.add_argument("--datasets", default=":".join(DEV_SETS))
    ap.add_argument("--per-dataset", type=int, default=25)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--only", type=int, default=None, help="build only the dataset at this position (one job per dataset; seeds and shard number are the same as in a full build)")
    args = ap.parse_args()
    from hoard.real_data import load_real
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summary = {}
    names = args.datasets.split(":")
    split = check_datasets(names)
    for k, name in enumerate(names):
        if args.only is not None and k != args.only:
            continue
        t = load_real(name)
        A = ((t.A + t.A.T) > 0).astype(np.float32).tocsr()
        A.sort_indices()  # slicing an unsorted CSR sorts it in place, which fails on joblib's read-only shared copy
        res = Parallel(n_jobs=args.jobs, max_nbytes=None)(delayed(make)(name, k, i, A, t.X, np.asarray(t.y)) for i in range(args.per_dataset))
        save_shard(out / f"{split}-{k:03d}.npz", [g for g, _ in res], [L for _, L in res])
        M = [g.meta for g, _ in res]
        summary[name] = dict(
            graphs=len(res), n_mean=float(np.mean([m["n"] for m in M])),
            kept={key: float(np.mean([key in L for _, L in res])) for key, _ in KEYS},
            gain={key: float(np.mean([m["teachers"][key]["gain"] for m in M if "gain" in m["teachers"][key]] or [np.nan])) for key, _ in KEYS},
            **{s: float(np.nanmean([m[s] for m in M])) for s in ["deg_mean", "deg_cv", "clustering", "smooth_feat", "homophily_R", "C_R"]})
        print(name, json.dumps(summary[name]), f"{time.time() - t0:.0f}s", flush=True)
    (out / ("summary.json" if args.only is None else f"summary-{args.only:03d}.json")).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
