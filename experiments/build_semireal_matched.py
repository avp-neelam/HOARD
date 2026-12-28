"""Difficulty-matched control for the counterfactual relabeling test (hypothesis A4c).

Question: synthetic F / N / C labels transfer on real subgraphs while the real labels of the same subgraphs do not.
Is that only because the teachers' labels are easier (oracle gain 0.30-0.80) than real labels (best view ~0.18)?

For every subgraph of data/semireal_v1 (rebuilt here bit-for-bit from the same seeds), we draw F / N / C teacher
labelings that match the subgraph's REAL labels in
  - number of classes and class proportions (teacher logits are shifted until the argmax counts equal the real counts),
  - label count (same subgraph, same budgets),
  - difficulty: normalized gain (acc - maj) / (1 - maj) of a GraphSAGE trained from scratch at 10% labels.
Up to TEACHERS teachers are drawn (real labels can be easier than a clean teacher's). Difficulty is lowered with label noise: a fixed random order of nodes, the first f*n get a replacement class drawn from
the real class proportions, so the gain falls monotonically in f and f is found by bisection.
Calibration uses split seeds CALIB_SEEDS (1000, 1001); evaluation uses seeds 0..k, so the splits differ.

  python experiments/build_semireal_matched.py --per-dataset 25 --jobs 32
Writes data/semireal_v4/dev-<k>.npz with keys Fd Nd Cd (matched teachers) and R (real labels), plus summary.json.
Test datasets need FINAL_EVAL=1 and go to eval-<k>.npz, like build_semireal.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from build_semireal import check_datasets, feature_smoothness, homophily, snowball  # noqa: E402
from hoard.data import DEV_SETS, Graph, csr_to_edges, featurize, few_label_split, graph_stats, save_shard  # noqa: E402
from hoard.models import Batch, Encoder  # noqa: E402
from hoard.teachers import _mlp_logits, _oracle_gain, mech_input  # noqa: E402

KEYS = [("Fd", "F"), ("Nd", "N"), ("Cd", "C")]
CALIB_SEEDS = (1000, 1001)
BUDGET, TOL, TEACHERS, BISECT = 0.10, 0.03, 12, 7


def scratch_gain(g: Graph, y: np.ndarray) -> float:
    """Normalized gain of GraphSAGE from scratch (eval_transfer.finetune), averaged over the calibration splits."""
    from eval_transfer import finetune
    b = Batch([g], "cpu")
    out = []
    for s in CALIB_SEEDS:
        tr, va, te = few_label_split(y, BUDGET, s)
        torch.manual_seed(s)
        acc, _ = finetune(Encoder("sage"), b, y, tr, va, te, "acc", "cpu", seed=s)
        maj = float((y[te] == np.bincount(y[tr], minlength=int(y.max()) + 1).argmax()).mean())
        out.append((acc - maj) / max(1 - maj, 1e-6))
    return float(np.mean(out))


def match_counts(L: np.ndarray, counts: np.ndarray, iters: int = 200) -> np.ndarray:
    """Shift class biases until argmax(L + b) has the target class counts (exactly, then greedy fix-up)."""
    b = np.zeros(L.shape[1])
    for _ in range(iters):
        cur = np.bincount((L + b).argmax(1), minlength=len(counts))
        if (cur == counts).all():
            break
        b += 0.5 * (np.log(counts + 0.5) - np.log(cur + 0.5)) / np.sqrt(1 + _)
    y = (L + b).argmax(1)
    # greedy fix-up: move the least confident nodes of over-full classes to under-full ones
    P = L + b
    for _ in range(len(y)):
        cur = np.bincount(y, minlength=len(counts))
        over, under = np.flatnonzero(cur > counts), np.flatnonzero(cur < counts)
        if not len(over):
            break
        c, d = over[0], under[0]
        idx = np.flatnonzero(y == c)
        y[idx[np.argmax(P[idx, d] - P[idx, c])]] = d
    return y


def matched_labeling(g, As, Xs, mech, yr, target, rng):
    counts = np.bincount(yr)
    C = len(counts)
    best = None
    for t in range(TEACHERS):
        z, info = mech_input(As, Xs, mech, rng)
        y0 = match_counts(_mlp_logits(z, C, rng), counts)
        order = rng.permutation(len(y0))
        repl = rng.choice(C, size=len(y0), p=counts / counts.sum())

        def noisy(f):
            y = y0.copy(); m = order[: int(round(f * len(y)))]; y[m] = repl[m]
            return y

        g0 = scratch_gain(g, y0)
        cand = (abs(g0 - target), 0.0, g0)
        if g0 > target + TOL:
            lo, hi = 0.0, 1.0
            for _ in range(BISECT):
                f = (lo + hi) / 2
                gf = scratch_gain(g, noisy(f))
                cand = min(cand, (abs(gf - target), f, gf))
                if abs(gf - target) <= TOL:
                    break
                lo, hi = (f, hi) if gf > target else (lo, f)
        if best is None or cand[0] < best[0]:
            y = noisy(cand[1])
            acc, maj, og = _oracle_gain(z, y, np.random.default_rng(0))
            best = (cand[0], y, dict(mech=mech, C=C, flip=round(cand[1], 4), scratch_gain=round(cand[2], 4),
                                     target=round(target, 4), oracle_gain=round(og, 4), teacher_idx=t + 1, **info))
        if best[0] <= TOL:
            break
    return best[1], dict(best[2], matched=bool(best[0] <= TOL), teachers_tried=t + 1)


def make(name, k, i, A, X, y):
    torch.set_num_threads(1)
    rng = np.random.default_rng(np.random.SeedSequence([7, k, i]))  # same draws as build_semireal.make
    n_t = int(np.exp(rng.uniform(np.log(300), np.log(2000))))
    idx = snowball(A, n_t, rng)
    As = A[idx][:, idx].tocsr(); As = ((As + As.T) > 0).astype(np.float32); As.setdiag(0); As.eliminate_zeros()
    Xs = featurize(X[idx], seed=i)
    _, yr = np.unique(y[idx], return_inverse=True)
    yr = yr.astype(np.int64)
    g = Graph(csr_to_edges(As), Xs, {})
    target = scratch_gain(g, yr)
    labels, info = {"R": yr}, {}
    for j, (key, mech) in enumerate(KEYS):
        yy, inf = matched_labeling(g, As, Xs, mech, yr, target, np.random.default_rng(np.random.SeedSequence([7, k, i, 4000 + j])))
        labels[key], info[key] = yy.astype(np.int64), inf
    meta = dict(structure=f"real:{name}", dataset=name, idx=i, teachers=info, target_gain=round(target, 4),
                smooth_feat=feature_smoothness(As, Xs), homophily_R=homophily(As, yr), C_R=int(yr.max()) + 1, **graph_stats(As))
    for key in labels:
        meta[f"homophily_{key}"] = homophily(As, labels[key])
    return Graph(csr_to_edges(As), Xs, meta), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "semireal_v4"))
    ap.add_argument("--datasets", default=":".join(DEV_SETS))
    ap.add_argument("--per-dataset", type=int, default=25)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--only", type=int, default=None, help="build only the dataset at this position (one job per dataset; seeds and shard number are the same as in a full build)")
    ap.add_argument("--check", default=str(ROOT / "data" / "semireal_v1"), help="assert the subgraphs equal this build's")
    args = ap.parse_args()
    from hoard.real_data import load_real
    from hoard.data import load_shard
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
        A.sort_indices()
        res = Parallel(n_jobs=args.jobs, max_nbytes=None)(delayed(make)(name, k, i, A, t.X, np.asarray(t.y)) for i in range(args.per_dataset))
        ref = Path(args.check) / f"{split}-{k:03d}.npz"
        if ref.exists():
            G1, L1 = load_shard(ref)
            for (g, L), g1, l1 in zip(res, G1, L1):
                assert g.n == g1.n and np.array_equal(L["R"], l1["R"]), f"{name}: subgraph differs from {ref}"
        save_shard(out / f"{split}-{k:03d}.npz", [g for g, _ in res], [L for _, L in res])
        T = [g.meta["teachers"] for g, _ in res]
        summary[name] = dict(
            graphs=len(res), target_gain=float(np.mean([g.meta["target_gain"] for g, _ in res])),
            **{f"{key}_{s}": float(np.mean([tt[key][s] for tt in T])) for key, _ in KEYS
               for s in ["scratch_gain", "oracle_gain", "flip", "matched"]})
        print(name, json.dumps(summary[name]), f"{time.time() - t0:.0f}s", flush=True)
    (out / ("summary.json" if args.only is None else f"summary-{args.only:03d}.json")).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
