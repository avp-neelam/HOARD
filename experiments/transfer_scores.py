"""Transferability scores of the three frozen experts on the held-out tasks (PREREG amendment 6, exploratory).

For every task, label budget, split and pretraining seed: LogME, the shrinkage H-score and a linear probe on the frozen embeddings
of sup-F, sup-N, sup-C. The splits are those of eval_transfer.py; analyze_scores.py joins the scores with its fine-tuned results.
  python experiments/transfer_scores.py --tasks synth --out rerun/transfer_eval/scores_synth/scores.csv --jobs 32
  FINAL_EVAL=1 python experiments/transfer_scores.py --tasks real --seeds 10 --out rerun/transfer_eval/scores_real/scores.csv --jobs 8
  python experiments/transfer_scores.py --self-test
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]


def logme(H, y):
    """LogME (You et al., 2021): the largest log evidence per node of a Bayesian linear model from H to each class's 0/1 labels,
    averaged over the classes present. With y ~ N(0, (I + HH'/r) / beta) the best beta is closed-form, so only r = alpha/beta is
    searched (grid over 24 decades, then refined). This is the maximum that the original fixed-point iteration looks for."""
    H = np.asarray(H, np.float64); n = len(H); Y = (y[:, None] == np.unique(y)[None]).astype(float)
    U, s, _ = np.linalg.svd(H, full_matrices=False); keep = s > s.max() * 1e-10 if s.max() > 0 else s > 0
    s2, Z = s[keep] ** 2, (U[:, keep].T @ Y) ** 2; rest = np.maximum((Y ** 2).sum(0) - Z.sum(0), 0.0)

    def ev(logr):  # logr: (k, classes) -> evidence / n
        q = 1 + s2[None, :, None] * np.exp(-logr)[:, None, :]
        v = np.maximum(((Z[None] / q).sum(1) + rest) / n, 1e-300)
        return -0.5 * np.log(2 * np.pi * v) - 0.5 - 0.5 * np.log(q).sum(1) / n
    base = np.log(s2.max()) if len(s2) else 0.0
    g = np.repeat(np.linspace(base - 12 * np.log(10), base + 12 * np.log(10), 241)[:, None], Y.shape[1], 1); step = g[1, 0] - g[0, 0]
    for _ in range(5):
        e = ev(g); c = np.take_along_axis(g, e.argmax(0)[None], 0)
        g = c + np.linspace(-step, step, 21)[:, None]; step /= 10
    return float(ev(g).max(0).mean())


def hscore(H, y):
    """Shrinkage H-score (Ibrahim et al., 2022): (1 - a) tr(S_a^-1 cov(class means)), S_a the Ledoit-Wolf covariance."""
    from sklearn.covariance import ledoit_wolf
    H = np.asarray(H, np.float64); H = H - H.mean(0); S, a = ledoit_wolf(H, assume_centered=True); G = np.zeros_like(H)
    for c in np.unique(y):
        G[y == c] = H[y == c].mean(0)
    return float((1 - a) * np.trace(np.linalg.lstsq(S, G.T @ G / len(H), rcond=None)[0]))


def self_test():
    """logme against the original fixed-point iteration, run to convergence, and against direct maximization of the Gaussian likelihood."""
    from scipy.optimize import minimize
    from scipy.stats import multivariate_normal
    rng = np.random.default_rng(0)
    for n, d, sig in ((60, 8, 2.0), (200, 128, 1.0), (40, 128, 1.0), (500, 20, 0.2)):
        H = rng.normal(size=(n, d)) * rng.uniform(.1, 2, d); y = (H[:, 0] * sig + rng.normal(size=n) > 0).astype(int) + (H[:, 1] > 1)
        fp, ml = [], []
        for c in np.unique(y):
            t = (y == c).astype(float); U, s, _ = np.linalg.svd(H, full_matrices=False); s2 = s ** 2; z = U.T @ t; res0 = max(t @ t - z @ z, 0)
            a = b = 1.0
            for _ in range(20000):
                k = a / b; gam = (s2 / (s2 + k)).sum(); m2 = (s2 * z ** 2 / (s2 + k) ** 2).sum(); r2 = (z ** 2 * (k / (s2 + k)) ** 2).sum() + res0
                a, b = gam / (m2 + 1e-12), (n - gam) / (r2 + 1e-12)
            k = a / b; m2 = (s2 * z ** 2 / (s2 + k) ** 2).sum(); r2 = (z ** 2 * (k / (s2 + k)) ** 2).sum() + res0
            fp.append((d / 2 * np.log(a) + n / 2 * np.log(b) - .5 * np.r_[np.log(a + b * s2), np.full(d - len(s2), np.log(a))].sum() - b / 2 * r2 - a / 2 * m2 - n / 2 * np.log(2 * np.pi)) / n)
            f = lambda p: -multivariate_normal.logpdf(t, np.zeros(n), np.eye(n) * np.exp(p[0]) + H @ H.T * np.exp(p[1])) / n
            ml.append(max(-minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-10, maxiter=2000)).fun for x0 in ((-2, -4), (-4, -2), (-1, -8))))
        print(f"n={n} d={d}: logme {logme(H, y):.6f}  fixed point {np.mean(fp):.6f}  direct {np.mean(ml):.6f}")
        assert abs(logme(H, y) - np.mean(ml)) < 1e-4 and logme(H, y) >= np.mean(fp) - 1e-6
    H = rng.normal(size=(300, 10)) * np.geomspace(3, .1, 10); y = (H[:, 0] > 0).astype(int)
    assert logme(H, y) > logme(H, rng.permutation(y)) and hscore(H, y) > hscore(H, rng.permutation(y)); print("self-test passed")


def one(kind, name, i, g, y, ckpts, budgets, seeds):
    import torch
    from eval_transfer import METRIC, Batch, few_label_split, linear_probe, load_encoder
    torch.set_num_threads(1); dev = torch.device("cpu"); b = Batch([g], dev); metric = METRIC.get(name if kind == "real" else None, "acc"); E, rows = [], []
    for p in ckpts:
        enc, _, info = load_encoder(p, dev, 0); enc.eval()
        with torch.no_grad():
            E.append((info, enc(b.inputs(), b).numpy()))
    for budget in budgets:
        for seed in range(seeds):
            tr, va, te = few_label_split(y, budget, seed); al = np.concatenate([tr, va])
            maj = float((y[te] == np.bincount(y[tr], minlength=int(y.max()) + 1).argmax()).mean())  # checked against the evaluation files
            for info, H in E:
                t0 = time.time(); r = dict(logme=logme(H[al], y[al])); t1 = time.time(); r["sec_logme"] = round(t1 - t0, 4)
                r.update(logme_tr=logme(H[tr], y[tr]), hscore=hscore(H[al], y[al]), hscore_tr=hscore(H[tr], y[tr])); t1 = time.time()
                r["probe_test"], r["probe"] = linear_probe(H, y, tr, va, te, metric); r["sec_probe"] = round(time.time() - t1, 4)
                rows.append(dict(kind=kind, task=name, graph=i, budget=budget, seed=seed, n_train=len(tr), majority=maj, config=info["config"], pt_seed=info["pt_seed"], **r))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--self-test", action="store_true"); ap.add_argument("--tasks", choices=["synth", "real"]); ap.add_argument("--out", type=Path)
    ap.add_argument("--ckpts", default="checkpoints/transfer/expI/sup-{m}_sage_s{s}/ckpt_100.pt"); ap.add_argument("--corpus", default="data/corpus_v1"); ap.add_argument("--n-graphs", type=int, default=50)
    ap.add_argument("--budgets", default="0.01:0.05:0.1"); ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--pt-seeds", default="012")
    ap.add_argument("--real", default="", help="colon-separated real datasets; default: the eight test datasets")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    import pandas as pd
    from joblib import Parallel, delayed
    from eval_transfer import SYNTH_KEYS, TEST_SETS, load_corpus, load_real
    ck = [a.ckpts.format(m=m, s=s) for s in a.pt_seeds for m in "FNC"]; budgets = [float(x) for x in a.budgets.split(":")]
    if a.tasks == "synth":
        G, L = load_corpus("eval", Path(a.corpus)); T = [("synth", k, i, G[i], L[i][k]) for k in SYNTH_KEYS for i in [i for i, l in enumerate(L) if k in l][:a.n_graphs]]
    else:
        T = [("real", n, -1, *load_real(n)) for n in (a.real.split(":") if a.real else TEST_SETS)]
    t0 = time.time(); R = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(*t, ck, budgets, a.seeds) for t in T)
    d = pd.DataFrame([x for r in R for x in r]); a.out.parent.mkdir(parents=True, exist_ok=True); d.to_csv(a.out, index=False)
    assert len(d) == len(T) * len(ck) * len(budgets) * a.seeds; print(f"{len(T)} tasks, {len(d)} rows, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
