"""Supervision built on frozen graphs: the same graph is relabeled by different mechanisms.

Mechanisms (what the label depends on), with P a random propagation operator (row- or sym-normalized):
  F  feature       labels from X
  N  neighborhood  labels from [PX, P^2 X]
  C  contrast      labels from X - PX
Held out from pretraining (evaluation only):
  tree teachers    same three mechanisms, but a random decision tree instead of a random MLP (unseen teacher family)
  FN, NC           mixed mechanisms (unseen composition)
Further teachers (used only by the GraphPFN continuation, A5):
  S  structure     labels from structural descriptors only (degree, clustering, neighbor degree, PageRank,
                   spectral coordinates); the features carry no signal
  L  latent        feature logits propagated over the graph, L <- (1-a) L0 + a P L, so the label is smooth on the
                   graph (homophilous) and predictable from features and neighborhoods alike
  H  heterophilous as L with the sign flipped, L <- (1-a) L0 - a P L, so neighbors tend to get different classes
                   (as in roman-empire, where adjacent words have different syntactic roles)
  M  mixture       Dirichlet-weighted sum of 2-4 of the F / N / C / S logits, so no single view dominates

Difficulty matching: class count and imbalance are drawn from the same distribution for every mechanism, and a
labeling is kept only if a generator-aware oracle (ExtraTrees on the teacher's own input, 10% labels) reaches a
normalized gain over majority within TOL of a target drawn from U(BAND), the same for every mechanism.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from hoard.graph_ops import row_norm, sym_norm
from hoard.generators import er_graph, geometric_graph, hier_sbm_graph, latent_sbm_graph, pa_graph

MECHS = ("F", "N", "C")
MIXED = ("FN", "NC")
REALLIKE = ("S", "L", "H", "M")
STRUCTURES = ("er", "sbm", "hsbm", "pa", "geo")
GRAPH_DIST = {"community": ("sbm", "hsbm"), "hub-spatial": ("pa", "geo"), "random": ("er",)}
BAND = (0.30, 0.80)  # target normalized oracle gain (acc - maj) / (1 - maj), drawn uniformly per teacher
TOL = 0.08           # accepted |gain - target|: every mechanism gets the same difficulty distribution by construction
C_RANGE, ALPHA_RANGE, FLIP_MAX = (2, 8), (1.0, 10.0), 0.10
# Faint variant: real labels are 2-3x less predictable than any teacher, so a second label set draws its target difficulty lower and allows much more label noise.
FAINT_BAND, FAINT_FLIP = (0.08, 0.30), 0.50


def base_graph(rng: np.random.Generator, structures=STRUCTURES):
    """Label-free graph + raw features. Feature smoothness is a graph property, drawn independently of any teacher."""
    n = int(np.exp(rng.uniform(np.log(300), np.log(2000))))
    deg = float(np.exp(rng.uniform(np.log(2.0), np.log(15.0))))
    d = int(rng.integers(8, 49))
    kind = str(rng.choice(structures))
    A = {"er": lambda: er_graph(n, deg, rng), "sbm": lambda: latent_sbm_graph(n, deg, rng)[0],
         "hsbm": lambda: hier_sbm_graph(n, deg, rng)[0], "pa": lambda: pa_graph(n, deg, rng),
         "geo": lambda: geometric_graph(n, deg, rng)[0]}[kind]()
    X = rng.standard_normal((n, d))
    smooth = rng.uniform(0.0, 0.5)
    if smooth > 0:
        X = (1 - smooth) * X + smooth * (row_norm(A) @ X)
    X = ((X - X.mean(0)) / (X.std(0) + 1e-6)).astype(np.float32)
    return A, X, dict(structure=kind, smooth=float(smooth), d_raw=d)


def mech_input(A: sp.csr_matrix, X: np.ndarray, mech: str, rng: np.random.Generator):
    k = int(rng.integers(1, min(5, X.shape[1]) + 1))
    cols = rng.choice(X.shape[1], size=k, replace=False)
    op = str(rng.choice(["row", "sym"]))
    P = row_norm(A) if op == "row" else sym_norm(A)
    Xs = X[:, cols]
    PX = P @ Xs
    parts = {"F": [Xs], "N": [PX, P @ PX], "C": [Xs - PX], "FN": [Xs, PX], "NC": [PX, Xs - PX]}[mech]
    z = np.concatenate(parts, 1).astype(np.float32)
    z = (z - z.mean(0)) / (z.std(0) + 1e-6)
    return z, dict(k=k, op=op)


def _mlp_logits(z, C, rng):
    h = int(rng.integers(8, 33))
    W1 = rng.standard_normal((z.shape[1], h)) / np.sqrt(z.shape[1]) * rng.uniform(1.0, 3.0)
    H = np.tanh(z @ W1 + rng.standard_normal(h) * 0.5)
    L = H @ rng.standard_normal((h, C))
    return (L - L.mean(0)) / (L.std(0) + 1e-6)


def _tree_predict(z, depth, C, rng):
    """Random axis-aligned tree; thresholds at data quantiles of the routed nodes."""
    n = z.shape[0]
    logits = np.zeros((n, C), dtype=np.float32)

    def rec(idx, level):
        if level == depth or len(idx) < 4:
            logits[idx] += rng.standard_normal(C) * 2.0
            return
        j = rng.integers(z.shape[1])
        thr = np.quantile(z[idx, j], rng.uniform(0.2, 0.8))
        left = idx[z[idx, j] <= thr]
        right = idx[z[idx, j] > thr]
        rec(left, level + 1)
        rec(right, level + 1)

    rec(np.arange(n), 0)
    return logits


def _oracle_gain(z, y, rng, budget=0.10, max_test=1000):
    from sklearn.ensemble import ExtraTreesClassifier
    n = len(y)
    perm = rng.permutation(n)
    n_tr = max(int(budget * n), int(y.max()) + 3)
    tr, te = perm[:n_tr], perm[n_tr:n_tr + max_test]
    clf = ExtraTreesClassifier(50, min_samples_leaf=2, n_jobs=1, random_state=int(rng.integers(1 << 31))).fit(z[tr], y[tr])
    acc = float((clf.predict(z[te]) == y[te]).mean())
    maj = float((y[te] == np.bincount(y[tr]).argmax()).mean())
    return acc, maj, (acc - maj) / max(1 - maj, 1e-6)


def struct_descriptors(A: sp.csr_matrix, k_spec: int = 8) -> np.ndarray:
    """Label-free structural node descriptors: role (degree, clustering, neighbor degree, PageRank, 2-hop size) and
    position (leading eigenvectors of the sym-normalized adjacency, i.e. community coordinates). Standardized."""
    from scipy.sparse.linalg import eigsh
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    tri = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2
    clust = np.where(deg > 1, tri / np.maximum(deg * (deg - 1) / 2, 1), 0.0)
    P = row_norm(A)
    nbr_deg = P @ np.log1p(deg)
    two_hop = np.log1p(np.asarray(((A @ A) > 0).sum(1)).ravel())
    pr = np.full(n, 1.0 / n)
    PT = P.T.tocsr()
    for _ in range(30):
        pr = 0.15 / n + 0.85 * (PT @ pr)
    cols = [np.log1p(deg), clust, nbr_deg, np.log(pr * n + 1e-9), two_hop]
    k = min(k_spec, n - 2)
    try:
        w, V = eigsh(sym_norm(A + sp.eye(n)), k=k + 1, which="LA", tol=1e-4, maxiter=5000)
        V = V[:, np.argsort(-w)][:, 1:]  # drop the trivial leading eigenvector
        cols += [V[:, j] * np.sqrt(n) for j in range(V.shape[1])]
    except Exception:
        pass
    Z = np.stack(cols, 1)
    return ((Z - Z.mean(0)) / (Z.std(0) + 1e-6)).astype(np.float32)


def _std(z):
    return ((z - z.mean(0)) / (z.std(0) + 1e-6)).astype(np.float32)


def reallike_logits(A, X, mech: str, C: int, rng: np.random.Generator, S=None):
    """Logits of a real-like teacher, plus the oracle's input z (everything the label depends on)."""
    if mech == "S":
        S = struct_descriptors(A) if S is None else S
        cols = rng.choice(S.shape[1], size=int(rng.integers(1, min(5, S.shape[1]) + 1)), replace=False)
        z = S[:, cols]
        return _mlp_logits(z, C, rng), z, dict(k=len(cols), desc=[int(c) for c in cols])
    if mech in ("L", "H"):
        sign = 1.0 if mech == "L" else -1.0
        k = int(rng.integers(2, min(16, X.shape[1]) + 1))
        Xs = X[:, rng.choice(X.shape[1], size=k, replace=False)]
        P = row_norm(A) if rng.random() < 0.5 else sym_norm(A)
        a, T = float(rng.uniform(0.5, 0.95)), int(rng.integers(2, 7))
        L0 = _mlp_logits(_std(Xs), C, rng)
        L = L0.copy()
        for _ in range(T):
            L = (1 - a) * L0 + sign * a * (P @ L)
        PX = P @ Xs; P2X = P @ PX; P4X = P @ (P @ P2X)
        z = _std(np.concatenate([Xs, PX, P2X, P4X], 1))
        return (L - L.mean(0)) / (L.std(0) + 1e-6), z, dict(k=k, alpha_prop=a, steps=T)
    if mech == "M":
        views = list(rng.choice(["F", "N", "C", "S"], size=int(rng.integers(2, 5)), replace=False))
        w = rng.dirichlet(np.ones(len(views)))
        L, zs = 0.0, []
        for v, wv in zip(views, w):
            if v == "S":
                Lv, zv, _ = reallike_logits(A, X, "S", C, rng, S)
            else:
                zv, _ = mech_input(A, X, v, rng)
                Lv = _mlp_logits(zv, C, rng)
            L = L + np.sqrt(wv) * Lv; zs.append(zv)
        return (L - L.mean(0)) / (L.std(0) + 1e-6), _std(np.concatenate(zs, 1)), dict(views=views, weights=[round(float(x), 3) for x in w])
    raise ValueError(mech)


def label(A, X, mech: str, rng: np.random.Generator, family: str = "mlp", tries: int = 40, band=BAND, flip_max=FLIP_MAX):
    """Draw teachers until one lands on this labeling's target difficulty. Returns (y, info) or (None, info)."""
    target = rng.uniform(*band)
    S = struct_descriptors(A) if mech in ("S", "M") else None
    for t in range(tries):
        if mech in REALLIKE:
            C = int(rng.integers(C_RANGE[0], C_RANGE[1] + 1))
            alpha = rng.uniform(*ALPHA_RANGE)
            L, z, info = reallike_logits(A, X, mech, C, rng, S)
        else:  # original draw order, so corpus_v1 rebuilds identically
            z, info = mech_input(A, X, mech, rng)
            C = int(rng.integers(C_RANGE[0], C_RANGE[1] + 1))
            alpha = rng.uniform(*ALPHA_RANGE)
        if mech in REALLIKE:
            pass
        elif family == "mlp":
            L = _mlp_logits(z, C, rng)
        else:
            L = _tree_predict(z, max(int(np.ceil(np.log2(C))), int(rng.integers(2, 4))), C, rng)
            L = (L - L.mean(0)) / (L.std(0) + 1e-6)
        L = L + 0.5 * np.log(rng.dirichlet(np.full(C, alpha)) + 1e-3)[None]
        y = L.argmax(1)
        flip = rng.uniform(0, flip_max)
        m = rng.random(len(y)) < flip
        y[m] = rng.integers(0, C, m.sum())
        cls, cnt = np.unique(y, return_counts=True)
        cls = cls[cnt >= 3]
        if len(cls) < 2:
            continue
        keep = np.isin(y, cls)
        if keep.mean() < 0.98:
            continue
        y = np.searchsorted(cls, np.where(keep, y, cls[0]))  # relabel to 0..C'-1 (stray nodes -> class 0)
        acc, maj, g = _oracle_gain(z, y, rng)
        if abs(g - target) <= TOL:
            return y.astype(np.int64), dict(mech=mech, family=family, C=int(len(cls)), alpha=float(alpha), flip=float(flip),
                                            oracle_acc=round(acc, 4), majority=round(maj, 4), gain=round(g, 4), target=round(target, 4),
                                            tries=t + 1, **info)
    return None, dict(mech=mech, family=family, tries=tries, target=round(target, 4))


# ------------------------------------------------------------------ θ-interpolation
THETAS = tuple(float(t) for t in np.linspace(-np.pi / 4, np.pi / 2, 7))  # high-pass ... all-pass (θ=0) ... low-pass


def theta_labels(A, X, rng: np.random.Generator, thetas=THETAS, band=BAND, tries: int = 20, bisect: int = 8, close: float = 0.03):
    """One teacher, labels at every θ: Z_θ = cos θ X + sin θ ÂX, standardized; the MLP, class count and class prior
    are fixed across θ, so only the view changes. Difficulty is matched across θ with label noise: one random node
    order and replacement classes shared by all θ; at each θ the noise rate is bisected so the oracle gain (ExtraTrees
    on Z_θ, 10% labels, one fixed split) lands on one target drawn from U(band[0], min(band[1], min_θ clean gain)).
    Returns ({θ index: y}, info) or (None, info)."""
    for t in range(tries):
        k = int(rng.integers(1, min(5, X.shape[1]) + 1))
        cols = rng.choice(X.shape[1], size=k, replace=False)
        op = str(rng.choice(["row", "sym"]))
        P = row_norm(A) if op == "row" else sym_norm(A)
        Xs = X[:, cols]; PX = P @ Xs
        C = int(rng.integers(C_RANGE[0], C_RANGE[1] + 1))
        alpha = rng.uniform(*ALPHA_RANGE)
        h = int(rng.integers(8, 33))
        W1 = rng.standard_normal((k, h)) / np.sqrt(k) * rng.uniform(1.0, 3.0)
        b1 = rng.standard_normal(h) * 0.5
        W2 = rng.standard_normal((h, C))
        prior = 0.5 * np.log(rng.dirichlet(np.full(C, alpha)) + 1e-3)[None]
        order = rng.permutation(len(Xs)); repl = rng.integers(0, C, len(Xs))
        split_seed = int(rng.integers(1 << 31))
        zs, ys, g0 = [], [], []
        for th in thetas:
            z = np.cos(th) * Xs + np.sin(th) * PX
            z = ((z - z.mean(0)) / (z.std(0) + 1e-6)).astype(np.float32)
            L = np.tanh(z @ W1 + b1) @ W2
            L = (L - L.mean(0)) / (L.std(0) + 1e-6) + prior
            y = L.argmax(1)
            zs.append(z); ys.append(y)
            g0.append(_oracle_gain(z, y, np.random.default_rng(split_seed))[2] if np.bincount(y, minlength=C).min() >= 3 else -1.0)
        if min(g0) < band[0] + close:
            continue
        target = rng.uniform(band[0], min(band[1], min(g0)))
        out, per = {}, []
        for j, (z, y0) in enumerate(zip(zs, ys)):
            def noisy(f, y0=y0):
                y = y0.copy(); m = order[: int(round(f * len(y)))]; y[m] = repl[m]
                return y
            best = (abs(g0[j] - target), 0.0, g0[j])
            lo, hi = 0.0, 1.0
            for _ in range(bisect):
                if best[0] <= close:
                    break
                f = (lo + hi) / 2
                gf = _oracle_gain(z, noisy(f), np.random.default_rng(split_seed))[2]
                best = min(best, (abs(gf - target), f, gf))
                lo, hi = (f, hi) if gf > target else (lo, f)
            y = noisy(best[1])
            if best[0] > TOL or np.bincount(y, minlength=C).min() < 3:
                break
            out[j] = y.astype(np.int64)
            per.append(dict(theta=round(thetas[j], 4), flip=round(best[1], 4), gain=round(best[2], 4), clean_gain=round(g0[j], 4),
                            majority=round(float(np.bincount(y).max() / len(y)), 4)))
        if len(out) == len(thetas):
            return out, dict(mech="Z", C=C, alpha=float(alpha), k=k, op=op, target=round(target, 4), tries=t + 1, per_theta=per)
    return None, dict(mech="Z", tries=tries)
