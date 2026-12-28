"""Task container and the label-independent graph generators of the corpus."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from hoard.graph_ops import to_csr


@dataclass
class Task:
    """A synthetic or real node-classification task (context split is drawn later)."""

    A: sp.csr_matrix
    X: np.ndarray
    y: np.ndarray
    C: int
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.X.shape[0]


# ----------------------------------------------------------------- label-free graph generators

def sbm_edges(sizes_or_assign, B: np.ndarray, n_edges: float, rng) -> np.ndarray:
    """Sample an undirected multigraph with block-pair edge counts ~ Poisson.

    `B` is a (K, K) nonnegative compatibility matrix; it is rescaled so the expected total
    number of undirected edges equals `n_edges`.
    """
    assign = np.asarray(sizes_or_assign)
    K = B.shape[0]
    members = [np.flatnonzero(assign == k) for k in range(K)]
    sz = np.array([len(m) for m in members], dtype=float)
    pair_mass = np.triu(B * np.outer(sz, sz))
    pair_mass[np.diag_indices(K)] = np.diag(B) * sz * np.maximum(sz - 1, 0) / 2
    tot = pair_mass.sum()
    if tot <= 0:
        return np.zeros((2, 0), dtype=np.int64)
    counts = rng.poisson(pair_mass / tot * n_edges)
    rs, cs = [], []
    for a in range(K):
        for b in range(a, K):
            m = counts[a, b]
            if m == 0 or len(members[a]) == 0 or len(members[b]) == 0:
                continue
            rs.append(rng.choice(members[a], m))
            cs.append(rng.choice(members[b], m))
    if not rs:
        return np.zeros((2, 0), dtype=np.int64)
    return np.stack([np.concatenate(rs), np.concatenate(cs)])


def er_graph(n, deg, rng):
    m = int(n * deg / 2)
    return to_csr(rng.integers(0, n, size=(2, m)), n)


def latent_sbm_graph(n, deg, rng, K=None, p_ratio=None):
    """Community structure that is *not* tied to the labels (nuisance structure)."""
    K = K or int(rng.integers(2, 10))
    p_ratio = p_ratio or rng.uniform(3, 30)
    B = np.ones((K, K)) + np.eye(K) * (p_ratio - 1)
    assign = rng.integers(0, K, n)
    return to_csr(sbm_edges(assign, B, n * deg / 2, rng), n), assign


def hier_sbm_graph(n, deg, rng):
    """Two-level SBM: K1 super-communities each split into K2 sub-communities."""
    K1, K2 = int(rng.integers(2, 5)), int(rng.integers(2, 5))
    K = K1 * K2
    sup = np.repeat(np.arange(K1), K2)
    r_sub, r_sup = rng.uniform(5, 30), rng.uniform(2, 6)
    B = np.ones((K, K)) + (sup[:, None] == sup[None, :]) * (r_sup - 1)
    B = B + np.eye(K) * (r_sub - 1) * r_sup
    assign = rng.integers(0, K, n)
    return to_csr(sbm_edges(assign, B, n * deg / 2, rng), n), assign


def pa_graph(n, deg, rng):
    """Barabasi-Albert style preferential attachment (vectorized-ish)."""
    m = max(1, int(round(deg / 2)))
    rep = []
    src, dst = [], []
    for i in range(m + 1):
        for j in range(i):
            src.append(i); dst.append(j); rep += [i, j]
    rep = np.array(rep, dtype=np.int64).tolist()
    for v in range(m + 1, n):
        pick = set()
        while len(pick) < m:
            pick.add(rep[rng.integers(len(rep))])
        for u in pick:
            src.append(v); dst.append(u); rep += [v, u]
    return to_csr(np.array([src, dst]), n)


def geometric_graph(n, deg, rng, dim=2):
    """Random geometric graph via k-nearest neighbours in a latent space."""
    from sklearn.neighbors import NearestNeighbors

    P = rng.uniform(size=(n, dim))
    k = max(1, int(round(deg / 2)))
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(P).kneighbors(P)
    src = np.repeat(np.arange(n), k)
    return to_csr(np.stack([src, idx[:, 1:].ravel()]), n), P
