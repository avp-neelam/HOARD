"""Sparse graph operators shared by the teachers and the evaluation.

Conventions: A_hat = D^{-1} A without self-loops; isolated nodes get an
identity row so aggregation leaves them unchanged.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def to_csr(edge_index: np.ndarray, n: int, symmetric: bool = True) -> sp.csr_matrix:
    """Unweighted adjacency from a (2, m) edge array, dropping self-loops/duplicates."""
    r, c = edge_index
    keep = r != c
    r, c = r[keep], c[keep]
    if symmetric:
        r, c = np.concatenate([r, c]), np.concatenate([c, r])
    A = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, n))
    A.data[:] = 1.0  # collapse duplicates
    A.sum_duplicates()
    A.data[:] = 1.0
    return A


def row_norm(A: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(A.sum(1)).ravel()
    iso = deg == 0
    inv = np.where(iso, 0.0, 1.0 / np.maximum(deg, 1e-12))
    A_hat = sp.diags(inv) @ A
    if iso.any():
        A_hat = A_hat + sp.diags(iso.astype(np.float32))
    return A_hat.tocsr().astype(np.float32)


def sym_norm(A: sp.csr_matrix) -> sp.csr_matrix:
    deg = np.asarray(A.sum(1)).ravel()
    inv = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    return (sp.diags(inv) @ A @ sp.diags(inv)).tocsr().astype(np.float32)


def context_label_histograms(A: sp.csr_matrix, y: np.ndarray, ctx: np.ndarray, C: int) -> np.ndarray:
    """One- and two-hop histograms of observed context labels.

    Leakage rule: a context node's own label never enters its features, including via
    two-hop paths v -> u -> v that return to v.
    """
    n = A.shape[0]
    Ah = row_norm(A)
    Y = np.zeros((n, C), dtype=np.float32)
    Y[ctx, y[ctx]] = 1.0
    H1 = Ah @ Y  # no self-loops, so v's own label is absent
    H2 = Ah @ H1
    back = np.asarray(Ah.multiply(Ah.T).sum(1)).ravel()  # weight of v->u->v paths
    H2[ctx] -= back[ctx, None] * Y[ctx]
    H2 = np.maximum(H2, 0.0)
    # Also expose how much labeled mass reached the node (reliability of the histogram).
    m1 = H1.sum(1, keepdims=True)
    m2 = H2.sum(1, keepdims=True)
    H1n = H1 / np.maximum(m1, 1e-8)
    H2n = H2 / np.maximum(m2, 1e-8)
    return np.concatenate([H1n, H2n, m1, m2], 1).astype(np.float32)
