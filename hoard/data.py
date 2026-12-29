"""The single shared config and data-loading module: no script keeps its own split or preprocessing code. Everything a model sees goes through `featurize`, and every few-label split through
`few_label_split`.

Frozen lists: DEV_SETS may be looked at freely; TEST_SETS are not loaded by any script until the final
evaluation (load_real refuses unless FINAL_EVAL=1).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

FEAT_DIM = 32        # every graph, synthetic or real, is featurized to this width
LABEL_CH = 8         # in-context label channels (max classes per pretraining task)
IN_DIM = FEAT_DIM + LABEL_CH + 1  # features + label one-hot + "is labeled" flag (zeros unless in-context)
BUDGETS = (0.01, 0.10)  # downstream label budgets (fraction of nodes labeled for training)

# Development datasets.
DEV_SETS = ("amazon-ratings", "pubmed", "questions", "wiki-cs", "roman-empire")
# Final test: frozen at pre-registration, untouched until the final evaluation (see docs/PREREG.md).
TEST_SETS = ("tolokers", "minesweeper", "facebook", "lastfm-asia", "amazon-photo", "coauthor-cs", "citeseer", "actor")
# Fresh real datasets (docs/PREREG.md, amendment 7): never used before the amendment was frozen.
FRESH_SETS = ("cora", "dblp", "amazon-computers", "coauthor-physics", "github", "squirrel", "chameleon", "artnet-exp")
METRIC = {"questions": "ap", "tolokers": "ap", "minesweeper": "ap", "github": "ap", "artnet-exp": "ap"}  # binary, imbalanced: average precision

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus_v1"


# ------------------------------------------------------------------ graphs

@dataclass
class Graph:
    """One graph as the models see it: symmetric edge list (both directions), featurized x."""

    edge_index: np.ndarray  # (2, m) int64, both directions, no self-loops
    x: np.ndarray           # (n, FEAT_DIM) float32
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.x.shape[0]


def featurize(X: np.ndarray, d: int = FEAT_DIM, seed: int = 0) -> np.ndarray:
    """Standardize, then PCA down to d (or zero-pad up to d). Same for synthetic and real graphs."""
    X = np.asarray(X, dtype=np.float64)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    if X.shape[1] > d:
        from sklearn.decomposition import PCA
        X = PCA(d, random_state=seed, svd_solver="randomized").fit_transform(X)
        X = X / (X[:, :1].std() + 1e-6)  # top component to unit scale; keeps the spectrum's shape
    else:
        X = np.pad(X, ((0, 0), (0, d - X.shape[1])))
    return np.clip(X, -10, 10).astype(np.float32)


def csr_to_edges(A: sp.csr_matrix) -> np.ndarray:
    A = A.tocoo()
    keep = A.row != A.col
    return np.stack([A.row[keep], A.col[keep]]).astype(np.int64)


def graph_stats(A: sp.csr_matrix) -> dict:
    """Graph statistics: size, degree, clustering, density."""
    A = A.tocsr().astype(np.float64)
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    tri = np.asarray((A @ A).multiply(A).sum(1)).ravel() / 2
    pairs = deg * (deg - 1) / 2
    clust = np.where(pairs > 0, tri / np.maximum(pairs, 1), 0.0)
    return dict(n=int(n), deg_mean=float(deg.mean()), deg_cv=float(deg.std() / max(deg.mean(), 1e-9)),
                deg_max_ratio=float(deg.max() / max(deg.mean(), 1e-9)), clustering=float(clust.mean()),
                density=float(deg.sum() / max(n * (n - 1), 1)))


# ------------------------------------------------------------------ splits

def few_label_split(y: np.ndarray, budget: float, seed: int, val_ratio: float = 1.0):
    """Few-label split: `budget` of nodes for training, as many again for validation, the rest test.
    budget >= 1.0 means full supervision: 50% train, 25% validation, 25% test.

    At least one training node per class when possible (so every class has a prototype).
    Validation is as small as training: in a real few-label setting nobody has a big validation set.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    if budget >= 1.0:  # "full supervision": the standard 50 / 25 / 25 split (a 100% budget leaves nothing to test)
        perm = rng.permutation(n)
        a, b = n // 2, n // 2 + n // 4
        return np.sort(perm[:a]), np.sort(perm[a:b]), np.sort(perm[b:])
    n_tr = max(int(round(budget * n)), 2)
    perm = rng.permutation(n)
    tr = list(perm[:n_tr])
    seen = set(y[tr].tolist())
    for c in np.unique(y):
        if c not in seen:
            tr.append(int(rng.choice(np.flatnonzero(y == c))))
    tr = np.array(sorted(set(tr)))
    rest = np.setdiff1d(perm, tr)
    rest = rest[rng.permutation(len(rest))]
    n_va = max(int(round(val_ratio * len(tr))), 2)
    return tr, np.sort(rest[:n_va]), np.sort(rest[n_va:])


# ------------------------------------------------------------------ corpus IO

def save_shard(path: Path, graphs: list[Graph], labels: list[dict[str, np.ndarray]]):
    """Concatenate graphs into one npz: x (float16), edges (int32, local ids), labels per teacher (int8)."""
    n = np.array([g.n for g in graphs]); m = np.array([g.edge_index.shape[1] for g in graphs])
    keys = sorted({k for L in labels for k in L})
    arrs = dict(n=n, m=m, x=np.concatenate([g.x for g in graphs]).astype(np.float16),
                edges=np.concatenate([g.edge_index for g in graphs], 1).astype(np.int32))
    for k in keys:  # -1 where a graph has no labeling under this teacher key
        arrs[f"y:{k}"] = np.concatenate([L.get(k, np.full(g.n, -1)) for g, L in zip(graphs, labels)]).astype(np.int8)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrs)
    (path.with_suffix(".meta.json")).write_text(json.dumps([g.meta for g in graphs]))


def load_shard(path: Path) -> tuple[list[Graph], list[dict[str, np.ndarray]]]:
    z = np.load(path)
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    ykeys = [k for k in z.files if k.startswith("y:")]
    no, mo = np.concatenate([[0], np.cumsum(z["n"])]), np.concatenate([[0], np.cumsum(z["m"])])
    graphs, labels = [], []
    for i in range(len(z["n"])):
        graphs.append(Graph(z["edges"][:, mo[i]:mo[i + 1]].astype(np.int64), z["x"][no[i]:no[i + 1]].astype(np.float32), meta[i]))
        L = {k[2:]: z[k][no[i]:no[i + 1]].astype(np.int64) for k in ykeys}
        labels.append({k: v for k, v in L.items() if v[0] >= 0})
    return graphs, labels


def load_corpus(split: str, corpus: Path = CORPUS_DIR):
    graphs, labels = [], []
    for p in sorted(corpus.glob(f"{split}-*.npz")):
        g, L = load_shard(p)
        graphs += g; labels += L
    if not graphs:
        raise FileNotFoundError(f"no {split} shards in {corpus} (run experiments/build_corpus.py)")
    return graphs, labels


# ------------------------------------------------------------------ real graphs

def load_real(name: str) -> tuple[Graph, np.ndarray]:
    """Real graph as (Graph, y). Test datasets need FINAL_EVAL=1."""
    if name in TEST_SETS and os.environ.get("FINAL_EVAL") != "1":
        raise PermissionError(f"{name} is a frozen final-test dataset (docs/PREREG.md); set FINAL_EVAL=1 only for the final run")
    if name in FRESH_SETS and os.environ.get("FRESH_EVAL") != "1":
        raise PermissionError(f"{name} is a fresh dataset (docs/PREREG.md, amendment 7); set FRESH_EVAL=1 only for the frozen run")
    from hoard.real_data import load_real as _load
    t = _load(name)
    g = Graph(csr_to_edges(t.A), featurize(t.X), dict(name=name, **graph_stats(t.A)))
    return g, t.y
