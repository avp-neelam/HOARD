"""Loaders for the real evaluation graphs .

facebook and lastfm-asia are read from their authors' releases, which scripts/01_data.sh fetches and
load_release checks by hash (docs/PREREG.md, amendments 1 and 2).
"""
from __future__ import annotations

import numpy as np

from hoard.graph_ops import to_csr
from hoard.generators import Task

DATA_ROOT = "data/pyg"

EVAL_SETS = {
    # name: (loader, metric)
    "amazon-ratings": ("hetero:Amazon-ratings", "acc"),
    "questions": ("hetero:Questions", "ap"),
    "roman-empire": ("hetero:Roman-empire", "acc"),
    "tolokers": ("hetero:Tolokers", "ap"),
    "pubmed": ("planetoid:PubMed", "acc"),
    "wiki-cs": ("wikics", "acc"),
    "facebook": ("release:facebook", "acc"),  # PyG's host is gone: the authors' UCI deposit (PREREG amendment 2)
    "lastfm-asia": ("release:lastfm-asia", "acc"),  # PyG's host is gone: original SNAP release (PREREG amendment 1)
    # Final-test additions (docs/PREREG.md): only loaded with FINAL_EVAL=1 via hoard.data.
    "minesweeper": ("hetero:Minesweeper", "ap"),
    "amazon-photo": ("amazon:Photo", "acc"),
    "coauthor-cs": ("coauthor:CS", "acc"),
    "citeseer": ("planetoid:CiteSeer", "acc"),
    "actor": ("actor", "acc"),
}


RELEASES = {
    # name: (zip, sha256, member prefix inside the zip, label column)
    "lastfm-asia": ("data/snap/lastfm_asia.zip", "51acb78a923bb223ed6e61be88f91122fb29adca3f07beff7289cafd98601d47",
                    "lasftm_asia/lastfm_asia_", "target"),  # snap.stanford.edu/data/lastfm_asia.zip (folder misspelled there)
    "facebook": ("data/uci/facebook_large.zip", "fa2f5c4bcb806695873acaba2769c318aa41085417074ae0406fe7c450a4e0d8",
                 "facebook_large/musae_facebook_", "page_type"),  # archive.ics.uci.edu dataset 527, CC BY 4.0
}


def load_release(name: str) -> Task:
    """The authors' original release: binary feature indicators, edges, one label column (text labels in sorted order)."""
    import csv
    import hashlib
    import io
    import json
    import zipfile
    path, sha, d, col = RELEASES[name]
    raw = open(path, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == sha, f"{path} is not the pre-registered file"
    z = zipfile.ZipFile(io.BytesIO(raw))
    rows = list(csv.DictReader(io.TextIOWrapper(z.open(d + "target.csv"), "utf-8")))
    n = len(rows)
    classes = {c: i for i, c in enumerate(sorted({r[col] for r in rows}, key=lambda c: (len(c), c) if c.isdigit() else (0, c)))}
    y = np.empty(n, np.int64)
    y[[int(r["id"]) for r in rows]] = [classes[r[col]] for r in rows]
    feats = {int(k): v for k, v in json.loads(z.read(d + "features.json")).items()}
    X = np.zeros((n, 1 + max(max(v) for v in feats.values() if v)), np.float32)
    for i, v in feats.items():
        X[i, v] = 1.0
    E = np.loadtxt(io.TextIOWrapper(z.open(d + "edges.csv"), "utf-8"), delimiter=",", skiprows=1, dtype=np.int64).T
    return Task(to_csr(E, n), X, y, int(y.max() + 1), dict(family="real", name=name))


def load_real(name: str) -> Task:
    import torch_geometric.datasets as D

    spec, _ = EVAL_SETS[name]
    if spec.startswith("release:"):
        return load_release(spec.split(":")[1])
    if spec.startswith("hetero:"):
        ds = D.HeterophilousGraphDataset(f"{DATA_ROOT}/hetero", spec.split(":")[1])
    elif spec.startswith("planetoid:"):
        ds = D.Planetoid(f"{DATA_ROOT}/planetoid", spec.split(":")[1])
    elif spec == "wikics":
        ds = D.WikiCS(f"{DATA_ROOT}/wikics", is_undirected=True)
    elif spec.startswith("amazon:"):
        ds = D.Amazon(f"{DATA_ROOT}/amazon", spec.split(":")[1])
    elif spec.startswith("coauthor:"):
        ds = D.Coauthor(f"{DATA_ROOT}/coauthor", spec.split(":")[1])
    elif spec == "actor":
        ds = D.Actor(f"{DATA_ROOT}/actor")
    else:
        raise KeyError(name)
    g = ds[0]
    n = g.num_nodes
    A = to_csr(g.edge_index.numpy(), n)
    y = g.y.numpy().astype(np.int64)
    return Task(A, g.x.numpy().astype(np.float32), y, int(y.max() + 1), dict(family="real", name=name))
