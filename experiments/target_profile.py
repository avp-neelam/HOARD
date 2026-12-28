"""Label-signal profile of a real target and the frozen target rule for the GraphPFN continuation (docs/PREREG.md, A5).

  python experiments/target_profile.py --datasets roman-empire:wiki-cs:pubmed:amazon-ratings:questions
  FINAL_EVAL=1 python experiments/target_profile.py --datasets <the 8 test datasets>   # after the freeze

Profile (training and validation labels only, never test labels): for split seeds 0..4 of the standard 10% split
(hoard.data.few_label_split), an ExtraTrees classifier (100 trees, min_samples_leaf=2) is fitted on the
training nodes of each view and scored on the validation nodes; the profile is the mean normalized gain
(acc − maj) / (1 − maj) per view. Views: F = X, N = [ÂX, Â²X], C = X − ÂX, S = structural descriptors
(teachers.struct_descriptors). Homophily: class-adjusted (Platonov et al., 2023a) over edges whose two ends are training
nodes, averaged over the same splits.

Rule (frozen in docs/PREREG.md):
  eligible   spread = max − min of (s_F, s_N, s_C, s_S) ≥ 0.10 and max ≥ 0.10
  matched    teachers of the views with s ≥ max − 0.05, plus H if adjusted homophily < 0.1, plus L if > 0.4
  mismatched teachers of the views with s ≤ min + 0.05, plus L if adjusted homophily < 0.1, plus H if > 0.4
  targets    among eligible test datasets, the two with the largest spread (ties: alphabetical)
Writes results/target_profiles/<name>.json and prints the rule's decision.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hoard.graph_ops import row_norm  # noqa: E402
from hoard.data import few_label_split, load_real  # noqa: E402
from hoard.teachers import struct_descriptors  # noqa: E402

VIEWS = "FNCS"
SEEDS = range(5)
ELIG_SPREAD, ELIG_MAX, NEAR, H_LO, H_HI = 0.10, 0.10, 0.05, 0.1, 0.4


def adjusted_homophily(A: sp.coo_matrix, y: np.ndarray, nodes: np.ndarray) -> float:
    keep = np.zeros(len(y), bool); keep[nodes] = True
    m = keep[A.row] & keep[A.col]
    r, c = A.row[m], A.col[m]
    if len(r) == 0:
        return float("nan")
    h = float((y[r] == y[c]).mean())
    deg = np.bincount(r, minlength=len(y))
    p = np.bincount(y, weights=deg, minlength=int(y.max()) + 1); p = p / p.sum()
    s = float((p ** 2).sum())
    return (h - s) / max(1 - s, 1e-9)


def profile(name: str) -> dict:
    from sklearn.ensemble import ExtraTreesClassifier
    g, y = load_real(name)
    A = sp.csr_matrix((np.ones(g.edge_index.shape[1], np.float32), (g.edge_index[0], g.edge_index[1])), shape=(g.n, g.n))
    P = row_norm(A); X = g.x; PX = P @ X
    V = dict(F=X, N=np.concatenate([PX, P @ PX], 1), C=X - PX, S=struct_descriptors(A))
    gains = {k: [] for k in VIEWS}; hom = []
    for seed in SEEDS:
        tr, va, _ = few_label_split(y, 0.1, seed)
        maj = float((y[va] == np.bincount(y[tr]).argmax()).mean())
        for k in VIEWS:
            clf = ExtraTreesClassifier(100, min_samples_leaf=2, n_jobs=-1, random_state=seed).fit(V[k][tr], y[tr])
            gains[k].append((float((clf.predict(V[k][va]) == y[va]).mean()) - maj) / max(1 - maj, 1e-6))
        hom.append(adjusted_homophily(A.tocoo(), y, tr))
    s = {k: round(float(np.mean(v)), 4) for k, v in gains.items()}
    return dict(dataset=name, profile=s, homophily_adj=round(float(np.nanmean(hom)), 4), n=g.n, C=int(y.max()) + 1)


def decide(p: dict) -> dict:
    s, h = p["profile"], p["homophily_adj"]
    hi, lo = max(s.values()), min(s.values())
    matched = [k for k in VIEWS if s[k] >= hi - NEAR]
    mism = [k for k in VIEWS if s[k] <= lo + NEAR and k not in matched]
    if h < H_LO:
        matched.append("H"); mism.append("L")
    elif h > H_HI:
        matched.append("L"); mism.append("H")
    return dict(spread=round(hi - lo, 4), eligible=bool(hi - lo >= ELIG_SPREAD and hi >= ELIG_MAX),
                matched=":".join(matched), mismatched=":".join(mism))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out", default=str(ROOT / "results/target_profiles"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in a.datasets.split(":"):
        p = profile(name); p.update(decide(p)); rows.append(p)
        (out / f"{name}.json").write_text(json.dumps(p, indent=1))
        print(json.dumps(p), flush=True)
    elig = sorted([r for r in rows if r["eligible"]], key=lambda r: (-r["spread"], r["dataset"]))
    print("targets (top 2 eligible by spread):", [(r["dataset"], r["matched"], r["mismatched"]) for r in elig[:2]])


if __name__ == "__main__":
    main()
