"""Data check of the fresh datasets (PREREG amendment 7): sizes, classes, homophily and split sizes. No model is loaded or trained.
  FRESH_EVAL=1 python experiments/check_fresh.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hoard.data import FEAT_DIM, FRESH_SETS, METRIC, few_label_split, load_real  # noqa: E402

rows = []
for name in FRESH_SETS:
    g, y = load_real(name); e = g.edge_index; c = np.bincount(y)
    assert np.isfinite(g.x).all() and g.x.shape == (len(y), FEAT_DIM) and (c > 0).all() and y.min() == 0 and e.max() < len(y) and (e[0] != e[1]).all()
    k = np.unique(e[0] * len(y) + e[1]); assert len(k) == e.shape[1] and np.array_equal(k, np.unique(e[1] * len(y) + e[0]))  # no duplicates, symmetric
    for b in (.01, .05, .1):
        for s in range(10):
            a = few_label_split(y, b, s); assert len(np.unique(np.concatenate(a))) == len(y) and set(y[a[0]]) == set(y)
    rows.append(dict(dataset=name, nodes=len(y), edges=e.shape[1] // 2, classes=len(c), smallest=c.min() / len(y), largest=c.max() / len(y), degree=e.shape[1] / len(y),
                     isolated=len(y) - len(np.unique(e[0])), edge_homophily=(y[e[0]] == y[e[1]]).mean(), train_1=len(few_label_split(y, .01, 0)[0]), train_10=len(few_label_split(y, .1, 0)[0]), metric=METRIC.get(name, "acc")))
    print(rows[-1], flush=True)
o = Path("rerun/transfer_eval/fresh_check"); o.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).round(4).to_csv(o / "datasets.csv", index=False); print("data check passed")
