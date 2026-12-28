"""In-context evaluation of a GraphPFN checkpoint under the GraphPFN paper's protocol (A5).

GPFN_CKPT selects the checkpoint (see export_graphpfn_ckpt.py); the default is the released GraphPFN-1.3.

Protocol (GraphPFN paper, Sec. 5.1 and App. D; config paper/exp/graphpfn/eval/main/icl/10/*/evaluation.toml):
random 10%/10%/80% train/val/test split, 10 seeds, 10-member ensemble, 8 random features,
"standard" feature scaling, PCA to 64 dims on amazon-ratings and questions only.
Metric: accuracy (multiclass), average precision (binary). The paper's split.npz files are not
public, so splits here are our own random 10/10/80 (seeded): expect agreement within about a point, not exactly.

  python experiments/eval_graphpfn.py --run-dir results/graphpfn_eval/x --datasets wiki-cs:pubmed --seeds 10
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CKPT = os.environ.get("GPFN_CKPT", "hf://eremeev-d/graphpfn-1.3/graphpfn-adapters-1_3.pt")

# Paper values, GraphPFN (ICL), mean ± std over 10 seeds (arXiv 2509.21489v4: Table 2 p.8, Table 8 p.15).
PAPER = {
    "amazon-ratings": (44.94, 0.15, "Table 2"),
    "facebook": (92.42, 0.21, "Table 2"),
    "pubmed": (90.50, 0.15, "Table 2"),
    "questions": (21.38, 0.21, "Table 2"),
    "wiki-cs": (82.01, 0.19, "Table 2"),
    "roman-empire": (64.47, 0.29, "Table 8"),
    "lastfm-asia": (85.47, 0.37, "Table 8"),
}
PCA64 = {"amazon-ratings", "questions",  # GraphPFN paper
         "amazon-photo", "lastfm-asia"}  # A5 targets, 745 and 7,842 raw features (PREREG amendment 3)
STOP = False


def append_row(path: Path, row: dict):
    """Append one row; if it brings new columns (e.g. AP/AUC on binary tasks), rewrite with the union."""
    df = pd.DataFrame([row])
    if path.exists():
        cols = pd.read_csv(path, nrows=0).columns.tolist()
        if set(df.columns) - set(cols):
            old = pd.read_csv(path)
            pd.concat([old, df], ignore_index=True).to_csv(path, index=False)
            return
        df = df.reindex(columns=cols)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def done_keys(path: Path, cols: list[str]) -> set:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(map(tuple, df[cols].astype(str).values.tolist()))


def _on_usr1(*_):
    global STOP
    STOP = True


def load_pyg(name: str):
    import torch_geometric.datasets as D
    R = "data/pyg"
    if name in ("amazon-ratings", "roman-empire", "questions"):
        return D.HeterophilousGraphDataset(f"{R}/hetero", {"amazon-ratings": "Amazon-ratings",
                                           "roman-empire": "Roman-empire", "questions": "Questions"}[name])[0]
    if name == "pubmed":
        return D.Planetoid(f"{R}/planetoid", "PubMed")[0]
    if name == "wiki-cs":
        return D.WikiCS(f"{R}/wikics", is_undirected=True)[0]
    # Final-test datasets (docs/PREREG.md): same lock and same loader (raw features) as the transfer experiments.
    from hoard.data import TEST_SETS
    if name not in TEST_SETS:
        raise KeyError(name)
    if os.environ.get("FINAL_EVAL") != "1":
        raise PermissionError(f"{name} is a frozen final-test dataset (docs/PREREG.md); set FINAL_EVAL=1 only for the final run")
    import torch
    from torch_geometric.data import Data
    from hoard.real_data import load_real
    t = load_real(name)
    A = t.A.tocoo()
    return Data(x=torch.from_numpy(t.X), y=torch.from_numpy(t.y), num_nodes=len(t.y),
                edge_index=torch.from_numpy(np.stack([A.row, A.col]).astype(np.int64)))


def make_dataset(g, name, seed):
    import dgl
    from graphpfn import GraphDataset

    n = g.num_nodes
    y = g.y.squeeze().numpy().astype(np.int64)
    C = int(y.max() + 1)
    perm = np.random.default_rng(seed).permutation(n)
    n_tr, n_va = int(round(0.1 * n)), int(round(0.1 * n))
    masks = {k: np.zeros(n, bool) for k in ("train", "val", "test")}
    masks["train"][perm[:n_tr]] = True
    masks["val"][perm[n_tr:n_tr + n_va]] = True
    masks["test"][perm[n_tr + n_va:]] = True
    ei = g.edge_index.numpy()
    graph = dgl.graph((ei[0], ei[1]), num_nodes=n)
    ds = GraphDataset(name=name, graph=graph, features={"other": g.x.numpy().astype(np.float32)},
                      targets=y.astype(np.float32), masks=masks,
                      task_type="binclass" if C == 2 else "multiclass")
    return ds, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--datasets", default=",".join(PAPER))
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    signal.signal(signal.SIGUSR1, _on_usr1)

    import torch
    from graphpfn import predict_icl
    from graphpfn.inference.util import compute_metrics

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(dict(
        args=vars(args), checkpoint=CKPT, protocol="random 10/10/80, standard scaling, PCA64 on " + "/".join(sorted(PCA64)),
        gpu=torch.cuda.get_device_name(0), torch=torch.__version__), indent=1))
    out = run_dir / "scores.csv"
    done = done_keys(out, ["dataset", "seed"])
    # ":" also separates, since commas can't pass through `sbatch --export`
    names = [s for s in args.datasets.replace(":", ",").split(",") if s]
    k, total = 0, len(names) * args.seeds
    for name in names:
        g = load_pyg(name)
        for seed in range(args.seeds):
            k += 1
            if STOP:
                break
            if (name, str(seed)) in done:
                continue
            ds, C = make_dataset(g, name, seed)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            P = predict_icl(dataset=ds, model_kwargs={"checkpoint": CKPT},
                            preprocessing_kwargs={"other_transform": "standard",
                                                  **({"d_pca": 64} if name in PCA64 else {})},
                            device="cuda:0")
            dt = time.time() - t0
            m = ds.masks["test"]
            met = compute_metrics(y_true=ds.targets[m], y_pred=P[m], task_type=ds.task_type)
            metric = "average_precision" if C == 2 else "accuracy"
            row = dict(dataset=name, seed=seed, n=g.num_nodes, C=C, n_ctx=int(ds.masks["train"].sum()),
                       pca=name in PCA64, metric=metric, value=100 * float(met[metric]),
                       paper=PAPER.get(name, (None,))[0], paper_std=PAPER.get(name, (None, None))[1],
                       paper_table=PAPER.get(name, (None, None, None))[2],
                       sec=dt, gpu_mem_gb=torch.cuda.max_memory_allocated() / 2**30)
            append_row(out, row)
            print(f"[{k}/{total}]", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
