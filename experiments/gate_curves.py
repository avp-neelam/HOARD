"""Gate weights during fine-tuning ("under the hood" figure, appendix; PREREG amendment 4). Reruns only the mix-val arm of
H1 with logging on: same checkpoints, splits and seeds as the held-out run. Descriptive: its scores are not new evidence.
  FINAL_EVAL=1 python experiments/gate_curves.py --real citeseer --budgets 0.05:0.1 --out results/transfer_eval/gate_curves
Writes <out>/<dataset>_curves.csv (one row per epoch: weights after that epoch's gate step; validation score every 5th
epoch) and <out>/<dataset>_runs.csv (one row per run: weights at the best validation point, val, test, epochs run).
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import torch

import eval_transfer as E


def trace_run(enc, b, y, split, metric, device, seed):
    E.TRACE = []
    te, va = E.finetune(enc, b, y, *split, metric, device, seed=seed)
    t, E.TRACE = E.TRACE, None
    return te, va, dict(E.LAST_GATE), pd.DataFrame(t, columns=["epoch", *(f"gate_{n}" for n in enc.names), "val"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True); ap.add_argument("--budgets", default="0.05:0.1")
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--pt-seeds", type=int, default=3)
    ap.add_argument("--ckpts", default="checkpoints/transfer/expI/sup-{m}_sage_s%d/ckpt_100.pt")
    ap.add_argument("--frozen", action="store_true", help="freeze the experts: only gate and head train (amendment 5)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    encs = [E.load_encoder(f"mix-val@{a.ckpts % i}", dev, 0)[0] for i in range(a.pt_seeds)]
    if a.frozen:
        for enc in encs:
            enc.experts.requires_grad_(False)
    for name in a.real.split(":"):
        g, y = E.load_real(name)
        b, metric, curves, runs = E.Batch([g], dev), E.METRIC.get(name, "acc"), [], []
        for budget in map(float, a.budgets.split(":")):
            for seed in range(a.seeds):
                split = E.few_label_split(y, budget, seed)
                for i, enc in enumerate(encs):
                    te, va, gate, t = trace_run(enc, b, y, split, metric, dev, seed)
                    k = dict(dataset=name, budget=budget, seed=seed, pt_seed=i)
                    curves.append(t.assign(**k)); runs.append(dict(k, val=va, test=te, epochs=len(t), **gate))
        pd.concat(curves).to_csv(out / f"{name}_curves.csv", index=False)
        pd.DataFrame(runs).to_csv(out / f"{name}_runs.csv", index=False)
        print(name, len(runs), "runs", flush=True)


if __name__ == "__main__":
    main()
