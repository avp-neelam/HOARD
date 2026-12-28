"""Export a continued run's EMA weights into the released GraphPFN-1.3 format, so the `graphpfn` package
(eval_graphpfn.py, via GPFN_CKPT) evaluates it exactly like the released checkpoint.

  python experiments/export_graphpfn_ckpt.py exp/target/generic/run checkpoints/graphpfn_export/generic.pt

Reverse of convert_graphpfn_ckpt.py: {"model_ema": {"module.<k>": t}} -> {"state_dict": {<k>: t}}, keeping exactly the
released keys (the edge-SSL head is a training-only extra and isn't part of the inference model).
Needs only torch; runs in either env.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def main(run: str, out: str):
    src = glob.glob(str(ROOT / "hf_cache/hub/models--eremeev-d--graphpfn-1.3/snapshots/*/graphpfn-adapters-1_3.pt"))
    if not src:
        sys.exit("released adapters not in hf_cache/ (see scripts/05_graphpfn.sh)")
    released = torch.load(src[0], map_location="cpu", weights_only=False)["state_dict"]
    ck = torch.load(Path(run) / "checkpoint.pt", map_location="cpu", weights_only=False)
    ema = {k[7:]: v for k, v in ck["model_ema"].items() if k.startswith("module.")}
    missing = [k for k in released if k not in ema]
    bad = [k for k in released if k in ema and ema[k].shape != released[k].shape]
    if missing or bad:
        sys.exit(f"missing {missing[:5]} shape mismatch {bad[:5]}")
    state = {k: ema[k].detach().to(released[k].dtype).clone() for k in released}
    moved = [float((state[k].float() - released[k].float()).norm() / (released[k].float().norm() + 1e-12)) for k in released]
    step = ck.get("step")
    print(f"{run}: step {step}, {len(state)} tensors; relative change vs released: "
          f"median {sorted(moved)[len(moved)//2]:.4f}, max {max(moved):.4f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "source": str(run), "step": step}, out)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
