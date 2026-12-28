"""Convert the released GraphPFN-1.3 adapters into the checkpoint format GraphPFN's pretrain.py loads
(`base_checkpoint`: {"model_ema": {"module.<key>": tensor}}), checking every key against the paper's model.

  python experiments/convert_graphpfn_ckpt.py   # writes checkpoints/graphpfn-1.3-converted.pt
"""
from __future__ import annotations

import glob
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "third_party" / "graphpfn_paper"
sys.path[:0] = [str(PAPER), str(ROOT)]
os.environ.setdefault("DGLBACKEND", "pytorch")


def main():
    import torch
    from lib.graphpfn.model import GraphPFN

    src = glob.glob(str(ROOT / "hf_cache/hub/models--eremeev-d--graphpfn-1.3/snapshots/*/graphpfn-adapters-1_3.pt"))
    if not src:
        sys.exit("released adapters not in hf_cache/ (see scripts/05_graphpfn.sh)")
    released = torch.load(src[0], map_location="cpu", weights_only=False)["state_dict"]

    base = tomllib.loads((PAPER / "exp/graphpfn/pretrain/main/pretrain.toml").read_text())["base_config"]
    model = GraphPFN(**base.get("model", {}))
    target = model.state_dict()

    # Try the key forms the two codebases may use; pick the one where every released key exists in the model.
    candidates = {
        "as-is": lambda k: k,
        "strip tfm.module.": lambda k: k.replace("tfm.module.", "", 1),
        "tfm.module. -> tfm.": lambda k: k.replace("tfm.module.", "tfm.", 1),
    }
    best = None
    for name, fn in candidates.items():
        mapped = {fn(k): v for k, v in released.items()}
        hits = sum(k in target for k in mapped)
        shape_ok = all(k in target and target[k].shape == v.shape for k, v in mapped.items())
        print(f"{name:24s} keys matched {hits}/{len(mapped)}  shapes ok={shape_ok}")
        if hits == len(mapped) and shape_ok and best is None:
            best = (name, mapped)
    if best is None:
        print("model keys (first 10):", list(target)[:10])
        print("released keys (first 10):", list(released)[:10])
        sys.exit("no key mapping matches every released tensor: inspect and add a mapping")

    name, mapped = best
    trainable = {k for k, p in model.named_parameters() if p.requires_grad}
    covered = trainable & set(mapped)
    print(f"using '{name}': {len(mapped)} tensors; covers {len(covered)}/{len(trainable)} trainable params "
          f"(the rest of the model is the frozen LimiX backbone, loaded separately)")
    if trainable - set(mapped):
        print("WARNING trainable params NOT in released adapters (start from init):", sorted(trainable - set(mapped))[:10])
    out = ROOT / "checkpoints" / "graphpfn-1.3-converted.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save({"model_ema": {f"module.{k}": v for k, v in mapped.items()}}, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
