"""Continue pretraining the released GraphPFN-1.3 for a few steps (A5), in one of three arms with equal steps:
generic (GraphPFN's own prior), or matched / mismatched (that prior mixed 50/50 with episodes from our teachers).

  HOARD_MIX_P=0                      python experiments/continue_graphpfn.py --arm generic    --output exp/target/generic/run
  HOARD_MIX_P=0.5 HOARD_MECHS=N:L    python experiments/continue_graphpfn.py --arm matched    --output exp/target/amazon-photo/matched/run
  HOARD_MIX_P=0.5 HOARD_MECHS=C:H    python experiments/continue_graphpfn.py --arm mismatched --output exp/target/amazon-photo/mismatched/run

Run from the project root in the env/pretrain.yml environment. The base config is GraphPFN's
third_party/graphpfn_paper/exp/graphpfn/pretrain/main/pretrain.toml; only the fields in `overrides` change.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "third_party" / "graphpfn_paper"
for p in (str(PAPER), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("DGLBACKEND", "pytorch")

# Top level on purpose: GraphPFN's DataLoader workers use "spawn", which re-imports this module,
# so the mixture is installed in every worker as well as the main process.
from hoard.graphpfn_bridge import install_mixture, pure_prior  # noqa: E402

MIX_P = float(os.environ.get("HOARD_MIX_P", "0"))
# HOARD_MECHS=C:H: the teachers whose episodes are mixed in.
MECHS = [m for m in os.environ.get("HOARD_MECHS", "").split(":") if m] or None
install_mixture(MIX_P, mechs=MECHS)

CONVERTED = ROOT / "checkpoints" / "graphpfn-1.3-converted.pt"


def overrides(cfg: dict, n_gpus: int, steps: int) -> dict:
    """Start from GraphPFN-1.3, 160 graphs per step, warmup scaled to the run length, no real-graph evaluation while training."""
    cfg = json.loads(json.dumps(cfg))
    cfg["base_checkpoint"] = str(CONVERTED)
    cfg["n_steps"] = steps
    # 160 graphs/step as in the original 8-GPU × 20-accumulation run (batch_size 1 per GPU)
    cfg["n_gradient_accumulation_steps"] = max(1, 160 // n_gpus)
    cfg["lr_scheduler"]["n_warmup_steps"] = max(1, steps // 10)
    # real graphs are evaluated afterwards, by eval_graphpfn.py
    cfg["evaluation_data"]["real"] = []
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["generic", "matched", "mismatched"], required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--n-gpus", type=int, default=1)
    ap.add_argument("--epoch-size", type=int, default=None, help="steps between evaluations (default: pretrain.toml)")
    ap.add_argument("--seed", type=int, default=None, help="training seed: initialization, dropout and episode draws (default: pretrain.toml, 0)")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--continue", dest="continue_", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if (args.arm != "generic") != (MIX_P > 0):
        sys.exit(f"--arm {args.arm} but HOARD_MIX_P={MIX_P}: set HOARD_MIX_P=0.5 for matched/mismatched, 0 for generic")
    if (args.arm != "generic") != bool(MECHS):
        sys.exit(f"--arm {args.arm} needs HOARD_MECHS (and only matched/mismatched use it)")
    if not CONVERTED.exists():
        sys.exit(f"missing {CONVERTED}: run experiments/convert_graphpfn_ckpt.py first")

    import lib
    import bin.graphpfn.pretrain as pretrain

    base = tomllib.loads((PAPER / "exp/graphpfn/pretrain/main/pretrain.toml").read_text())["base_config"]
    cfg = overrides(base, args.n_gpus, args.steps)
    if args.epoch_size:
        cfg["epoch_size"] = args.epoch_size
    if args.seed is not None:
        cfg["seed"] = args.seed
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / f"{out.name}.arm.json").write_text(json.dumps(
        dict(arm=args.arm, mix_p=MIX_P, mechs=MECHS, steps=args.steps, n_gpus=args.n_gpus, tiny=args.tiny, seed=cfg["seed"],
             graphs_per_step=cfg["n_gradient_accumulation_steps"] * args.n_gpus), indent=1))
    # The paper code finds its "project root" via pyproject.toml next to lib/ and requires cwd == root. Here the
    # root is this repository (relative paths like ./checkpoints/LimiX-16M.ckpt resolve against it), and run outputs
    # must live under <root>/exp/ (pretrain.py names the run by output.parent relative to exp/).
    lib.env._PROJECT_DIR = ROOT
    # Record the vendored commit; this repository's own revision would be misleading.
    lib.util.get_git_revision_hash = lambda: "graphpfn-paper@3b9b115+hoard"
    if ROOT / "exp" not in out.resolve().parents:
        sys.exit(f"--output must be under {ROOT / 'exp'} (GraphPFN's pretrain names runs relative to exp/)")
    # GraphPFN's in-training synthetic evaluation draws from the (patched) prior sampler; keep it on GraphPFN's own
    # prior so the logged "synthetic" score means the same thing in every arm.
    _eval = pretrain.get_synthetic_eval_dataset

    def eval_on_graphpfn_prior(*a, **k):
        with pure_prior():
            return _eval(*a, **k)

    pretrain.get_synthetic_eval_dataset = eval_on_graphpfn_prior
    lib.init()
    pretrain.main(cfg, output=out, force=args.force, continue_=args.continue_, tiny=args.tiny)


if __name__ == "__main__":
    main()
