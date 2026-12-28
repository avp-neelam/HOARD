"""Pretraining: one backbone, one of eight configurations, on the frozen corpus.

  python experiments/pretrain_transfer.py --config sup-all --out results/transfer/sup-all_s0
  configs: contrastive masked sup-F sup-N sup-C sup-all icl-all random      backbones: sage gcn

Saves encoder checkpoints at 10/25/50/100% of training (ckpt_010.pt ... ckpt_100.pt), a resume checkpoint every
--save-every steps and on SIGUSR1/SIGTERM, a log (train_log.jsonl) and metrics.json with wall time and GPU-hours.
At every checkpoint it runs a cheap, training-free dev check: frozen encoder, prototype classifier, 10% labels,
on dev graphs (teachers F0/N0/C0). It never touches evaluation graphs or real graphs.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hoard.data import CORPUS_DIR, load_corpus  # noqa: E402
from hoard.models import Batch, Encoder  # noqa: E402
from hoard.objectives import CONFIGS, Objective, proto_logits, support_split  # noqa: E402

FRACS = (0.10, 0.25, 0.50, 1.00)


@torch.no_grad()
def dev_check(enc, graphs, labels, device, keys=("F0", "N0", "C0"), budget=0.10, seed=0):
    enc.eval()
    rng = np.random.default_rng(seed)
    acc = {k: [] for k in keys}
    for i in range(0, len(graphs), 32):
        gs, Ls = graphs[i:i + 32], labels[i:i + 32]
        b = Batch(gs, device)
        h = enc(b.inputs(), b)
        for sl, L in zip(b.slices(), Ls):
            for k in keys:
                if k not in L:
                    continue
                y = L[k]
                s, q = support_split(y, rng, frac=budget)
                hg = h[sl]
                lg = proto_logits(hg[torch.as_tensor(s, device=device)], torch.as_tensor(y[s], device=device),
                                  hg[torch.as_tensor(q, device=device)], int(y.max()) + 1, 10.0)
                acc[k].append(float((lg.argmax(1).cpu().numpy() == y[q]).mean()))
    enc.train()
    return {k: round(float(np.mean(v)), 4) for k, v in acc.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--backbone", default="sage", choices=["sage", "gcn"])
    ap.add_argument("--corpus", default=str(CORPUS_DIR))
    ap.add_argument("--out", required=True, help="run dir; '{seed}' in it is replaced per seed")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--graphs-per-step", type=int, default=32)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default=None, help="e.g. 0,1,2: train each in turn on one loaded corpus")
    ap.add_argument("--structures", default=None, help="pretrain only on these structure families, e.g. sbm,hsbm")
    ap.add_argument("--init", default=None, help="continue from this checkpoint's encoder; '{seed}' is replaced per seed")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--dev-graphs", type=int, default=128)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    t0 = time.time()
    graphs, labels = load_corpus("pretrain", Path(args.corpus))
    if args.structures:
        keep = set(args.structures.replace(":", ",").split(","))
        idx = [i for i, g in enumerate(graphs) if g.meta.get("structure") in keep]
        graphs, labels = [graphs[i] for i in idx], [labels[i] for i in idx]
    dev_g, dev_L = load_corpus("dev", Path(args.corpus))
    dev_g, dev_L = dev_g[:args.dev_graphs], dev_L[:args.dev_graphs]
    load_sec = time.time() - t0
    print(f"loaded {len(graphs)} pretrain graphs in {load_sec:.0f}s", flush=True)
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else [args.seed]
    for seed in seeds:
        out = Path(args.out.replace("{seed}", str(seed)) if "{seed}" in args.out else
                   (args.out if len(seeds) == 1 else f"{args.out}_s{seed}"))
        m = out / "metrics.json"
        if m.exists() and json.loads(m.read_text()).get("complete"):
            print(f"seed {seed}: already complete, skipping", flush=True)
            continue
        if not train_one(args, seed, out, graphs, labels, dev_g, dev_L, device, load_sec):
            break  # stopped by a signal: leave the remaining seeds for the requeued job


def train_one(args, seed, out, graphs, labels, dev_g, dev_L, device, load_sec):
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    enc = Encoder(args.backbone, args.hid, args.layers).to(device)
    init = args.init.replace("{seed}", str(seed)) if args.init else None
    if init:
        ck0 = torch.load(init, map_location=device, weights_only=False)
        enc.load_state_dict(ck0["encoder"])
    obj = Objective(args.config, enc).to(device)
    opt = torch.optim.AdamW(obj.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = max(args.steps // 20, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s / args.steps, 1.0))))
    step, elapsed = 0, 0.0
    resume = out / "resume.pt"
    if args.resume and resume.exists():
        ck = torch.load(resume, map_location=device, weights_only=False)
        obj.load_state_dict(ck["obj"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step, elapsed = ck["step"], ck["elapsed"]
        print(f"seed {seed}: resumed at step {step}", flush=True)
    cfg = dict(vars(args), seed=seed, n_pretrain_graphs=len(graphs), n_params=sum(p.numel() for p in enc.parameters()))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    def save_resume():
        torch.save(dict(obj=obj.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, elapsed=elapsed), resume)

    stop = {"flag": False}
    for sg in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sg, lambda *_: stop.update(flag=True))
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    marks = {int(round(f * args.steps)): f for f in FRACS}
    rng = np.random.default_rng([seed, step])
    log = open(out / "train_log.jsonl", "a")
    if step == 0:
        log.write(json.dumps(dict(step=0, dev=dev_check(enc, dev_g, dev_L, device))) + "\n"); log.flush()
    t_last, run_loss = time.time(), []
    while step < args.steps and not stop["flag"]:
        idx = rng.choice(len(graphs), args.graphs_per_step, replace=False)
        b = Batch([graphs[i] for i in idx], device)
        loss = obj(b, [labels[i] for i in idx], rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(obj.parameters(), 1.0)
        opt.step(); sched.step()
        step += 1
        run_loss.append(loss.item())
        if step % 50 == 0 or step in marks:
            now = time.time(); elapsed += now - t_last; t_last = now
            rec = dict(step=step, loss=round(float(np.mean(run_loss)), 4), lr=sched.get_last_lr()[0], elapsed=round(elapsed, 1))
            run_loss = []
            if step in marks:
                tag = f"ckpt_{int(round(marks[step] * 100)):03d}.pt"
                head = obj.proj.state_dict() if obj.kind in ("supervised", "incontext") else None
                torch.save(dict(encoder=enc.state_dict(), head=head, backbone=args.backbone, hid=args.hid, layers=args.layers,
                                config=args.config, step=step, frac=marks[step], seed=seed, init=init,
                                structures=args.structures), out / tag)
                rec["dev"] = dev_check(enc, dev_g, dev_L, device)
                rec["ckpt"] = tag
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(dict(seed=seed, **rec)), flush=True)
            t_last = time.time()
        if step % args.save_every == 0:
            save_resume()
    elapsed += time.time() - t_last
    save_resume()
    done = step >= args.steps
    n_gpu = 1 if device.type == "cuda" else 0
    (out / "metrics.json").write_text(json.dumps(dict(
        config=args.config, backbone=args.backbone, seed=seed, steps_done=step, complete=done,
        wall_hours=round(elapsed / 3600, 3), gpu_hours=round(n_gpu * elapsed / 3600, 3), load_seconds=round(load_sec),
        sec_per_step=round(elapsed / max(step, 1), 4), init=init, structures=args.structures,
        peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else None), indent=1))
    print(f"seed {seed}: " + ("done" if done else f"stopped at {step}"), flush=True)
    return done


if __name__ == "__main__":
    main()
