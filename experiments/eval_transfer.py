"""Downstream evaluation: few-label node classification with a pretrained (or random) encoder.

  python experiments/eval_transfer.py --ckpts results/transfer/*/ckpt_100.pt scratch:sage \\
      --tasks synth --out results/transfer_eval/expI.csv

Tasks
  synth  eval-split graphs of the frozen corpus, teachers F0 N0 C0 (seen family, new teachers), Ft Nt Ct (held-out
         tree teachers), FN NC (held-out mixed mechanisms)
  real   DEV_SETS only (TEST_SETS are refused unless FINAL_EVAL=1)
Modes (all on the same split per task/budget/seed, so differences are paired)
  ft     fine-tune encoder + linear head on the labeled nodes, early stopping on validation
  ftlo   the same with the encoder at a 10x lower learning rate (1e-4)
  lpft   linear probe first (head only, frozen encoder), then ftlo; validation tracked across both stages
  lp     frozen encoder, logistic regression (C picked on validation)
  proto  frozen encoder, nearest class prototype (training-free)
  icl    in-context: labeled nodes' labels as input channels + prototype readout (icl-all checkpoints, C <= 8)
`scratch:<backbone>` is a random-init encoder: its ft row is "train from scratch", its lp/proto rows are the
frozen-random-encoder baseline.
Baselines (--baselines, once per task/budget/seed, same split):
  mlp    the same encoder trained from scratch with the edges removed
  gbdt   gradient-boosted trees on handcrafted graph signals: X, AX, A^2X, X - AX, degree and leak-free label
         histograms of the training nodes (sklearn's histogram GBDT, LightGBM's algorithm; USE_LIGHTGBM=1 for LightGBM)
  ssl    self-supervised (masked-feature) pretraining on the target graph only, then fine-tuning
  tuned  GraphSAGE from scratch with a small grid (lr x dropout x width) chosen on validation
Every row also carries the target's signal profile (prof_F/N/C: out-of-bag accuracy of ExtraTrees on feature,
neighborhood and contrast views, fitted on the TRAINING labels only), which the fixed rule (H2) uses to pick an expert.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hoard.data import BUDGETS, CORPUS_DIR, DEV_SETS, FRESH_SETS, LABEL_CH, METRIC, TEST_SETS, Graph, few_label_split, load_corpus, load_real  # noqa: E402
from hoard.models import Batch, Encoder, MixEncoder  # noqa: E402
from hoard.objectives import Objective, label_channels, proto_logits  # noqa: E402

SYNTH_KEYS = ("F0", "N0", "C0", "Ft", "Nt", "Ct", "FN", "NC")


EXPERTS = ("F", "N", "C")
LAST_GATE: dict = {}  # gate weights of the last finetune() at its best validation point (mixtures only)
TRACE: list | None = None  # set to [] by gate_curves.py: finetune() then appends (epoch, global gate weights, validation score); changes no result


def load_encoder(spec: str, device, seed: int):
    """A checkpoint path, scratch[:<backbone>], or mix-<gate>@<path with {m}>: the F/N/C specialists at that path
    (one pretraining seed) as experts of a MixEncoder; gate learn | node | avg."""
    if spec.startswith("mix-"):
        gate, pattern = spec[4:].split("@", 1)
        parts = [load_encoder(pattern.replace("{m}", m), device, seed) for m in EXPERTS]
        pt = {p[2]["pt_seed"] for p in parts}
        assert len(pt) == 1, f"experts from different pretraining seeds: {pt}"
        enc = MixEncoder([p[0] for p in parts], gate, names=EXPERTS).to(device)
        return enc, None, dict(config=f"mix-{gate}", backbone=parts[0][2]["backbone"], frac=parts[0][2]["frac"],
                               pt_seed=pt.pop(), ckpt=spec)
    if spec.startswith("scratch"):
        kind = spec.split(":")[1] if ":" in spec else spec.split("-")[1] if "-" in spec else "sage"  # scratch-gcn: no ":" (job lists split on it)
        torch.manual_seed(seed)
        return Encoder(kind).to(device), None, dict(config="scratch", backbone=kind, frac=None, pt_seed=None, ckpt=spec)
    ck = torch.load(spec, map_location=device, weights_only=False)
    enc = Encoder(ck["backbone"], ck["hid"], ck["layers"]).to(device)
    enc.load_state_dict(ck["encoder"])
    head = None
    if ck.get("head") is not None:
        head = nn.Linear(ck["hid"], ck["hid"]).to(device); head.load_state_dict(ck["head"])
    return enc, head, dict(config=ck["config"], backbone=ck["backbone"], frac=ck["frac"], pt_seed=ck.get("seed"), ckpt=spec)


def score(metric, logits_or_prob, y):
    if metric == "ap":
        from sklearn.metrics import average_precision_score
        p = torch.softmax(torch.as_tensor(logits_or_prob), 1)[:, 1].numpy() if logits_or_prob.ndim == 2 else logits_or_prob
        return float(average_precision_score(y, p))
    return float((np.asarray(logits_or_prob).argmax(1) == y).mean())


def finetune(enc0, b, y, tr, va, te, metric, device, epochs=200, patience=40, lr=1e-3, wd=5e-4, seed=0,  # noqa: PLR0913
             enc_lr=None, lp_epochs=0):
    """Encoder + linear head. enc_lr: separate (lower) encoder learning rate. lp_epochs: train the head alone on the
    frozen encoder first (LP-FT); validation is tracked through both stages, so the frozen solution stays a candidate."""
    torch.manual_seed(seed)
    enc = copy.deepcopy(enc0).train()
    C = int(y.max()) + 1
    head = nn.Linear(enc.hid, C).to(device)
    x = b.inputs()
    yt = torch.as_tensor(y, device=device)
    tr_t = torch.as_tensor(tr, device=device)
    best, best_te, bad = -1.0, None, 0
    LAST_GATE.clear()
    if lp_epochs:
        with torch.no_grad():
            enc.eval(); h = enc(x, b)
        hopt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=wd)
        for ep in range(lp_epochs):
            loss = F.cross_entropy(head(h[tr_t]), yt[tr_t])
            hopt.zero_grad(); loss.backward(); hopt.step()
            if ep % 5 == 4:
                with torch.no_grad():
                    lg = head(h).cpu().numpy()
                v = score(metric, lg[va], y[va])
                if v > best:
                    best, best_te = v, score(metric, lg[te], y[te])
    gate_mode = enc.gate if isinstance(enc, MixEncoder) else None
    va_t = torch.as_tensor(va, device=device)
    if gate_mode == "frz":  # gate + head on the frozen experts first, then the gate stays fixed
        with torch.no_grad():
            enc.eval(); Hs = [e(x, b) for e in enc.experts]
        gopt = torch.optim.AdamW([dict(params=[enc.logit], lr=lr), dict(params=head.parameters(), lr=1e-2)], weight_decay=wd)
        for _ in range(100):
            w = enc.weights(Hs)
            loss = F.cross_entropy(head(sum(w[:, i:i + 1] * h for i, h in enumerate(Hs))[tr_t]), yt[tr_t])
            gopt.zero_grad(); loss.backward(); gopt.step()
        enc.logit.requires_grad_(False)
    enc_params = [p for p in enc.parameters() if p.requires_grad and not (gate_mode == "val" and p is enc.logit)]
    opt = torch.optim.AdamW([dict(params=enc_params, lr=enc_lr or lr), dict(params=head.parameters(), lr=lr)], weight_decay=wd)
    gopt = torch.optim.Adam([enc.logit], lr=lr) if gate_mode == "val" else None
    for ep in range(epochs):
        enc.train()
        loss = F.cross_entropy(head(enc(x, b)[tr_t]), yt[tr_t])
        opt.zero_grad(); loss.backward(); opt.step()
        if gopt is not None:  # gate step on validation labels (dropout off)
            enc.eval()
            vloss = F.cross_entropy(head(enc(x, b)[va_t]), yt[va_t])
            gopt.zero_grad(); opt.zero_grad(); vloss.backward(); gopt.step(); opt.zero_grad()
        if TRACE is not None:
            TRACE.append([ep + 1, *enc.weights().detach().cpu().numpy()[0].tolist(), None])
        if ep % 5 == 4:
            enc.eval()
            with torch.no_grad():
                lg = head(enc(x, b)).cpu().numpy()
            v = score(metric, lg[va], y[va])
            if TRACE is not None:
                TRACE[-1][-1] = v
            if v > best:
                best, best_te, bad = v, score(metric, lg[te], y[te]), 0
                if isinstance(enc, MixEncoder):
                    LAST_GATE.clear(); LAST_GATE.update(enc.gate_summary(x, b))
            else:
                bad += 5
                if bad >= patience:
                    break
    return best_te, best


def linear_probe(H, y, tr, va, te, metric):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(H[tr])
    Ht = sc.transform(H)
    best = (-1.0, None)
    for Cr in (0.01, 0.1, 1.0, 10.0):
        if len(np.unique(y[tr])) < 2:
            break
        m = LogisticRegression(C=Cr, max_iter=500).fit(Ht[tr], y[tr])
        P = np.zeros((len(y), int(y.max()) + 1)); P[:, m.classes_] = m.predict_proba(Ht)
        v = score(metric, P[va], y[va])
        if v > best[0]:
            best = (v, score(metric, P[te], y[te]))
    return best[1], best[0]


@torch.no_grad()
def proto(H, y, tr, va, te, metric, device):
    Ht = torch.as_tensor(H, device=device)
    C = int(y.max()) + 1
    lg = proto_logits(Ht[torch.as_tensor(tr, device=device)], torch.as_tensor(y[tr], device=device), Ht, C, 10.0).cpu().numpy()
    return score(metric, lg[te], y[te]), score(metric, lg[va], y[va])


def _adj(g):
    import scipy.sparse as sp
    ei = g.edge_index
    A = sp.csr_matrix((np.ones(ei.shape[1], np.float32), (ei[0], ei[1])), shape=(g.n, g.n))
    A.data[:] = 1.0
    return A


def signal_profile(g, y, tr, seed):
    """Out-of-bag accuracy of ExtraTrees on three views, fitted on training labels only (no val/test labels)."""
    from sklearn.ensemble import ExtraTreesClassifier
    from hoard.graph_ops import row_norm
    if len(np.unique(y[tr])) < 2 or len(tr) < 6:
        return dict(prof_F=np.nan, prof_N=np.nan, prof_C=np.nan)
    P = row_norm(_adj(g)); X = g.x; AX = P @ X; A2X = P @ AX
    out = {}
    for k, Z in {"F": X, "N": np.concatenate([X, AX, A2X], 1), "C": np.concatenate([X, X - AX], 1)}.items():
        m = ExtraTreesClassifier(200, min_samples_leaf=1, oob_score=True, bootstrap=True, n_jobs=1, random_state=seed).fit(Z[tr], y[tr])
        out[f"prof_{k}"] = round(float(m.oob_score_), 4)
    return out


def graph_signals(g, y, tr):
    from hoard.graph_ops import context_label_histograms, row_norm
    A = _adj(g); P = row_norm(A); X = g.x; AX = P @ X; A2X = P @ AX
    deg = np.asarray(A.sum(1)).ravel()[:, None]
    H = context_label_histograms(A, y, tr, int(y.max()) + 1)  # training labels only; a node's own label never enters
    return np.concatenate([X, AX, A2X, X - AX, np.log1p(deg), H], 1).astype(np.float32)


def gbdt(g, y, tr, va, te, metric, seed):
    Z = graph_signals(g, y, tr)
    C = int(y.max()) + 1
    try:
        if os.environ.get("USE_LIGHTGBM") != "1":  # LightGBM + torch can clash over OpenMP (segfault on macOS)
            raise ImportError
        import lightgbm as lgb
        make = lambda lr, leaves: lgb.LGBMClassifier(n_estimators=200, learning_rate=lr, num_leaves=leaves, min_child_samples=2,
                                                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        make = lambda lr, leaves: HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=200,
                                                                 min_samples_leaf=2, early_stopping=False, random_state=seed)
    best = (-1.0, None)
    if len(np.unique(y[tr])) < 2:
        return np.nan, np.nan
    for lr in (0.05, 0.1):
        for leaves in (7, 31):
            m = make(lr, leaves).fit(Z[tr], y[tr])
            Pm = np.zeros((len(y), C)); Pm[:, m.classes_] = m.predict_proba(Z)
            v = score(metric, Pm[va], y[va])
            if v > best[0]:
                best = (v, score(metric, Pm[te], y[te]))
    return best[1], best[0]


def ssl_target(g, b, y, tr, va, te, metric, device, seed, steps=200):
    torch.manual_seed(seed)
    enc = Encoder("sage").to(device)
    obj = Objective("masked", enc).to(device)
    opt = torch.optim.AdamW(obj.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        loss = obj(b, [{}], rng)
        opt.zero_grad(); loss.backward(); opt.step()
    return finetune(enc, b, y, tr, va, te, metric, device, seed=seed)


def tuned_gnn(b, y, tr, va, te, metric, device, seed):
    best = (-1.0, None)
    for lr in (1e-3, 5e-3):
        for dp in (0.0, 0.5):
            for hid in (64, 256):
                torch.manual_seed(seed)
                enc = Encoder("sage", hid=hid, dropout=dp).to(device)
                t, v = finetune(enc, b, y, tr, va, te, metric, device, lr=lr, seed=seed)
                if v > best[0]:
                    best = (v, t)
    return best[1], best[0]


def run_baselines(g, b, y, tr, va, te, metric, device, seed, which):
    out = []
    for name in which:
        t0 = time.time()
        if name == "mlp":
            torch.manual_seed(seed)
            b0 = Batch([Graph(np.zeros((2, 0), np.int64), g.x)], device)
            te_s, va_s = finetune(Encoder("sage").to(device), b0, y, tr, va, te, metric, device, seed=seed)
        elif name == "gbdt":
            te_s, va_s = gbdt(g, y, tr, va, te, metric, seed)
        elif name == "ssl":
            te_s, va_s = ssl_target(g, b, y, tr, va, te, metric, device, seed)
        elif name == "tuned":
            te_s, va_s = tuned_gnn(b, y, tr, va, te, metric, device, seed)
        else:
            raise KeyError(name)
        out.append((name, te_s, va_s, round(time.time() - t0, 2)))
    return out


def run_task(encs, g, y, task_meta, budgets, seeds, modes, device, baselines=()):
    rows = []
    metric = METRIC.get(task_meta.get("dataset"), "acc")
    b = Batch([g], device)
    for budget in budgets:
        for seed in range(seeds):
            tr, va, te = few_label_split(y, budget, seed)
            maj = float((y[te] == np.bincount(y[tr], minlength=int(y.max()) + 1).argmax()).mean())
            prof = signal_profile(g, y, tr, seed)
            common = dict(**task_meta, budget=budget, seed=seed, majority=maj, n_train=len(tr), **prof)
            for name, te_s, va_s, sec in run_baselines(g, b, y, tr, va, te, metric, device, seed, baselines):
                rows.append(dict(common, mode="ft", metric=metric, test=te_s, val=va_s, sec=sec,
                                 config=f"baseline-{name}", backbone="sage", frac=None, pt_seed=None, ckpt=""))
            for enc, head, info in encs:
                enc.eval()
                with torch.no_grad():
                    h = enc(b.inputs(), b)
                    H = (head(h) if head is not None else h).cpu().numpy()
                for mode in modes:
                    t0 = time.time()
                    if mode == "ft":
                        te_s, va_s = finetune(enc, b, y, tr, va, te, metric, device, seed=seed)
                    elif mode == "ftlo":  # encoder at 1e-4, head at 1e-3
                        te_s, va_s = finetune(enc, b, y, tr, va, te, metric, device, seed=seed, enc_lr=1e-4)
                    elif mode == "lpft":  # head on the frozen encoder first, then everything with the encoder at 1e-4
                        te_s, va_s = finetune(enc, b, y, tr, va, te, metric, device, seed=seed, enc_lr=1e-4, lp_epochs=100)
                    elif mode == "lp":
                        te_s, va_s = linear_probe(H, y, tr, va, te, metric)
                    elif mode == "proto":
                        te_s, va_s = proto(H, y, tr, va, te, metric, device)
                    elif mode == "icl":
                        if info["config"] != "icl-all" or y.max() + 1 > LABEL_CH:
                            continue
                        perm = np.random.default_rng(seed).permutation(LABEL_CH)
                        with torch.no_grad():
                            lab = label_channels(b.N, b.offsets, tr, None, perm[y[tr]], device)
                            h2 = enc(b.inputs(label_ch=lab), b)
                            H2 = (head(h2) if head is not None else h2).cpu().numpy()
                        te_s, va_s = proto(H2, y, tr, va, te, metric, device)
                    gate = dict(LAST_GATE) if mode in ("ft", "ftlo", "lpft") and isinstance(enc, MixEncoder) else {}
                    rows.append(dict(common, mode=mode, metric=metric, test=te_s, val=va_s,
                                     sec=round(time.time() - t0, 2), **info, **gate))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--tasks", default="synth", choices=["synth", "real", "both"])
    ap.add_argument("--corpus", default=str(CORPUS_DIR))
    ap.add_argument("--split", default="eval", choices=["eval", "dev"], help="dev for engineering checks; eval is the held-out result")
    ap.add_argument("--keys", default=":".join(SYNTH_KEYS))
    ap.add_argument("--n-graphs", type=int, default=50, help="eval graphs per teacher key")
    ap.add_argument("--real", default=":".join(DEV_SETS))
    ap.add_argument("--budgets", default=":".join(map(str, BUDGETS)))
    ap.add_argument("--seeds", type=int, default=2, help="split seeds per synthetic task")
    ap.add_argument("--real-seeds", type=int, default=10, help="split seeds per real dataset")
    ap.add_argument("--modes", default="ft:lp:proto:icl")
    ap.add_argument("--baselines", default="", help="e.g. mlp:gbdt:ssl:tuned (run once per task/budget/seed)")
    ap.add_argument("--structures", default=None, help="synthetic tasks only on these structure families")
    ap.add_argument("--shard", default="0/1", help="i/k: run every k-th task starting at i (parallel jobs)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    device = torch.device(args.device)
    budgets = [float(x) for x in args.budgets.split(":")]
    modes = args.modes.split(":")
    encs = [load_encoder(c, device, seed=0) for c in args.ckpts]

    tasks = []
    if args.tasks in ("synth", "both"):
        graphs, labels = load_corpus(args.split, Path(args.corpus))
        for key in args.keys.split(":"):
            keep = set(args.structures.replace(":", ",").split(",")) if args.structures else None
            have = [i for i, L in enumerate(labels) if key in L and (keep is None or graphs[i].meta.get("structure") in keep)][:args.n_graphs]
            tasks += [("synth", key, i) for i in have]
    if args.tasks in ("real", "both"):
        tasks += [("real", name, None) for name in args.real.split(":")]
    si, sk = map(int, args.shard.split("/"))
    tasks = tasks[si::sk]

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        old = pd.read_csv(out)
        done = set(zip(old.kind, old.task, old.graph.fillna(-1).astype(int)))
    t0 = time.time()
    for n_done, (kind, name, i) in enumerate(tasks):
        if (kind, name, -1 if i is None else i) in done:
            continue
        if kind == "synth":
            g, y = graphs[i], labels[i][name]
            meta = dict(kind=kind, split=args.split, task=name, graph=i, dataset="", mech=name.rstrip("t0"), teacher="tree" if name.endswith("t") else "mlp",
                        structure=g.meta.get("structure"), n=g.n, C=int(y.max()) + 1)
        else:
            g, y = load_real(name)
            meta = dict(kind=kind, split="real-test" if name in TEST_SETS else "real-fresh" if name in FRESH_SETS else "real-dev", task=name, graph=-1, dataset=name, mech="real", teacher="real",
                        structure="real", n=g.n, C=int(y.max()) + 1)
        rows = run_task(encs, g, y, meta, budgets, args.seeds if kind == "synth" else args.real_seeds, modes, device,
                        [x for x in args.baselines.split(":") if x])
        df = pd.DataFrame(rows)
        if out.exists():  # same columns, same order as the file: synthetic and real rows share one schema
            df = df.reindex(columns=pd.read_csv(out, nrows=0).columns)
        df.to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"[{n_done + 1}/{len(tasks)}] {kind} {name} {'' if i is None else i}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
