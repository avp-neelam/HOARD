"""Pretraining objectives. Each is an nn.Module holding its own heads; only the encoder transfers.

contrastive  GRACE-style: two augmented views (edge drop + feature mask), node-level InfoNCE.
masked       GraphMAE-style: mask node features, reconstruct them (scaled cosine error).
supervised   labels used only in the loss. Every graph has its own teacher, so a fixed per-teacher head is
             impossible; the head is a per-task prototype head (class means of a random labeled subset),
             i.e. a per-teacher linear head fitted in closed form. Mechanisms: F, N, C or all.
in-context   same readout, but the labeled subset's labels are also INPUTS (one-hot label channels, classes
             randomly permuted), so message passing can use them: the PFN-style objective on this backbone.
random       supervised-all with labels permuted within each graph: same class counts and loss, no mechanism.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hoard.data import FEAT_DIM, LABEL_CH
from hoard.models import Batch, Encoder, mean_nbr

MECH_KEYS = {"F": ["F0", "F1"], "N": ["N0", "N1"], "C": ["C0", "C1"]}
MECH_KEYS["all"] = MECH_KEYS["F"] + MECH_KEYS["N"] + MECH_KEYS["C"]
for _m in "SLHM":  # real-like teachers (corpus_v2 only)
    MECH_KEYS[_m] = [f"{_m}0", f"{_m}1"]
MECH_KEYS["real"] = MECH_KEYS["S"] + MECH_KEYS["L"] + MECH_KEYS["H"] + MECH_KEYS["M"]
MECH_KEYS["all2"] = MECH_KEYS["all"] + MECH_KEYS["real"]
MECH_KEYS["faint"] = [f"{m}f{j}" for m in "FNCSLHM" for j in (0, 1)]  # corpus_v3 only
MECH_KEYS["faint-real"] = [f"{m}f{j}" for m in "SLHM" for j in (0, 1)]
CONFIGS = {  # name -> (objective, teacher keys, shuffle labels)
    "contrastive": ("contrastive", None, False),
    "masked": ("masked", None, False),
    "sup-F": ("supervised", MECH_KEYS["F"], False),
    "sup-N": ("supervised", MECH_KEYS["N"], False),
    "sup-C": ("supervised", MECH_KEYS["C"], False),
    "sup-all": ("supervised", MECH_KEYS["all"], False),
    "icl-all": ("incontext", MECH_KEYS["all"], False),
    "random": ("supervised", MECH_KEYS["all"], True),
    # real-like teachers (need --corpus data/corpus_v2)
    "sup-S": ("supervised", MECH_KEYS["S"], False),
    "sup-L": ("supervised", MECH_KEYS["L"], False),
    "sup-H": ("supervised", MECH_KEYS["H"], False),
    "sup-M": ("supervised", MECH_KEYS["M"], False),
    "sup-real": ("supervised", MECH_KEYS["real"], False),
    "sup-all2": ("supervised", MECH_KEYS["all2"], False),
    # faint labels (need --corpus data/corpus_v3)
    "sup-faint": ("supervised", MECH_KEYS["faint"], False),
    "sup-faint-real": ("supervised", MECH_KEYS["faint-real"], False),
}
MAX_Q = 256  # query nodes per graph per step


def proto_logits(z_s, y_s, z_q, C, scale):
    P = torch.zeros(C, z_s.shape[1], device=z_s.device).index_add_(0, y_s, z_s)
    P = F.normalize(P / torch.bincount(y_s, minlength=C).clamp(min=1).unsqueeze(1), dim=1)
    return scale * F.normalize(z_q, dim=1) @ P.T


def support_split(y: np.ndarray, rng, frac=None):
    """Random labeled subset with at least one node per class; returns (support, query) index arrays."""
    n = len(y)
    frac = rng.uniform(0.05, 0.5) if frac is None else frac
    perm = rng.permutation(n)
    s = set(perm[:max(int(frac * n), 2)].tolist())
    for c in np.unique(y):
        if not any(y[i] == c for i in s):
            s.add(int(rng.choice(np.flatnonzero(y == c))))
    s = np.array(sorted(s))
    q = np.setdiff1d(perm, s)
    return s, rng.permutation(q)[:MAX_Q]


def label_channels(N, offsets, sup_global, y_global, perm_global, device):
    """(N, LABEL_CH + 1): permuted one-hot label + 'labeled' flag on support nodes, zeros elsewhere."""
    L = torch.zeros(N, LABEL_CH + 1, device=device)
    if len(sup_global):
        idx = torch.as_tensor(sup_global, device=device)
        L[idx, torch.as_tensor(perm_global, device=device)] = 1.0
        L[idx, LABEL_CH] = 1.0
    return L


class Objective(nn.Module):
    def __init__(self, config: str, enc: Encoder):
        super().__init__()
        self.config = config
        self.kind, self.keys, self.shuffle = CONFIGS[config]
        hid = enc.hid
        self.enc = enc
        if self.kind == "contrastive":
            self.proj = nn.Sequential(nn.Linear(hid, hid), nn.ELU(), nn.Linear(hid, hid))
        elif self.kind == "masked":
            self.mask_tok = nn.Parameter(torch.zeros(FEAT_DIM))
            self.dec_in = nn.Linear(hid, hid)
            self.dec_out = nn.Linear(2 * hid, FEAT_DIM)
        else:
            self.proj = nn.Linear(hid, hid)
            self.log_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def forward(self, b: Batch, labels: list[dict], rng: np.random.Generator):
        return getattr(self, f"_{self.kind}")(b, labels, rng)

    # ---------------------------------------------------------------- self-supervised
    def _augment(self, b, rng, p_edge, p_feat):
        keep = torch.rand(b.src.shape[0], device=b.device) >= p_edge
        src, dst = b.src[keep], b.dst[keep]
        deg = torch.bincount(dst, minlength=b.N).clamp(min=1).float().unsqueeze(1)
        fmask = (torch.rand(FEAT_DIM, device=b.device) >= p_feat).float()
        return self.enc(b.inputs(feat=b.feat * fmask), b, src, dst, deg)

    def _contrastive(self, b, labels, rng, tau=0.5):
        z1 = self.proj(self._augment(b, rng, 0.2, 0.3))
        z2 = self.proj(self._augment(b, rng, 0.4, 0.4))
        idx = torch.cat([torch.randperm(n, device=b.device)[:128] + o for n, o in zip(b.sizes, b.offsets)])
        z1, z2 = F.normalize(z1[idx], dim=1), F.normalize(z2[idx], dim=1)
        S = z1 @ z2.T / tau
        tgt = torch.arange(len(idx), device=b.device)
        return 0.5 * (F.cross_entropy(S, tgt) + F.cross_entropy(S.T, tgt))

    def _masked(self, b, labels, rng, rate=0.5, gamma=2.0):
        m = torch.rand(b.N, device=b.device) < rate
        feat = torch.where(m.unsqueeze(1), self.mask_tok.expand(b.N, -1), b.feat)
        h = self.dec_in(self.enc(b.inputs(feat=feat), b))
        h = torch.where(m.unsqueeze(1), torch.zeros_like(h), h)  # re-mask before decoding (GraphMAE)
        rec = self.dec_out(torch.cat([h, mean_nbr(h, b.src, b.dst, b.deg)], 1))
        cos = F.cosine_similarity(rec[m], b.feat[m], dim=1)
        return ((1 - cos).clamp(min=0) ** gamma).mean()

    # ---------------------------------------------------------------- label-based
    def _tasks(self, b, labels, rng):
        """Per graph: pick a teacher key, labels (optionally shuffled), support/query split."""
        out = []
        for sl, L in zip(b.slices(), labels):
            keys = [k for k in self.keys if k in L]
            if not keys:
                continue
            y = L[str(rng.choice(keys))]
            if self.shuffle:
                y = rng.permutation(y)
            s, q = support_split(y, rng)
            out.append((sl, y, s, q))
        return out

    def _readout(self, h, tasks, b):
        z = self.proj(h)
        scale = self.log_scale.exp()
        losses = []
        for sl, y, s, q in tasks:
            C = int(y.max()) + 1
            zg = z[sl]
            ys = torch.as_tensor(y[s], device=b.device)
            logits = proto_logits(zg[torch.as_tensor(s, device=b.device)], ys, zg[torch.as_tensor(q, device=b.device)], C, scale)
            losses.append(F.cross_entropy(logits, torch.as_tensor(y[q], device=b.device)))
        return torch.stack(losses).mean()

    def _supervised(self, b, labels, rng):
        tasks = self._tasks(b, labels, rng)
        return self._readout(self.enc(b.inputs(), b), tasks, b)

    def _incontext(self, b, labels, rng):
        tasks = self._tasks(b, labels, rng)
        sup, perm = [], []
        for sl, y, s, q in tasks:
            p = rng.permutation(LABEL_CH)  # random class -> channel map: labels are exchangeable
            sup.append(s + sl.start); perm.append(p[y[s]])
        lab = label_channels(b.N, b.offsets, np.concatenate(sup), None, np.concatenate(perm), b.device)
        return self._readout(self.enc(b.inputs(label_ch=lab), b), tasks, b)
