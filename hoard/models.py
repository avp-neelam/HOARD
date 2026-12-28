"""Backbones. Pure torch (index_add aggregation), so it runs on CUDA, CPU and Apple MPS without PyG.

sage  residual GraphSAGE (mean aggregation, separate self/neighbor weights) + a separate root-feature path:
      the raw input goes through its own MLP and is concatenated with the message-passing output, so the
      model can always fall back on ego features (heterophilous graphs need this).
gcn   second backbone for replication: mean over the closed neighborhood, one weight, no root path.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hoard.data import IN_DIM


class Batch:
    """Several graphs as one disjoint union, on a device."""

    def __init__(self, graphs, device, x=None):
        n = np.array([g.n for g in graphs])
        off = np.concatenate([[0], np.cumsum(n)])
        self.sizes, self.offsets = n.tolist(), off.tolist()
        ei = np.concatenate([g.edge_index + o for g, o in zip(graphs, off)], 1)
        self.src = torch.as_tensor(ei[0], device=device)
        self.dst = torch.as_tensor(ei[1], device=device)
        self.N = int(off[-1])
        self.deg = torch.bincount(self.dst, minlength=self.N).clamp(min=1).float().unsqueeze(1)
        feats = np.concatenate([g.x for g in graphs]) if x is None else x
        self.feat = torch.as_tensor(feats, dtype=torch.float32, device=device)  # (N, FEAT_DIM)
        self.device = device

    def slices(self):
        return [slice(a, b) for a, b in zip(self.offsets[:-1], self.offsets[1:])]

    def inputs(self, label_ch: torch.Tensor | None = None, feat: torch.Tensor | None = None):
        """Model input: features + (optional) in-context label channels; zeros when not in-context."""
        f = self.feat if feat is None else feat
        lab = label_ch if label_ch is not None else torch.zeros(self.N, IN_DIM - f.shape[1], device=self.device)
        return torch.cat([f, lab], 1)


def mean_nbr(h, src, dst, deg):
    return torch.zeros_like(h).index_add_(0, dst, h[src]) / deg


class Encoder(nn.Module):
    def __init__(self, kind: str = "sage", hid: int = 128, layers: int = 3, dropout: float = 0.1, in_dim: int = IN_DIM):
        super().__init__()
        self.kind, self.hid = kind, hid
        self.inp = nn.Linear(in_dim, hid)
        self.self_w = nn.ModuleList([nn.Linear(hid, hid) for _ in range(layers)])
        self.nbr_w = nn.ModuleList([nn.Linear(hid, hid, bias=False) for _ in range(layers)]) if kind == "sage" else None
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        if kind == "sage":
            self.root = nn.Sequential(nn.Linear(in_dim, hid), nn.GELU(), nn.Linear(hid, hid))
            self.out = nn.Sequential(nn.LayerNorm(2 * hid), nn.Linear(2 * hid, hid))
        else:
            self.out = nn.LayerNorm(hid)

    def forward(self, x, b: Batch, src=None, dst=None, deg=None):
        src = b.src if src is None else src
        dst = b.dst if dst is None else dst
        deg = b.deg if deg is None else deg
        h = self.inp(x)
        for i, (lin, ln) in enumerate(zip(self.self_w, self.norms)):
            if self.kind == "sage":
                m = lin(h) + self.nbr_w[i](mean_nbr(h, src, dst, deg))
            else:  # closed-neighborhood mean: (h_v + sum_u h_u) / (deg + 1)
                m = lin((h + mean_nbr(h, src, dst, deg) * deg) / (deg + 1))
            h = h + self.drop(F.gelu(ln(m)))
        if self.kind == "sage":
            return self.out(torch.cat([h, self.root(x)], 1))
        return self.out(h)


class MixEncoder(nn.Module):
    """Pretrained specialists as experts, combined by a gate that is learned while fine-tuning on the target.

    gate  learn  one softmax weight per expert for the whole target (global gate), initialized uniform
          node   per-node softmax weights from the concatenated expert embeddings (zero-init, so uniform at start)
          avg    fixed uniform average (no gate)
          val    global gate trained on the VALIDATION loss, experts and head on the training loss (alternating steps)
          frz    global gate fitted with a head on the frozen experts (training loss), then fixed while fine-tuning
    All experts are fine-tuned with the head. GATE_SCALE multiplies the gate logits so that, under Adam, the gate moves
    about GATE_SCALE times faster than the encoder weights (the gate has to choose within a 200-epoch budget). The node
    gate is a linear map of 3 x 128 embedding dims, so it already moves fast at the plain learning rate (NODE_SCALE).
    """

    GATE_SCALE = 30.0
    NODE_SCALE = 1.0

    def __init__(self, experts, gate: str = "learn", names=None):
        super().__init__()
        assert gate in ("learn", "node", "avg", "val", "frz")
        self.experts = nn.ModuleList(experts)
        self.gate, self.names = gate, list(names or range(len(experts)))
        self.hid = experts[0].hid
        k = len(experts)
        self.logit = nn.Parameter(torch.zeros(k), requires_grad=gate in ("learn", "val", "frz"))
        if gate == "node":
            self.node_gate = nn.Linear(k * self.hid, k)
            nn.init.zeros_(self.node_gate.weight); nn.init.zeros_(self.node_gate.bias)

    def weights(self, H=None):
        if self.gate == "node":
            return torch.softmax(self.NODE_SCALE * self.node_gate(torch.cat(H, 1)), 1)  # (N, k)
        return torch.softmax(self.GATE_SCALE * self.logit, 0).expand(1, -1)            # (1, k)

    def forward(self, x, b: Batch, **kw):
        H = [e(x, b, **kw) for e in self.experts]
        w = self.weights(H)
        return sum(w[:, i:i + 1] * h for i, h in enumerate(H))

    @torch.no_grad()
    def gate_summary(self, x, b: Batch):
        """Mean gate weight per expert over the target's nodes."""
        H = [e(x, b) for e in self.experts]
        w = self.weights(H).mean(0).cpu().numpy()
        return {f"gate_{n}": float(v) for n, v in zip(self.names, w)}
