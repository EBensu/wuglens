"""A decoder-only transformer, written out in full rather than imported."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab: int
    ctx: int = 128
    layers: int = 4
    heads: int = 6
    dim: int = 192

    def dict(self) -> dict:
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.h = c.heads
        self.qkv = nn.Linear(c.dim, 3 * c.dim)
        self.out = nn.Linear(c.dim, c.dim)

    def forward(self, x, block=None, keep=None):
        b, t, d = x.shape
        q, k, v = (
            z.view(b, t, self.h, d // self.h).transpose(1, 2)
            for z in self.qkv(x).chunk(3, -1)
        )
        if block is None and keep is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Same computation, spelled out so weights can be read or edges cut.
            s = q @ k.transpose(-1, -2) / (d // self.h) ** 0.5
            mask = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)[None]
            if block is not None:
                mask = mask | block
            w = s.masked_fill(mask[:, None], float("-inf")).softmax(-1)
            if keep is not None:
                keep.append(w)
            y = w @ v
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n1, self.att = nn.LayerNorm(c.dim), Attention(c)
        self.n2 = nn.LayerNorm(c.dim)
        self.up, self.down = nn.Linear(c.dim, 4 * c.dim), nn.Linear(4 * c.dim, c.dim)

    def forward(self, x, block=None, keep=None):
        x = x + self.att(self.n1(x), block, keep)
        return x + self.down(F.gelu(self.up(self.n2(x)), approximate="tanh"))


class CharLM(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab, c.dim)
        self.pos = nn.Embedding(c.ctx, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.dim)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                last = name.endswith(("out.weight", "down.weight"))
                nn.init.normal_(p, std=0.02 / (2 * c.layers) ** 0.5 if last else 0.02)
            elif name.endswith("bias"):
                nn.init.zeros_(p)

    def forward(self, idx, block=None, keep=None, push=None, states=None):
        """Logits at every position.

        block: optional (batch, time, time) bool tensor; True cuts that attention edge.
        keep:  optional list that collects each layer's attention weights.
        push:  optional (layer, tensor); the tensor, broadcastable to (batch, time, dim),
               is added to the hidden state right after that layer.
        states: optional list that collects the hidden state after each layer.
        """
        x = self.tok(idx) + self.pos.weight[: idx.shape[1]]
        for i, b in enumerate(self.blocks):
            x = b(x, block, keep)
            if push is not None and push[0] == i:
                x = x + push[1]
            if states is not None:
                states.append(x)
        return self.norm(x) @ self.tok.weight.T  # tied output layer


def save(model: CharLM, path) -> None:
    torch.save({"config": model.c.dict(), "state": model.state_dict()}, path)


def load(path) -> CharLM:
    d = torch.load(path, map_location="cpu", weights_only=True)
    m = CharLM(Config(**d["config"]))
    m.load_state_dict(d["state"])
    return m.eval()
