"""Train a model on CPU. Checkpoints are log-spaced so learning can be replayed."""
import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from wuglens.model import CharLM, Config, save
from wuglens.text import VOCAB


def batch(data, rng, b, t):
    i = rng.integers(0, len(data) - t - 1, b)
    x = torch.from_numpy(np.stack([data[j:j + t + 1] for j in i]).astype(np.int64))
    return x[:, :-1], x[:, 1:]


@torch.no_grad()
def bits_per_char(model, data, t, limit=400_000, b=64):
    """Mean surprisal over consecutive windows, scoring the second half of each.

    Windows overlap by half, so every scored character has at least t/2 of context.
    """
    data, h = data[:limit], t // 2
    starts = list(range(0, len(data) - t - 1, h))
    total = n = 0
    for k in range(0, len(starts), b):
        x = torch.from_numpy(np.stack([data[j:j + t + 1] for j in starts[k:k + b]]).astype(np.int64))
        lp = F.cross_entropy(model(x[:, :-1])[:, h:].flatten(0, 1), x[:, 1:][:, h:].flatten(), reduction="sum")
        total, n = total + lp.item(), n + x.shape[0] * (t - h)
    return total / n / math.log(2)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="base")
    a.add_argument("--dim", type=int, default=192)
    a.add_argument("--layers", type=int, default=4)
    a.add_argument("--heads", type=int, default=6)
    a.add_argument("--ctx", type=int, default=128)
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--steps", type=int, default=13000)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--bf16", action="store_true", help="faster on CPUs with AMX or AVX512-BF16")
    a = a.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    train = np.fromfile("data/train.bin", np.uint8)
    val = np.fromfile("data/val.bin", np.uint8)
    out = pathlib.Path("runs") / a.name
    out.mkdir(parents=True, exist_ok=True)

    m = CharLM(Config(len(VOCAB), a.ctx, a.layers, a.heads, a.dim))
    print("parameters", sum(p.numel() for p in m.parameters()), flush=True)
    decay = [p for p in m.parameters() if p.dim() == 2]
    rest = [p for p in m.parameters() if p.dim() != 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": rest, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.98), fused=True,
    )
    marks = {0, a.steps} | {int(round(50 * 2 ** (k / 2))) for k in range(40)}
    log, t0, warm = [], time.time(), min(300, a.steps // 10)
    for step in range(a.steps + 1):
        if step in marks:
            log.append({"step": step, "chars": step * a.batch * a.ctx,
                        "val_bpc": bits_per_char(m, val, a.ctx, 100_000),
                        "seconds": round(time.time() - t0)})
            print(log[-1], flush=True)
            save(m, out / f"step{step:06d}.pt")
            (out / "log.json").write_text(json.dumps(log, indent=1))
        if step == a.steps:
            break
        lr = a.lr * min(1, (step + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch(train, rng, a.batch, a.ctx)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=a.bf16):
            logits = m(x)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    save(m, out / "final.pt")


if __name__ == "__main__":
    main()
