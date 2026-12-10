"""Training: every trainable learner sees the same kind of flights and the same loss.

The loss is the squared error against the noisy acceleration reading, at every tick, with
worlds switching inside each flight. Nobody is ever shown the hidden numbers.
"""
from __future__ import annotations

import math
import time
import torch

from .core import A_SCALE, flights, make_gen


def make_pool(rung, n: int, batch: int, T: int, device, seed: int, family: str = "train"):
    """n training flights generated once, so that slow worlds are not re-simulated for every learner.

    Flown on `device`, kept in main memory. At full size the pool is 0.7 GB, and seeds run side by
    side on one card: that much GPU memory in every process is what would not fit a 16 GB card.
    """
    gen, parts = make_gen(seed, device), []
    for _ in range(max(1, math.ceil(n / batch))):
        parts.append(tuple(t.cpu() for t in flights(rung, batch, T, device, gen, family=family)))
    return tuple(torch.cat([p[i] for p in parts]) for i in range(3))


def train(model, steps: int, batch: int, T: int, device, seed: int, lr: float = 2e-3, log=print,
          keep_replay: int = 0, family: str = "train", pool=None):
    """Returns (history, replay). replay is a list of (X, Y) flights kept for sleep.

    With pool=(X, Y, A) batches are drawn from it; otherwise flights are simulated fresh each step.
    """
    rung, gen = model.R, make_gen(seed, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / max(1, steps)))))
    history, replay, t0 = [], [], time.time()
    every = max(1, steps // 8)
    model.train()
    for i in range(steps):
        if pool is None:
            X, Y, A = flights(rung, batch, T, device, gen, family=family)
        else:
            idx = torch.randint(pool[0].shape[0], (batch,), generator=gen, device=device).to(pool[0].device)
            X, Y, A = (t[idx].to(device) for t in pool)      # the draw is the same wherever the pool is kept
        pred = model.unroll(X, Y)
        loss = rung.loss(pred, Y, model.sc)
        extra = model.extra_loss() if hasattr(model, "extra_loss") else 0.0
        opt.zero_grad(set_to_none=True)
        (loss + extra).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if keep_replay and len(replay) * batch < keep_replay and i % max(1, steps // max(1, keep_replay // batch)) == 0:
            replay.append((X.cpu(), Y.cpu()))
        if i % every == 0 or i == steps - 1:
            with torch.no_grad():
                err = (((pred - A) / model.sc).norm(dim=-1) * A_SCALE).mean().item()
            history.append({"step": i, "loss": loss.item(), "err": err, "sec": time.time() - t0})
            log(f"  [{model.name}] step {i:>6}/{steps}  loss {loss.item():.4f}  true-accel error {err:.3f}  ({time.time() - t0:.0f}s)")
    model.eval()
    return history, replay
