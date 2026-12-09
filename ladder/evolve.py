"""Evolve the local learning rule instead of deriving it.

The Hebbian writer has a handful of numbers of its own: how plastic each input line is, the
resting learning rate, and how far and how sharply surprise opens the gate. Training tunes them
by backpropagating through the unrolled writer. Evolution needs no gradient at all: the outer
loop perturbs the rule, each perturbed rule lives a batch of lifetimes with no backward pass,
and the rule moves towards the perturbations that predicted better. That is what happened to
real synapses, and it parallelises trivially: every member of the population is independent.

    python -m ladder.evolve --rung 0 --init runs/rung0-full/models/fast-hebb.pt --gens 200 --device cuda

Any named parameters of any learner can be evolved this way (see `names`).
"""
from __future__ import annotations

import argparse
import os
import torch

from .core import A_SCALE, flights, get_rung, make_gen
from .learners import PLASTICITY, build


def _get(model, names):
    return torch.cat([dict(model.named_parameters())[n].detach().flatten() for n in names])


def _set(model, names, vec):
    i, ps = 0, dict(model.named_parameters())
    with torch.no_grad():
        for n in names:
            k = ps[n].numel()
            ps[n].copy_(vec[i:i + k].view_as(ps[n])); i += k


@torch.no_grad()
def fitness(model, X, Y, A):
    """Minus the mean error over a batch of lifetimes (against the true acceleration). No backward pass anywhere."""
    return -(((model.unroll(X, Y) - A) / model.sc).norm(dim=-1) * A_SCALE).mean().item()


@torch.no_grad()
def evolve(model, names=PLASTICITY, gens=50, pop=32, sigma=0.1, lr=0.05, batch=64, T=128, device="cpu", seed=0, log=print):
    """Antithetic evolution strategy with rank-shaped fitness. Returns the history of the unperturbed rule's fitness."""
    rung, gen = model.R, make_gen(seed, device)
    model.eval()
    theta, hist = _get(model, names), []
    for g in range(gens):
        X, Y, A = flights(rung, batch, T, device, gen)        # the whole population lives the same lifetimes
        eps = torch.randn(pop // 2, theta.numel(), generator=gen, device=device)
        scores = []
        for sign in (1.0, -1.0):
            for e in eps:
                _set(model, names, theta + sign * sigma * e)
                scores.append(fitness(model, X, Y, A))
        s = torch.tensor(scores, device=device)
        ranks = s.argsort().argsort().float() / (len(scores) - 1) - 0.5          # rank shaping: robust to outliers
        half = pop // 2
        theta = theta + lr / (half * sigma) * ((ranks[:half] - ranks[half:])[:, None] * eps).sum(0)
        _set(model, names, theta)
        hist.append(fitness(model, X, Y, A))
        if g % max(1, gens // 10) == 0 or g == gens - 1:
            log(f"  [evolve {model.name}] generation {g:>4}/{gens}  error {-hist[-1]:.3f}  (best of population {-max(scores):.3f})")
    return hist


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rung", default="0")
    ap.add_argument("--learner", default="fast-hebb")
    ap.add_argument("--init", default=None, help="a trained checkpoint to start from (its slow features are kept fixed)")
    ap.add_argument("--out", default=None, help="where to save the evolved learner")
    ap.add_argument("--gens", type=int, default=100)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    model = build(args.learner, get_rung(args.rung)).to(args.device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=args.device))
    hist = evolve(model, gens=args.gens, pop=args.pop, batch=args.batch, device=args.device, seed=args.seed)
    print(f"error {-hist[0]:.3f} -> {-hist[-1]:.3f} over {args.gens} generations")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save(model.state_dict(), args.out)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
