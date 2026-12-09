"""The watching track: intuitive physics from pixels, tested the way infants are.

A ball bounces in a box under gravity, sometimes passing behind a screen. A watcher sees only
frames (24 x 24 grey images), never the state, and learns to predict what comes next. It is
then shown matched pairs of clips, one possible and one impossible, and is scored on how often
the impossible one surprises it more.

    teleport   the ball jumps across the box                       (continuity)
    reverse    it turns around in mid-air                          (inertia)
    float      gravity flips and it falls upward                   (gravity)
    vanish     it disappears in plain view                         (permanence)
    hidden     it goes behind the screen and never comes out      (permanence under occlusion)

Reading the score: 0.5 is chance. Above 0.5 the watcher expects what physics expects. Below 0.5
it holds the opposite expectation, which is a real finding and not noise: a watcher scoring 0.1
on "hidden" is surprised when the ball comes back out, so it has no object permanence yet.

The two twins of a pair are identical up to the event. The headline score compares surprise over
the four frames from the first one where they differ, which is the reaction to the event itself.
A second score compares surprise over the whole clip. The two can disagree: an empty box is easy
to predict, so a ball that vanishes makes the rest of its clip less surprising, not more.

Two watchers, the same size:
    latent   predicts the next frame's *encoding*. A slowly updated copy of its own encoder
             supplies the target. Two terms keep the encoding from collapsing: every dimension
             must keep its variance, and dimensions must not repeat one another. Without the
             second, the encoding shrinks to one number (is there a screen?) and the loss to zero.
    pixel    predicts the next frame's pixels

    python -m ladder.pixels --steps 3000 --device cuda --out runs/pixels

This track shares nothing with the rungs yet except the method: train on possible worlds only,
measure surprise. Feeding these encodings to the ladder's learners is the join still to make.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import torch
import torch.nn as nn

S, R_BALL = 24, 1.5            # frame size in pixels, ball radius (the blob's sigma)
BAR = (7, 17)                  # columns covered by the screen, when there is one
HIDE = (10.0, 13.0)            # ball centres for which nothing of the ball shows past the screen
KINDS = ("teleport", "reverse", "float", "vanish", "hidden")


def start(B, gen, device, crossing=False):
    """Initial state [B,6]: x, y, vx, vy, gravity (pixels per frame^2, down is +y), bounce."""
    r = torch.rand(B, 8, generator=gen, device=device)
    x, y = 3.0 + (S - 6.0) * r[:, 0], 3.0 + (S - 12.0) * r[:, 1]
    vx, vy = (r[:, 2] * 2 - 1) * 1.4, (r[:, 3] * 2 - 1) * 1.0
    if crossing:               # start left or right of the screen, heading across it
        left = r[:, 6] < 0.5
        x = torch.where(left, 2.5 + 3.0 * r[:, 7], S - 2.5 - 3.0 * r[:, 7])
        vx = torch.where(left, 0.8 + 0.5 * r[:, 2], -0.8 - 0.5 * r[:, 2])
    return torch.stack([x, y, vx, vy, 0.04 + 0.12 * r[:, 4], 0.7 + 0.3 * r[:, 5]], dim=-1)


def render(x, y, shown, screen):
    g = torch.arange(S, device=x.device, dtype=torch.float32)
    img = torch.exp(-((g[None, None, :] - x[:, None, None]) ** 2 + (g[None, :, None] - y[:, None, None]) ** 2) / (2 * R_BALL ** 2))
    img = img * shown[:, None, None]
    if screen:
        img[:, :, BAR[0]:BAR[1]] = 0.5
    return img


@torch.no_grad()
def clip(state, T, screen=False, violate=None, t0=None):
    """Frames [B,T,1,S,S] from a start state. violate applies one impossible event at frame t0 [B]."""
    x, y, vx, vy, g, e = [c.clone() for c in state.unbind(-1)]
    B, dev = x.shape[0], x.device
    shown = torch.ones(B, device=dev)
    gone = torch.zeros(B, dtype=torch.bool, device=dev)
    frames = []
    for t in range(T):
        if violate is not None:
            now = t0 == t
            if violate == "teleport":
                x = torch.where(now, torch.where(x < S / 2, x + 8.0, x - 8.0), x)
                y = torch.where(now, (y - 5.0).clamp(min=3.0), y)
            elif violate == "reverse":
                vx, vy = torch.where(now, -vx, vx), torch.where(now, -vy, vy)
            elif violate == "float":
                g = torch.where(now, -g, g)
            elif violate == "vanish":
                gone = gone | now
            elif violate == "hidden":          # removed while nothing of it shows; it then never comes out
                gone = gone | ((t >= t0) & (x > HIDE[0]) & (x < HIDE[1]))
        frames.append(render(x, y, shown * (~gone).float(), screen))
        vy = vy + g
        x, y = x + vx, y + vy
        lo, hi = R_BALL, S - 1 - R_BALL
        hit = x < lo; x = torch.where(hit, 2 * lo - x, x); vx = torch.where(hit, -e * vx, vx)
        hit = x > hi; x = torch.where(hit, 2 * hi - x, x); vx = torch.where(hit, -e * vx, vx)
        hit = y < lo; y = torch.where(hit, 2 * lo - y, y); vy = torch.where(hit, -e * vy, vy)
        hit = y > hi; y = torch.where(hit, 2 * hi - y, y); vy = torch.where(hit, -e * vy, vy)
    return torch.stack(frames, dim=1)[:, :, None]


def twins(kind, pairs, T, gen, device):
    """A possible clip, its impossible twin, and which pairs actually differ on screen."""
    screen = kind == "hidden"
    st = start(pairs, gen, device, crossing=screen)
    t0 = torch.randint(T // 2 - 3, T // 2 + 3, (pairs,), generator=gen, device=device)
    if screen:
        t0 = torch.zeros_like(t0)
    ok, bad = clip(st, T, screen=screen), clip(st, T, screen=screen, violate=kind, t0=t0)
    return ok, bad, (ok - bad).abs().flatten(1).amax(1) > 0.05


class Watcher(nn.Module):
    def __init__(self, mode: str = "latent", z: int = 48, hidden: int = 96, var_w: float = 1.0, cov_w: float = 0.04):
        super().__init__()
        assert mode in ("latent", "pixel")
        self.mode, f = mode, 32 * (S // 4) ** 2
        self.var_w, self.cov_w = var_w, cov_w
        self.enc = nn.Sequential(nn.Conv2d(1, 16, 5, 2, 2), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(f, z))
        self.rnn = nn.GRU(z, hidden, batch_first=True)
        if mode == "latent":
            self.head = nn.Linear(hidden, z)
            self.target = copy.deepcopy(self.enc)
            for p in self.target.parameters():
                p.requires_grad_(False)
        else:
            self.head = nn.Sequential(nn.Linear(hidden, f), nn.Unflatten(1, (32, S // 4, S // 4)), nn.ConvTranspose2d(32, 16, 4, 2, 1),
                                      nn.GELU(), nn.ConvTranspose2d(16, 1, 4, 2, 1))

    def _encode(self, enc, frames):
        B, T = frames.shape[:2]
        return enc(frames.reshape(B * T, 1, S, S)).reshape(B, T, -1)

    def forward(self, frames):
        """Per-step prediction error [B,T-1] (the surprise), and the encodings."""
        B, T = frames.shape[:2]
        z = self._encode(self.enc, frames)
        h, _ = self.rnn(z[:, :-1])
        if self.mode == "latent":
            with torch.no_grad():
                tgt = self._encode(self.target, frames[:, 1:])
            return ((self.head(h) - tgt) ** 2).mean(-1), z
        pred = self.head(h.reshape(B * (T - 1), -1)).reshape(B, T - 1, 1, S, S)
        return ((pred - frames[:, 1:]) ** 2).mean(dim=(2, 3, 4)), z

    def loss(self, frames):
        err, z = self(frames)
        if self.mode == "pixel":
            return err.mean()
        zc = z.reshape(-1, z.shape[-1])
        zc = zc - zc.mean(0)
        std = zc.pow(2).mean(0).add(1e-4).sqrt()
        cov = zc.T @ zc / (len(zc) - 1)
        off = cov - torch.diag(torch.diag(cov))
        keep_alive = torch.relu(1.0 - std).mean()                 # every dimension keeps its variance
        keep_apart = off.pow(2).sum() / z.shape[-1]               # and no two dimensions say the same thing
        return err.mean() + self.var_w * keep_alive + self.cov_w * keep_apart

    @torch.no_grad()
    def rank(self, frames):
        """How many dimensions the encoding really uses on these frames: the participation ratio of its covariance.

        A ball in an open box has two degrees of freedom, so a healthy encoding scores about 2 or more
        on open clips. Close to 1 means it has collapsed onto a single number.
        """
        z = self(frames)[1]
        zc = z.reshape(-1, z.shape[-1])
        zc = zc - zc.mean(0)
        ev = torch.linalg.eigvalsh((zc.T @ zc / (len(zc) - 1)).double().cpu()).clamp(min=0)
        return (ev.sum() ** 2 / (ev ** 2).sum().clamp(min=1e-30)).item()

    @torch.no_grad()
    def follow(self, tau: float = 0.99):
        if self.mode == "latent":
            for a, b in zip(self.target.parameters(), self.enc.parameters()):
                a.mul_(tau).add_(b, alpha=1 - tau)


def train(model, steps, batch=64, T=24, device="cpu", seed=0, lr=1e-3, log=print):
    """Possible clips only: half with the screen and a ball crossing behind it, half in the open."""
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train()
    hist = []
    for i in range(steps):
        frames = torch.cat([clip(start(batch // 2, gen, device), T), clip(start(batch // 2, gen, device, crossing=True), T, screen=True)])
        loss = model.loss(frames)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); model.follow()
        hist.append(loss.item())
        if i % max(1, steps // 8) == 0 or i == steps - 1:
            log(f"  [watcher {model.mode}] step {i:>5}/{steps}  loss {loss.item():.4f}")
    model.eval()
    return hist


@torch.no_grad()
def violation_test(model, pairs=256, T=24, device="cpu", seed=1, window=4):
    """For each kind: how often the impossible clip surprises more than its possible twin (0.5 is chance).

    accuracy       surprise over the `window` frames from the first frame where the twins differ
    accuracy_clip  surprise over the whole clip
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    res = {}
    for kind in KINDS:
        ok, bad, differs = twins(kind, pairs, T, gen, device)
        e_ok, e_bad = model(ok)[0], model(bad)[0]                                   # [B,T-1]; column t-1 is the error on frame t
        first = ((ok - bad).abs().flatten(2).amax(2) > 0.05).float().argmax(1)      # first frame that differs
        t = torch.arange(T - 1, device=device)[None]
        win = ((t >= first[:, None] - 1) & (t < first[:, None] - 1 + window)).float()
        n = max(1, int(differs.sum()))

        def share(a, b):
            return ((b > a) & differs).float().sum().item() / n
        res[kind] = {"accuracy": share((e_ok * win).sum(1), (e_bad * win).sum(1)), "accuracy_clip": share(e_ok.sum(1), e_bad.sum(1)),
                     "pairs": int(differs.sum())}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", type=int, default=512)
    ap.add_argument("--out", default=None, help="folder for pixels.json and the two watchers")
    args = ap.parse_args()
    out, ranks = {}, {}
    for mode in ("latent", "pixel"):
        torch.manual_seed(args.seed)
        m = Watcher(mode).to(args.device)
        train(m, args.steps, device=args.device, seed=args.seed)
        out[mode] = violation_test(m, pairs=args.pairs, device=args.device, seed=args.seed + 1)
        ranks[mode] = m.rank(clip(start(256, torch.Generator(device=args.device).manual_seed(args.seed + 2), args.device), 24))
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            torch.save(m.state_dict(), os.path.join(args.out, f"watcher-{mode}.pt"))
    print(f"\nshare of pairs where the impossible clip surprised more (0.5 is chance), {args.steps} steps")
    print("first number: the four frames from the event. In brackets: the whole clip.\n")
    print(f"{'kind':<10}" + "".join(f"{m:>16}" for m in out))
    for k in KINDS:
        print(f"{k:<10}" + "".join(f"{out[m][k]['accuracy']:>9.2f} ({out[m][k]['accuracy_clip']:.2f})" for m in out))
    print("\ndimensions the encoding really uses on open clips: " + ", ".join(f"{m} {ranks[m]:.1f}" for m in ranks))
    print("(the scene has two, the ball's x and y; close to 1 means the encoding has collapsed)")
    if args.out:
        with open(os.path.join(args.out, "pixels.json"), "w") as f:
            json.dump({"steps": args.steps, "seed": args.seed, "pairs": args.pairs, "results": out, "encoding_rank": ranks}, f, indent=1)
        print(f"wrote {os.path.join(args.out, 'pixels.json')}")


if __name__ == "__main__":
    main()
