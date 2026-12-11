"""Rung 0: a thruster craft on a plane whose physics are hidden and keep changing.

It is deliberately tiny, so that nothing in the results can be blamed on the simulator.
One tick of the whole world is:

    a  = alpha * u  -  beta * v  -  cq * |v| * v  +  g  -  kappa * p
    v' = v + DT * a
    p' = p + DT * v'

u is the thrust command (a vector inside the unit disc). The six hidden numbers are alpha
(acceleration at full thrust), beta (linear drag), g = (gx, gy) (a steady pull), kappa (a
tether to the origin) and cq (quadratic drag). Training worlds vary only alpha, beta and gy.

Three more kinds of world were added for the week test (week.py). They carry three more hidden
numbers, and a world of the older kinds does not have them at all:

    twist   theta: the thrust acts through a rotation by this angle (a crooked thruster)
    eddy    swirl: a current that circles the origin and pushes across the line to it. The push grows
            with distance up to EDDY_RADIUS and fades beyond: swirl * (-py, px) / (1 + |p|^2 / EDDY_RADIUS^2)
    fade    fade: thrust falls short at high commands: u is scaled by 1 - fade * |u|

Sensors: noisy position and velocity, and after each tick a noisy reading of the acceleration.
"""
from __future__ import annotations

import math
import torch

from .core import A_SCALE, DT, Rung, clip_disc, register

SIGMA_P, SIGMA_V, SIGMA_A = 0.01, 0.02, 0.3      # sensor noise: m, m/s, m/s^2
P_SCALE, V_SCALE = 5.0, 5.0
PARAM_KEYS = ("alpha", "beta", "gx", "gy", "kappa", "cq")
EXTRA_KEYS = ("theta", "swirl", "fade")          # columns 6 to 8 of a world of the kinds added for the week test
EDDY_RADIUS = 6.0                                # m: where an eddy pushes hardest (with half of swirl * EDDY_RADIUS)
WEEK_KINDS = ("wind", "tether", "thick", "twist", "eddy", "fade")      # every kind never trained on; a kind's place here sets its test draw

NAMED = {
    "earth":  dict(alpha=20.0, beta=0.5,  gx=0.0, gy=-9.8, kappa=0.0, cq=0.0),
    "moon":   dict(alpha=20.0, beta=0.05, gx=0.0, gy=-1.6, kappa=0.0, cq=0.0),
    "deep":   dict(alpha=10.0, beta=3.0,  gx=0.0, gy=-0.6, kappa=0.0, cq=0.0),
    "wind":   dict(alpha=20.0, beta=0.5,  gx=5.0, gy=-9.8, kappa=0.0, cq=0.0),
    "heavy":  dict(alpha=13.0, beta=0.3,  gx=0.0, gy=-9.8, kappa=0.0, cq=0.0),
    "tether": dict(alpha=20.0, beta=0.5,  gx=0.0, gy=-9.8, kappa=0.9, cq=0.0),
    "thick":  dict(alpha=20.0, beta=0.2,  gx=0.0, gy=-9.8, kappa=0.0, cq=0.6),
}
DISPLAY = {"earth": "Earth", "moon": "Moon", "deep": "Deep water", "wind": "Crosswind",
           "heavy": "Heavy load", "tether": "Tether", "thick": "Thick water",
           "twist": "Crooked thruster", "eddy": "Eddy", "fade": "Thrust fade"}
TRAIN_RANGES = dict(alpha=(8.0, 24.0), beta=(0.0, 3.0), gy=(-12.0, 0.0))


def sample_family(B: int, family: str, gen, device) -> torch.Tensor:
    """family: 'train', a held-out kind ('wind', 'tether', 'thick'; 'twist', 'eddy', 'fade'), 'wide' (train mixed with wind and
    tether), or 'all' (train mixed with all six kinds: the family of a core that is to meet nothing new in the week test).

    The three newer kinds and 'all' return nine columns (EXTRA_KEYS after the six), everything else six. No older family
    draws more random numbers than before, so the worlds of the older tests are what they always were.
    """
    r = torch.rand(B, 6, generator=gen, device=device)
    lo, hi = TRAIN_RANGES["alpha"]
    alpha = lo + (hi - lo) * r[:, 0]
    beta = TRAIN_RANGES["beta"][1] * r[:, 1]
    gy = TRAIN_RANGES["gy"][0] * r[:, 3]
    gx = torch.zeros(B, device=device)
    kappa = torch.zeros(B, device=device)
    cq = torch.zeros(B, device=device)
    wind = (3.0 + 3.0 * r[:, 2]) * torch.where(r[:, 4] < 0.5, -1.0, 1.0)
    if family == "wind":          # a sideways pull: never present in training
        gx = wind
    elif family == "tether":      # a pull that depends on position: a new input matters
        kappa = 0.5 + 0.7 * r[:, 4]
    elif family == "thick":       # drag that grows with speed squared: a new shape of force
        cq = 0.3 + 0.5 * r[:, 5]
        beta = 0.5 * r[:, 1]
    elif family == "wide":        # half ordinary, a quarter windy, a quarter tethered; thick water stays unseen
        kind = torch.rand(B, generator=gen, device=device)
        gx = torch.where((kind >= 0.5) & (kind < 0.75), wind, gx)
        kappa = torch.where(kind >= 0.75, 0.5 + 0.7 * r[:, 5], kappa)
    elif family == "all":         # half ordinary, and a twelfth each of the six kinds of the week: each drawn as its own family draws it
        kind = torch.rand(B, generator=gen, device=device)
        which = torch.clamp(torch.floor((kind - 0.5) * 12.0), -1.0, 5.0)        # -1: ordinary; 0 to 5: its place in WEEK_KINDS
        at = lambda name: which == float(WEEK_KINDS.index(name))
        side = torch.where(r[:, 5] < 0.5, -1.0, 1.0)
        zero = torch.zeros(B, device=device)
        gx = torch.where(at("wind"), wind, gx)
        kappa = torch.where(at("tether"), 0.5 + 0.7 * r[:, 4], kappa)
        cq = torch.where(at("thick"), 0.3 + 0.5 * r[:, 5], cq)
        beta = torch.where(at("thick"), 0.5 * r[:, 1], beta)
        theta = torch.where(at("twist"), (0.26 + 0.35 * r[:, 4]) * side, zero)
        swirl = torch.where(at("eddy"), (0.8 + 0.8 * r[:, 4]) * side, zero)
        fade = torch.where(at("fade"), 0.3 + 0.25 * r[:, 4], zero)
        gy = torch.where(at("fade"), 0.5 * gy, gy)
        pull = torch.sqrt(gx * gx + gy * gy) + 0.5 * EDDY_RADIUS * swirl.abs()
        alpha = torch.maximum(alpha, (1.3 * pull + 3.0) / ((1.0 - fade) * torch.cos(theta)))
        return torch.stack([alpha, beta, gx, gy, kappa, cq, theta, swirl, fade], dim=-1)
    elif family in ("twist", "eddy", "fade"):
        side = torch.where(r[:, 5] < 0.5, -1.0, 1.0)
        theta, swirl, fade = (torch.zeros(B, device=device) for _ in range(3))
        if family == "twist":     # thrust through a rotation of 15 to 35 degrees, either way: the command's two axes mix
            theta = (0.26 + 0.35 * r[:, 4]) * side
        elif family == "eddy":    # a circling current: a force across the line to the origin, 2.4 to 4.8 m/s^2 at its strongest
            swirl = (0.8 + 0.8 * r[:, 4]) * side
        else:                     # full thrust gives 45 to 70% of what the command asks: a new shape of force in u
            fade = 0.3 + 0.25 * r[:, 4]
            gy = 0.5 * gy         # a lighter pull, so that the weakened thrust still flies the craft with alpha in its usual range
        pull = torch.sqrt(gx * gx + gy * gy) + 0.5 * EDDY_RADIUS * swirl.abs()
        alpha = torch.maximum(alpha, (1.3 * pull + 3.0) / ((1.0 - fade) * torch.cos(theta)))      # still flyable by a pilot who does not know
        return torch.stack([alpha, beta, gx, gy, kappa, cq, theta, swirl, fade], dim=-1)
    elif family != "train":
        raise ValueError(family)
    pull = torch.sqrt(gx * gx + gy * gy)
    alpha = torch.maximum(alpha, 1.3 * pull + 3.0)      # keep every world flyable
    return torch.stack([alpha, beta, gx, gy, kappa, cq], dim=-1)


def sample_corner(B: int, corner: int, gen, device) -> torch.Tensor:
    r = torch.rand(B, 3, generator=gen, device=device)
    spec = [((18.0, 24.0), (0.0, 0.6), (-12.0, -8.0)),
            ((8.0, 12.0), (2.0, 3.0), (-3.0, 0.0)),
            ((13.0, 17.0), (1.0, 1.6), (-7.0, -4.5))][corner]
    alpha = spec[0][0] + (spec[0][1] - spec[0][0]) * r[:, 0]
    beta = spec[1][0] + (spec[1][1] - spec[1][0]) * r[:, 1]
    gy = spec[2][0] + (spec[2][1] - spec[2][0]) * r[:, 2]
    z = torch.zeros(B, device=device)
    return torch.stack([alpha, beta, z, gy, z, z], dim=-1)


class World:
    """B copies of the craft, each in its own world."""

    def __init__(self, B, device, gen, params):
        self.B, self.device, self.gen = B, device, gen
        self.p = torch.zeros(B, 2, device=device)
        self.v = torch.zeros(B, 2, device=device)
        self.params = params

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def set_params(self, params, mask=None):
        self.params = params if mask is None else torch.where(mask[:, None], params, self.params)

    def observe(self):
        return torch.cat([self.p + SIGMA_P * self.randn(self.B, 2), self.v + SIGMA_V * self.randn(self.B, 2)], dim=-1)

    def accel(self, u):
        """The true acceleration this tick for command u. Only the world and the truth reference may call this."""
        al, be, gx, gy, ka, cq = self.params[:, :6].unbind(-1)
        speed = self.v.norm(dim=-1, keepdim=True)
        if self.params.shape[-1] == 6:
            return (al[:, None] * u - be[:, None] * self.v - cq[:, None] * speed * self.v
                    + torch.stack([gx, gy], dim=-1) - ka[:, None] * self.p)
        th, sw, fa = self.params[:, 6:9].unbind(-1)      # a world of the newer kinds: see EXTRA_KEYS
        c, s = torch.cos(th)[:, None], torch.sin(th)[:, None]
        thrust = torch.cat([c * u[:, :1] - s * u[:, 1:], s * u[:, :1] + c * u[:, 1:]], dim=-1) * (1.0 - fa[:, None] * u.norm(dim=-1, keepdim=True))
        return (al[:, None] * thrust - be[:, None] * self.v - cq[:, None] * speed * self.v
                + torch.stack([gx, gy], dim=-1) - ka[:, None] * self.p
                + sw[:, None] * torch.stack([-self.p[:, 1], self.p[:, 0]], dim=-1)
                / (1.0 + (self.p * self.p).sum(-1, keepdim=True) / EDDY_RADIUS ** 2))

    def step(self, u):
        a = self.accel(u)
        self.v = self.v + DT * a
        self.p = self.p + DT * self.v
        return a, a + SIGMA_A * self.randn(self.B, 2)


class Driver:
    """A pilot that knows nothing about the hidden physics: PID towards random waypoints, plus jitter."""

    def __init__(self, B, device, gen, box=6.0, jitter=0.25, interval=(30, 70)):
        self.B, self.device, self.gen, self.box, self.jitter, self.interval = B, device, gen, box, jitter, interval
        self.target = self._fresh()
        self.timer = self._new_timer(B)
        self.integ = torch.zeros(B, 2, device=device)
        self.ou = torch.zeros(B, 2, device=device)

    def _new_timer(self, n):
        lo, hi = self.interval
        if lo == hi:
            return torch.full((n,), lo, device=self.device, dtype=torch.long)
        return torch.randint(lo, hi, (n,), generator=self.gen, device=self.device)

    def _fresh(self):
        return (torch.rand(self.B, 2, generator=self.gen, device=self.device) * 2 - 1) * self.box

    def update_targets(self):
        """Count down and pick new waypoints where due. Returns (changed mask, the targets being left)."""
        self.timer = self.timer - 1
        changed = self.timer <= 0
        old = self.target
        self.target = torch.where(changed[:, None], self._fresh(), self.target)
        self.timer = torch.where(changed, self._new_timer(self.B), self.timer)
        return changed, old

    def noise(self):
        self.ou = 0.9 * self.ou + self.jitter * math.sqrt(1 - 0.81) * torch.randn(self.B, 2, generator=self.gen, device=self.device)
        return self.ou

    def act(self, obs):
        p, v = obs[:, :2], obs[:, 2:4]
        e = self.target - p
        self.integ = (self.integ + DT * e).clamp(-5.0, 5.0)
        return clip_disc((5.0 * e - 4.2 * v + 3.0 * self.integ) / 16.0 + self.noise())


class Rung0(Rung):
    name = "rung0"
    obs_dim, act_dim, out_dim, in_dim = 4, 2, 2, 6
    scale = (A_SCALE, A_SCALE)
    families = ("wind", "tether", "thick")
    week_kinds = WEEK_KINDS
    tour = ("earth", "moon", "earth", "deep", "moon", "wind", "earth", "heavy", "deep", "tether", "earth")
    named_worlds, display, param_keys = NAMED, DISPLAY, PARAM_KEYS
    kf = dict(prior=(16.0, 1.5, 0.0, -6.0), var=(25.0, 1.0, 16.0, 16.0), q=(1e-3, 1e-5, 1e-4, 1e-4),
              r=(SIGMA_A ** 2, SIGMA_A ** 2), lo=(2.0, 0.0, -30.0, -30.0), hi=(60.0, 10.0, 30.0, 30.0))

    def encode(self, obs, u):
        return torch.cat([obs[..., :2] / P_SCALE, obs[..., 2:4] / V_SCALE, u], dim=-1)

    def world(self, B, device, gen, params):
        return World(B, device, gen, params)

    def driver(self, B, device, gen, interval=(30, 70), reachable=False):
        return Driver(B, device, gen, interval=interval)

    def sample(self, B, family, gen, device):
        return sample_family(B, family, gen, device)

    def corner(self, B, i, gen, device):
        return sample_corner(B, i, gen, device)

    def randomize(self, world, gen):
        world.p = (torch.rand(world.B, 2, generator=gen, device=world.device) * 2 - 1) * 5.0
        world.v = torch.randn(world.B, 2, generator=gen, device=world.device) * 1.5

    def design(self, obs, u):
        """Rows of a = alpha*u - beta*v + g as a linear model in (alpha, beta, gx, gy)."""
        v, z, o = obs[:, 2:4], torch.zeros_like(u[:, 0]), torch.ones_like(u[:, 0])
        return torch.stack([torch.stack([u[:, 0], -v[:, 0], o, z], -1), torch.stack([u[:, 1], -v[:, 1], z, o], -1)], dim=1)

    def pilot(self, learner, state, obs, driver):
        """Ask the learner what thrust does, then solve for the thrust that gives the wanted acceleration."""
        B, dev = obs.shape[0], obs.device
        a_des = 5.0 * (driver.target - obs[:, :2]) - 4.2 * obs[:, 2:4]
        a_des = a_des * 16.0 / a_des.norm(dim=-1, keepdim=True).clamp_min(16.0)
        zero = torch.zeros(B, 2, device=dev)
        ex = torch.tensor([1.0, 0.0], device=dev).expand(B, 2)
        ey = torch.tensor([0.0, 1.0], device=dev).expand(B, 2)
        a0 = learner.predict(state, obs, zero)
        J = torch.stack([learner.predict(state, obs, ex) - a0, learner.predict(state, obs, ey) - a0], dim=-1)
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        ok = torch.isfinite(det) & (det.abs() > 4.0)
        J = torch.where(ok[:, None, None], J, 12.0 * torch.eye(2, device=dev).expand(B, 2, 2))
        u = clip_disc(torch.linalg.solve(J, (a_des - a0)[:, :, None]).squeeze(-1))
        return clip_disc(u + 0.05 * torch.randn(B, 2, generator=driver.gen, device=dev))

    def probe(self, learner, state, obs):
        B, dev = obs.shape[0], obs.device
        zero = torch.zeros(B, 2, device=dev)
        ex = torch.tensor([1.0, 0.0], device=dev).expand(B, 2)
        ey = torch.tensor([0.0, 1.0], device=dev).expand(B, 2)
        still = torch.cat([obs[:, :2], zero], dim=-1)
        g = learner.predict(state, still, zero)
        alpha = 0.5 * ((learner.predict(state, still, ex) - g)[:, 0] + (learner.predict(state, still, ey) - g)[:, 1])
        beta = -0.5 * ((learner.predict(state, torch.cat([obs[:, :2], ex], -1), zero) - g)[:, 0]
                       + (learner.predict(state, torch.cat([obs[:, :2], ey], -1), zero) - g)[:, 1])
        return torch.stack([alpha, beta, g[:, 0], g[:, 1]], dim=-1)


RUNG0 = register(Rung0())
