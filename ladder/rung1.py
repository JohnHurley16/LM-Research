"""Rung 1: rotation and torque. The craft has a heading, one thruster along it, and a torque.

One tick, with command u = (T, Q), each in [-1, 1]:

    a_lin = alpha * T * dir(theta + skew)  -  beta * v  +  g
    w_dot = gamma * Q  -  bw * w  +  couple * T
    v' = v + DT * a_lin      p' = p + DT * v'
    w' = w + DT * w_dot      theta' = theta + DT * w'

Hidden numbers: alpha, beta, g = (gx, gy), gamma (angular acceleration at full torque), bw
(angular drag), skew (the thruster points off the heading) and couple (thrust also twists the
craft). Training worlds vary alpha, beta, gy, gamma and bw. A sideways pull, a skewed thruster
and a twisting thruster are held back.

Thrust now acts through the heading, so the physics are no longer linear in what is sensed:
a fast readout on raw inputs is not enough, the slow features have to supply thrust x direction.

Sensors: position, velocity, heading as (cos, sin), spin, and readings of (ax, ay, w_dot).
"""
from __future__ import annotations

import math
import torch

from .core import A_SCALE, DT, Rung, register, wrap
from . import rung0

SIGMA_TH, SIGMA_W, SIGMA_WD = 0.01, 0.02, 0.3
PARAM_KEYS = ("alpha", "beta", "gx", "gy", "gamma", "bw", "skew", "couple")


def _w(alpha, beta, gx, gy, gamma, bw, skew=0.0, couple=0.0):
    return dict(alpha=alpha, beta=beta, gx=gx, gy=gy, gamma=gamma, bw=bw, skew=skew, couple=couple)


NAMED = {"earth": _w(20.0, 0.5, 0.0, -9.8, 14.0, 1.0), "moon": _w(20.0, 0.05, 0.0, -1.6, 14.0, 0.2),
         "deep": _w(10.0, 3.0, 0.0, -0.6, 8.0, 3.0), "heavy": _w(13.0, 0.3, 0.0, -9.8, 7.0, 0.6),
         "wind": _w(20.0, 0.5, 5.0, -9.8, 14.0, 1.0), "skew": _w(20.0, 0.5, 0.0, -9.8, 14.0, 1.0, skew=0.4),
         "couple": _w(20.0, 0.5, 0.0, -9.8, 14.0, 1.0, couple=4.0)}
DISPLAY = dict(rung0.DISPLAY, skew="Skewed thrust", couple="Thrust twists")


def sample_family(B, family, gen, device):
    """family: 'train', a held-out kind ('wind', 'skew', 'couple'), or 'wide' (train mixed with wind and skew)."""
    r = torch.rand(B, 8, generator=gen, device=device)
    alpha, beta, gy = 8.0 + 16.0 * r[:, 0], 3.0 * r[:, 1], -12.0 * r[:, 3]
    gamma, bw = 6.0 + 14.0 * r[:, 4], 3.0 * r[:, 5]
    z = torch.zeros(B, device=device)
    gx, skew, couple = z, z, z
    sign = torch.where(r[:, 6] < 0.5, -1.0, 1.0)
    wind, sk = (3.0 + 3.0 * r[:, 2]) * sign, (0.25 + 0.35 * r[:, 7]) * sign
    if family == "wind":
        gx = wind
    elif family == "skew":
        skew = sk
    elif family == "couple":
        couple = (2.0 + 3.0 * r[:, 7]) * sign
    elif family == "wide":
        kind = torch.rand(B, generator=gen, device=device)
        gx = torch.where((kind >= 0.5) & (kind < 0.75), wind, gx)
        skew = torch.where(kind >= 0.75, sk, skew)
    elif family != "train":
        raise ValueError(family)
    alpha = torch.maximum(alpha, 1.3 * torch.sqrt(gx * gx + gy * gy) + 3.0)
    return torch.stack([alpha, beta, gx, gy, gamma, bw, skew, couple], dim=-1)


def sample_corner(B, corner, gen, device):
    r = torch.rand(B, 5, generator=gen, device=device)
    spec = [((18.0, 24.0), (0.0, 0.6), (-12.0, -8.0), (15.0, 20.0), (0.0, 0.6)),
            ((8.0, 12.0), (2.0, 3.0), (-3.0, 0.0), (6.0, 9.0), (2.0, 3.0)),
            ((13.0, 17.0), (1.0, 1.6), (-7.0, -4.5), (10.0, 13.0), (1.0, 1.6))][corner]
    alpha, beta, gy, gamma, bw = [lo + (hi - lo) * r[:, i] for i, (lo, hi) in enumerate(spec)]
    z = torch.zeros(B, device=device)
    return torch.stack([alpha, beta, z, gy, gamma, bw, z, z], dim=-1)


class World(rung0.World):
    def __init__(self, B, device, gen, params):
        super().__init__(B, device, gen, params)
        self.th = torch.zeros(B, device=device)
        self.w = torch.zeros(B, device=device)

    def observe(self):
        th = self.th + SIGMA_TH * self.randn(self.B)
        return torch.cat([self.p + rung0.SIGMA_P * self.randn(self.B, 2), self.v + rung0.SIGMA_V * self.randn(self.B, 2),
                          torch.cos(th)[:, None], torch.sin(th)[:, None], (self.w + SIGMA_W * self.randn(self.B))[:, None]], dim=-1)

    def _free(self, p, v, th, w, u):
        """Accelerations of free flight (no contact): [B,3] = (ax, ay, w_dot)."""
        al, be, gx, gy, ga, bw, sk, co = self.params[:, :8].unbind(-1)
        T, Q = u[:, 0], u[:, 1]
        ax = al * T * torch.cos(th + sk) - be * v[:, 0] + gx
        ay = al * T * torch.sin(th + sk) - be * v[:, 1] + gy
        return torch.stack([ax, ay, ga * Q - bw * w + co * T], dim=-1)

    def accel(self, u):
        return self._free(self.p, self.v, self.th, self.w, u)

    def _noise(self):
        return torch.cat([rung0.SIGMA_A * self.randn(self.B, 2), SIGMA_WD * self.randn(self.B, 1)], dim=-1)

    def step(self, u):
        a = self.accel(u)
        self.v = self.v + DT * a[:, :2]
        self.p = self.p + DT * self.v
        self.w = self.w + DT * a[:, 2]
        self.th = self.th + DT * self.w
        return a, a + self._noise()


def _steer(r, c, s, w, noise, gain=16.0, torque=13.0):
    """Turn a wanted push r [B,2] into (thrust, torque): thrust is the part of r along the heading,
    torque swings the heading (or its reverse, whichever is nearer) towards r."""
    err = wrap(torch.atan2(r[:, 1], r[:, 0]) - torch.atan2(s, c))
    err = torch.where(err.abs() > math.pi / 2, wrap(err - math.pi), err)
    err = torch.where(r.norm(dim=-1) < 1.0, torch.zeros_like(err), err)        # nothing much wanted: hold the heading
    T = (r[:, 0] * c + r[:, 1] * s) / gain
    Q = (30.0 * err - 9.0 * w) / torque
    return torch.stack([T, Q], dim=-1) + noise


class Driver(rung0.Driver):
    """The model-free pilot for a craft that must point before it can push."""
    gains = (3.0, 4.0, 2.0)          # gentler than rung 0: it has to turn before it can brake

    def act(self, obs):
        e = self.target - obs[:, :2]
        self.integ = (self.integ + DT * e).clamp(-5.0, 5.0)
        r = self.gains[0] * e - self.gains[1] * obs[:, 2:4] + self.gains[2] * self.integ
        return _steer(r, obs[:, 4], obs[:, 5], obs[:, 6], self.noise()).clamp(-1.0, 1.0)


class Rung1(Rung):
    name = "rung1"
    obs_dim, act_dim, out_dim, in_dim = 7, 2, 3, 9
    scale = (A_SCALE, A_SCALE, A_SCALE)
    families = ("wind", "skew", "couple")
    tour = ("earth", "moon", "earth", "deep", "moon", "wind", "earth", "heavy", "deep", "skew", "earth")
    named_worlds, display, param_keys = NAMED, DISPLAY, PARAM_KEYS
    heading = True
    kf = dict(prior=(16.0, 1.5, 0.0, -6.0, 13.0, 1.5), var=(25.0, 1.0, 16.0, 16.0, 25.0, 1.0),
              q=(1e-3, 1e-5, 1e-4, 1e-4, 1e-3, 1e-5), r=(rung0.SIGMA_A ** 2, rung0.SIGMA_A ** 2, SIGMA_WD ** 2),
              lo=(2.0, 0.0, -30.0, -30.0, 1.0, 0.0), hi=(60.0, 10.0, 30.0, 30.0, 60.0, 10.0))
    World, Driver = World, Driver

    def encode(self, obs, u):
        return torch.cat([obs[..., :2] / rung0.P_SCALE, obs[..., 2:4] / rung0.V_SCALE, obs[..., 4:6], obs[..., 6:7] / 3.0, u], dim=-1)

    def world(self, B, device, gen, params):
        return self.World(B, device, gen, params)

    def driver(self, B, device, gen, interval=(30, 70), reachable=False):
        return self.Driver(B, device, gen, interval=interval, box=5.0)

    def sample(self, B, family, gen, device):
        return sample_family(B, family, gen, device)

    def corner(self, B, i, gen, device):
        return sample_corner(B, i, gen, device)

    def randomize(self, world, gen):
        r = lambda *shape: torch.rand(*shape, generator=gen, device=world.device)
        world.p = (r(world.B, 2) * 2 - 1) * 4.0
        world.v = torch.randn(world.B, 2, generator=gen, device=world.device) * 1.5
        world.th = (r(world.B) * 2 - 1) * math.pi
        world.w = torch.randn(world.B, generator=gen, device=world.device)

    def design(self, obs, u):
        """Free flight as a linear model in (alpha, beta, gx, gy, gamma, bw)."""
        v, c, s, w, T, Q = obs[:, 2:4], obs[:, 4], obs[:, 5], obs[:, 6], u[:, 0], u[:, 1]
        z, o = torch.zeros_like(T), torch.ones_like(T)
        return torch.stack([torch.stack([T * c, -v[:, 0], o, z, z, z], -1), torch.stack([T * s, -v[:, 1], z, o, z, z], -1),
                            torch.stack([z, z, z, z, Q, -w], -1)], dim=1)

    def _ask(self, learner, state, obs):
        """What the learner expects from no command, full thrust and full torque."""
        B, dev = obs.shape[0], obs.device
        zero = torch.zeros(B, 2, device=dev)
        a0 = learner.predict(state, obs, zero)
        aT = learner.predict(state, obs, torch.tensor([1.0, 0.0], device=dev).expand(B, 2)) - a0
        aQ = learner.predict(state, obs, torch.tensor([0.0, 1.0], device=dev).expand(B, 2)) - a0
        return a0, aT, aQ

    def pilot(self, learner, state, obs, driver):
        """Fly by the learner's beliefs: which way its thrust really pushes, how hard, and what torque does."""
        B, dev = obs.shape[0], obs.device
        a0, aT, aQ = self._ask(learner, state, obs)
        a_des = 5.0 * (driver.target - obs[:, :2]) - 4.2 * obs[:, 2:4]
        a_des = a_des * 16.0 / a_des.norm(dim=-1, keepdim=True).clamp_min(16.0)
        r, d = a_des - a0[:, :2], aT[:, :2]
        dn2 = (d * d).sum(-1)
        ok = torch.isfinite(dn2) & (dn2 > 4.0)
        d = torch.where(ok[:, None], d, 12.0 * obs[:, 4:6])
        dn = d.norm(dim=-1).clamp_min(1e-3)
        err = wrap(torch.atan2(r[:, 1], r[:, 0]) - torch.atan2(d[:, 1], d[:, 0]))
        err = torch.where(err.abs() > math.pi / 2, wrap(err - math.pi), err)
        err = torch.where(r.norm(dim=-1) < 1.0, torch.zeros_like(err), err)
        T = ((r * d).sum(-1) / (dn * dn)).clamp(-1.0, 1.0)
        gq = torch.where(torch.isfinite(aQ[:, 2]) & (aQ[:, 2].abs() > 1.0), aQ[:, 2], torch.full_like(T, 13.0))
        Q = (30.0 * err - 9.0 * obs[:, 6] - a0[:, 2] - T * aT[:, 2]) / gq
        u = torch.stack([T, Q], dim=-1) + 0.05 * torch.randn(B, 2, generator=driver.gen, device=dev)
        return u.clamp(-1.0, 1.0)

    def probe(self, learner, state, obs):
        B, dev = obs.shape[0], obs.device
        zero = torch.zeros(B, 2, device=dev)
        still = torch.cat([obs[:, :2], zero, obs[:, 4:6], torch.zeros(B, 1, device=dev)], dim=-1)
        a0, aT, _ = self._ask(learner, state, still)
        mv = lambda vx, vy: torch.cat([obs[:, :2], torch.tensor([vx, vy], device=dev).expand(B, 2), obs[:, 4:6], torch.zeros(B, 1, device=dev)], dim=-1)
        beta = -0.5 * ((learner.predict(state, mv(1.0, 0.0), zero) - a0)[:, 0] + (learner.predict(state, mv(0.0, 1.0), zero) - a0)[:, 1])
        return torch.stack([aT[:, :2].norm(dim=-1), beta, a0[:, 0], a0[:, 1]], dim=-1)

    def extra(self, world):
        return [world.th[:, None].clone()]


RUNG1 = register(Rung1())
