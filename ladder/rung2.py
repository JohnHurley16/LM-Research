"""Rung 2: contacts. The rung-1 craft is a disc in an arena with a floor and two walls.

Touching a surface adds a stiff spring and damper along the normal and friction along the
surface, which also spins the disc:

    N   = max(0, k * depth - c * (speed into the surface)),   c = 2 * zeta * sqrt(k)
    F_t = -mu * N * tanh(slip / 0.05),   slip = surface speed of the disc at the contact point

Contact is stiff, so each tick is integrated in ten substeps; the reading is the average
acceleration over the tick. Hidden numbers: everything from rung 1, plus k (stiffness), zeta
(how dead the bounce is) and mu (friction). Training worlds vary all three. Ice (almost no
friction), bouncy surfaces (almost no damping) and a sideways pull are held back.

The force now switches on and off with position. No single linear readout covers both sides of
a wall, so this rung asks whether fast weights can re-fit quickly enough each time contact
starts and ends, or whether the slow features learn where the walls are.
"""
from __future__ import annotations

import torch

from .core import DT, register
from . import rung0, rung1

RADIUS, WALL, FLOOR, SUB = 0.45, 7.0, -6.0, 10
PARAM_KEYS = rung1.PARAM_KEYS + ("k", "zeta", "mu")
NAMED = {n: dict(w, k=1000.0, zeta=0.6, mu=0.5) for n, w in rung1.NAMED.items() if n not in ("skew", "couple")}
NAMED["ice"] = dict(NAMED["earth"], mu=0.01)
NAMED["bouncy"] = dict(NAMED["earth"], zeta=0.03)
DISPLAY = dict(rung0.DISPLAY, ice="Ice", bouncy="Bouncy walls")


def _contact(B, gen, device, mu=None, zeta=None):
    r = torch.rand(B, 3, generator=gen, device=device)
    k = 600.0 + 900.0 * r[:, 0]
    z = 0.2 + 0.8 * r[:, 1] if zeta is None else zeta[0] + (zeta[1] - zeta[0]) * r[:, 1]
    m = 0.1 + 0.8 * r[:, 2] if mu is None else mu[0] + (mu[1] - mu[0]) * r[:, 2]
    return torch.stack([k, z, m], dim=-1)


def sample_family(B, family, gen, device):
    """family: 'train', or a held-out kind: 'ice', 'bouncy', 'wind'."""
    base = rung1.sample_family(B, "wind" if family == "wind" else "train", gen, device)
    if family == "ice":
        return torch.cat([base, _contact(B, gen, device, mu=(0.0, 0.02))], dim=-1)
    if family == "bouncy":
        return torch.cat([base, _contact(B, gen, device, zeta=(0.02, 0.06))], dim=-1)
    if family not in ("train", "wind"):
        raise ValueError(family)
    return torch.cat([base, _contact(B, gen, device)], dim=-1)


class World(rung1.World):
    def _deriv(self, p, v, th, w, u):
        a = self._free(p, v, th, w, u)
        k, zeta, mu = self.params[:, 8], self.params[:, 9], self.params[:, 10]
        c = 2.0 * zeta * torch.sqrt(k)
        ax, ay, wd = a[:, 0], a[:, 1], a[:, 2]
        # floor (pushes up); the contact point is below the centre
        d = (FLOOR + RADIUS) - p[:, 1]
        N = torch.relu(k * d - c * v[:, 1]) * (d > 0)
        Ft = -mu * N * torch.tanh((v[:, 0] + w * RADIUS) / 0.05)
        ax, ay, wd = ax + Ft, ay + N, wd + 2.0 * Ft / RADIUS
        # left wall (pushes right)
        d = (-WALL + RADIUS) - p[:, 0]
        N = torch.relu(k * d - c * v[:, 0]) * (d > 0)
        Ft = -mu * N * torch.tanh((v[:, 1] - w * RADIUS) / 0.05)
        ax, ay, wd = ax + N, ay + Ft, wd - 2.0 * Ft / RADIUS
        # right wall (pushes left)
        d = p[:, 0] + RADIUS - WALL
        N = torch.relu(k * d + c * v[:, 0]) * (d > 0)
        Ft = -mu * N * torch.tanh((v[:, 1] + w * RADIUS) / 0.05)
        ax, ay, wd = ax - N, ay + Ft, wd + 2.0 * Ft / RADIUS
        return ax, ay, wd

    def _advance(self, u):
        p, v, th, w = self.p, self.v, self.th, self.w
        h = DT / SUB
        for _ in range(SUB):
            ax, ay, wd = self._deriv(p, v, th, w, u)
            v = v + h * torch.stack([ax, ay], dim=-1)
            p = p + h * v
            w = w + h * wd
            th = th + h * w
        return p, v, th, w

    def accel(self, u):
        """The average acceleration over the coming tick for command u (nothing is changed)."""
        _, v, _, w = self._advance(u)
        return torch.cat([(v - self.v) / DT, ((w - self.w) / DT)[:, None]], dim=-1)

    def step(self, u):
        p, v, th, w = self._advance(u)
        a = torch.cat([(v - self.v) / DT, ((w - self.w) / DT)[:, None]], dim=-1)
        self.p, self.v, self.th, self.w = p, v, th, w
        return a, a + self._noise()

    def touching(self):
        return ((FLOOR + RADIUS - self.p[:, 1] > 0) | (-WALL + RADIUS - self.p[:, 0] > 0) | (self.p[:, 0] + RADIUS - WALL > 0))


class Driver(rung1.Driver):
    """The same pilot, sent to waypoints that are sometimes past the floor or a wall, so it lands, skids and leans."""

    reach = False        # True: every waypoint can be reached, and three in ten sit on the floor

    def _fresh(self):
        r = torch.rand(self.B, 3, generator=self.gen, device=self.device)
        if not self.reach:
            return torch.stack([(r[:, 0] * 2 - 1) * 8.0, -7.5 + 12.5 * r[:, 1]], dim=-1)
        rest = torch.full_like(r[:, 1], FLOOR + RADIUS)
        return torch.stack([(r[:, 0] * 2 - 1) * 5.5, torch.where(r[:, 2] < 0.3, rest, rest + 10.0 * r[:, 1])], dim=-1)


class Rung2(rung1.Rung1):
    name = "rung2"
    families = ("ice", "bouncy", "wind")
    tour = ("earth", "moon", "earth", "deep", "moon", "ice", "earth", "heavy", "deep", "bouncy", "earth")
    named_worlds, display, param_keys = NAMED, DISPLAY, PARAM_KEYS
    arena = (WALL, FLOOR)
    huber = 2.0
    World, Driver = World, Driver

    def driver(self, B, device, gen, interval=(30, 70), reachable=False):
        d = self.Driver.__new__(self.Driver)
        d.reach = reachable
        d.__init__(B, device, gen, interval=interval, box=5.0)
        return d

    def sample(self, B, family, gen, device):
        return sample_family(B, family, gen, device)

    def corner(self, B, i, gen, device):
        return torch.cat([rung1.sample_corner(B, i, gen, device), _contact(B, gen, device)], dim=-1)

    def randomize(self, world, gen):
        super().randomize(world, gen)
        world.p = world.p.clamp(min=FLOOR + 1.0).clamp(-WALL + 1.0, WALL - 1.0)


RUNG2 = register(Rung2())
