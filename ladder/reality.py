"""Rung 3: stand-ins for reality. The learners are trained in our own worlds and dropped in here untouched.

Two stand-ins, both built so that nothing in training could have matched them exactly:

    shim     (and the gentler shim-mild) any rung's world behind the classic gaps between a simulator and hardware:
             thrusters that lag their command, commands rounded to a few levels, sensors
             that report one tick late, and a small constant bias on the velocity sensor.
    mujoco   a second physics engine (MuJoCo) simulating the rung 1/2 craft: a different
             integrator at 500 Hz, drag acting inside the tick, and its own contact solver
             in place of our spring-and-damper. Needs `pip install mujoco`. CPU only.

world_fn(kind, rung) returns a factory with the same signature as rung.world.
"""
from __future__ import annotations

import math
import torch

from .core import DT


class Shim:
    """Wraps a world with actuator lag, command quantisation, a one-tick sensor delay and a velocity bias."""

    def __init__(self, world, lag: float = 0.08, levels: int = 16, delay: int = 1, bias: float = 0.05):
        self.w, self.levels, self.delay = world, levels, delay
        self.k = DT / (lag + DT)
        self.u_act = None
        self.queue = []
        self.bias = bias * torch.randn(world.B, 2, generator=world.gen, device=world.device)

    def __getattr__(self, name):          # position, velocity, generator and so on come from the inner world
        return getattr(self.w, name)

    def set_params(self, params, mask=None):
        self.w.set_params(params, mask)

    def observe(self):
        obs = self.w.observe()
        obs = torch.cat([obs[:, :2], obs[:, 2:4] + self.bias, obs[:, 4:]], dim=-1)
        self.queue.append(obs)
        if len(self.queue) > self.delay + 1:
            self.queue.pop(0)
        return self.queue[0]

    def step(self, u):
        uq = torch.round(u * self.levels) / self.levels
        self.u_act = uq if self.u_act is None else self.u_act + self.k * (uq - self.u_act)
        return self.w.step(self.u_act)


XML = """
<mujoco>
  <option timestep="0.002" gravity="0 0 -9.8" integrator="implicitfast"/>
  <worldbody>
    {walls}
    <body name="craft" pos="0 0 0">
      <inertial pos="0 0 0" mass="1" diaginertia="{I} {I} {I}"/>
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <joint name="spin" type="hinge" axis="0 -1 0"/>
      <geom name="hull" type="sphere" size="{R}" contype="1" conaffinity="1"/>
      <site name="thruster" pos="0 0 0"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="thrust" site="thruster" gear="1 0 0 0 0 0" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="torque" joint="spin" gear="1" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""
WALLS = """
    <geom name="floor" type="plane" pos="0 0 {floor}" size="30 30 0.1"/>
    <geom name="left" type="plane" pos="-{wall} 0 0" zaxis="1 0 0" size="30 30 0.1"/>
    <geom name="right" type="plane" pos="{wall} 0 0" zaxis="-1 0 0" size="30 30 0.1"/>
"""


class MujocoWorld:
    """The rung 1 or rung 2 craft in MuJoCo: one model per stream, stepped on the CPU.

    Motion is in MuJoCo's x-z plane (z up); the hinge is about -y so that a positive angle
    turns from x towards z, as in our worlds. Mass is 1, so forces are accelerations.
    """
    SUB = 25          # 25 x 2 ms = one 50 ms tick

    def __init__(self, B, device, gen, params, rung):
        import mujoco
        self.mj, self.B, self.device, self.gen, self.rung = mujoco, B, device, gen, rung
        from . import rung1, rung2
        self.sig = (rung1.rung0.SIGMA_P, rung1.rung0.SIGMA_V, rung1.SIGMA_TH, rung1.SIGMA_W, rung1.rung0.SIGMA_A, rung1.SIGMA_WD)
        R = rung2.RADIUS
        self.I = 0.5 * R * R
        walls = WALLS.format(floor=rung2.FLOOR, wall=rung2.WALL) if rung.arena else ""
        xml = XML.format(walls=walls, I=self.I, R=R)
        self.models = [mujoco.MjModel.from_xml_string(xml) for _ in range(B)]
        self.datas = [mujoco.MjData(m) for m in self.models]
        self.set_params(params)

    # ----- state as tensors -----
    def _get(self, field, idx):
        return torch.tensor([[getattr(d, field)[i] for i in idx] for d in self.datas], dtype=torch.float32, device=self.device)

    @property
    def p(self):
        return self._get("qpos", (0, 1))

    @property
    def v(self):
        return self._get("qvel", (0, 1))

    @property
    def th(self):
        return self._get("qpos", (2,))[:, 0]

    @property
    def w(self):
        return self._get("qvel", (2,))[:, 0]

    def randn(self, *shape):
        return torch.randn(*shape, generator=self.gen, device=self.device)

    def set_params(self, params, mask=None):
        keys = self.rung.param_keys
        P = params.detach().cpu().tolist()
        mask = [True] * self.B if mask is None else mask.cpu().tolist()
        for i, (m, row) in enumerate(zip(self.models, P)):
            if not mask[i]:
                continue
            q = dict(zip(keys, row))
            m.opt.gravity[:] = (q["gx"], 0.0, q["gy"])
            m.dof_damping[:] = (q["beta"], q["beta"], q["bw"] * self.I)
            # thrust in the craft's own frame, turned off the heading by skew, plus the twist it adds about the hinge
            m.actuator_gear[0, :] = (q["alpha"] * math.cos(q["skew"]), 0.0, q["alpha"] * math.sin(q["skew"]), 0.0, -q["couple"] * self.I, 0.0)
            m.actuator_gear[1, 0] = q["gamma"] * self.I
            if "mu" in q:
                tc = 1.0 / (0.95 * max(q["zeta"], 0.02) * math.sqrt(q["k"]))
                m.geom_friction[:, 0] = q["mu"]
                m.geom_solref[:, :] = (max(tc, 0.005), max(q["zeta"], 0.02))

    def observe(self):
        sp, sv, sth, sw = self.sig[:4]
        th = self.th + sth * self.randn(self.B)
        return torch.cat([self.p + sp * self.randn(self.B, 2), self.v + sv * self.randn(self.B, 2),
                          torch.cos(th)[:, None], torch.sin(th)[:, None], (self.w + sw * self.randn(self.B))[:, None]], dim=-1)

    def step(self, u):
        v0, w0 = self.v, self.w
        U = u.detach().cpu().tolist()
        for m, d, c in zip(self.models, self.datas, U):
            d.ctrl[:] = c
            for _ in range(self.SUB):
                self.mj.mj_step(m, d)
        a = torch.cat([(self.v - v0) / DT, ((self.w - w0) / DT)[:, None]], dim=-1)
        noise = torch.cat([self.sig[4] * self.randn(self.B, 2), self.sig[5] * self.randn(self.B, 1)], dim=-1)
        return a, a + noise


def world_fn(kind: str, rung):
    if kind == "shim":
        return lambda B, device, gen, params: Shim(rung.world(B, device, gen, params))
    if kind == "shim-mild":      # a third of the lag, no delay, finer commands, less bias
        return lambda B, device, gen, params: Shim(rung.world(B, device, gen, params), lag=0.03, levels=64, delay=0, bias=0.02)
    if kind == "mujoco":
        if rung.name == "rung0":
            raise ValueError("the MuJoCo stand-in models the rung 1 and rung 2 craft; use --reality shim on rung 0")
        return lambda B, device, gen, params: MujocoWorld(B, device, gen, params, rung)
    raise ValueError(kind)
