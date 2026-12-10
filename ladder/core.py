"""What every rung of the ladder shares.

A rung is one world: its physics, its sensors, a pilot that knows nothing about the hidden
physics, the families of worlds to train and test on, and the few rung-specific helpers the
tests need. Learners, training and tests are written once against the Rung interface.

Every rung ticks at DT. A learner senses `obs`, sees the command `u` about to be applied, and
predicts the acceleration reading `y` (out_dim numbers) that arrives after the tick.
"""
from __future__ import annotations

import os

import torch

# These models are tiny: extra CPU threads buy nothing, and too many are ruinous. A cloud pod's
# container sees every core of its host (120 on the first one tried) but may use only a dozen,
# and torch then spins a thread per visible core. The first GPU test run stalled on exactly that.
# OMP_NUM_THREADS, if set, still wins.
if "OMP_NUM_THREADS" not in os.environ:
    torch.set_num_threads(min(4, torch.get_num_threads()))

DT = 0.05            # seconds per tick (20 Hz)
A_SCALE = 10.0       # errors are reported in units of this many m/s^2 per unit of scaled output


def make_gen(seed: int, device) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(int(seed))
    return g


def clip_disc(u: torch.Tensor) -> torch.Tensor:
    return u / u.norm(dim=-1, keepdim=True).clamp_min(1.0)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class Rung:
    name = "rung"
    obs_dim = act_dim = out_dim = in_dim = 0
    scale: tuple = ()             # per-output scaling used by every learner (and to report errors)
    families: tuple = ()          # kinds of world never trained on
    tour: tuple = ()              # named worlds for the viewer trace
    named_worlds: dict = {}
    display: dict = {}
    param_keys: tuple = ()
    heading = False               # does the craft have a heading the viewer should draw?
    arena = None                  # (wall_x, floor_y) if the world has walls
    kf = None                     # dict(prior, var, q, r) when the form of the training physics is known
    huber = None                  # train with a Huber loss of this width (scaled units) where readings have spikes

    def scale_t(self, device) -> torch.Tensor:
        return torch.tensor(self.scale, device=device)

    def encode(self, obs, u):                       # scaled learner input [..., in_dim]
        raise NotImplementedError

    def world(self, B, device, gen, params):
        raise NotImplementedError

    def driver(self, B, device, gen, interval=(30, 70), reachable=False):
        raise NotImplementedError

    def loss(self, pred, Y, sc):                    # training and sleep loss against the noisy readings
        z = (pred - Y) / sc
        if self.huber:
            return torch.nn.functional.huber_loss(z, torch.zeros_like(z), delta=self.huber)
        return (z ** 2).mean()

    def sample(self, B, family, gen, device):       # hidden numbers for B worlds
        raise NotImplementedError

    def corner(self, B, i, gen, device):            # three well-separated in-family worlds (Remember)
        raise NotImplementedError

    def named(self, name, B, device):
        w = self.named_worlds[name]
        return torch.tensor([[w[k] for k in self.param_keys]], device=device).repeat(B, 1)

    def randomize(self, world, gen):                # a varied starting state for training flights
        pass

    def design(self, obs, u):                       # [B, out, n]: the training physics as a linear model, if known
        return None

    def pilot(self, learner, state, obs, driver):   # fly by the learner's own predictions (Drive)
        raise NotImplementedError

    def probe(self, learner, state, obs):           # [B,4] (thrust response, drag, pull x, pull y) for the viewer
        raise NotImplementedError

    def extra(self, world):                         # extra per-tick trace columns (the heading, where there is one)
        return []


_RUNGS: dict = {}


def register(rung: Rung) -> Rung:
    _RUNGS[rung.name] = rung
    return rung


def get_rung(key) -> Rung:
    from . import rung0, rung1, rung2  # noqa: F401  (importing registers them)
    key = str(key)
    return _RUNGS[key if key.startswith("rung") else "rung" + key]


@torch.no_grad()
def flights(rung: Rung, B: int, T: int, device, gen, family: str = "train", p_switch: float = 1 / 80):
    """Training flights: X [B,T,obs+act] as sensed, Y [B,T,out] readings, A [B,T,out] the truth (for scoring only).

    The model-free pilot flies; worlds switch at random moments inside each flight.
    """
    world = rung.world(B, device, gen, rung.sample(B, family, gen, device))
    driver = rung.driver(B, device, gen)
    rung.randomize(world, gen)
    X, Y, A = [], [], []
    for _ in range(T):
        flip = torch.rand(B, generator=gen, device=device) < p_switch
        if flip.any():
            world.set_params(rung.sample(B, family, gen, device), flip)
        driver.update_targets()
        obs = world.observe()
        u = driver.act(obs)
        a, y = world.step(u)
        X.append(torch.cat([obs, u], dim=-1)); Y.append(y); A.append(a)
    return torch.stack(X, 1), torch.stack(Y, 1), torch.stack(A, 1)
