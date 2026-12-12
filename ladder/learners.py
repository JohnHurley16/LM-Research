"""The contenders, written once for every rung.

Each tick a learner answers one question: given what the sensors say and the command about to
be applied, what acceleration will be measured? Three calls, batched over B streams:

    state = learner.init_state(B, device)
    a_hat = learner.predict(state, obs, u)        # look, change nothing
    state = learner.observe(state, obs, u, y)     # the reading arrived: commit it

`unroll(X, Y)` runs the same thing over whole training flights (teacher forced).

    truth        knows the hidden numbers. The floor. Not a contender.
    kalman       knows the form of the training physics, fits the numbers with a Kalman filter
                 whose plasticity jumps with surprise. "+bank" adds the memory bank.
    mlp          no memory at all. Must fail, or the tests are not testing adaptation.
    gru          frozen recurrent net that adapts inside its hidden state.
    looped       a recurrent core that settles: the same weights applied several times per tick.
    transformer  frozen causal transformer that adapts inside a fixed context window.
    finetune     the mlp with every weight nudged by SGD at run time. Adapts, and forgets.
    X+rls        a trained model, unchanged, beside a copy with a fast readout on the error it leaves (assisted).
    A|B          two learners side by side: whichever has predicted better lately speaks (Arbiter).
    fast-*       ours: slow features plus a fast readout written at run time.
                 hebb: local rule, change = gate * error * input.   diag: the same with each input
                 scaled by its own running variance (still local).   rls: recursive least squares
                 (not local). "-nogate" removes the surprise gate, "-sparse" swaps the feature net
                 for routed low-bit blocks, "+bank" adds the memory bank.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bank import Bank
from .core import A_SCALE, Rung


class Learner(nn.Module):
    name = "base"
    trainable = True

    def __init__(self, rung: Rung):
        super().__init__()
        self.R = rung
        self.register_buffer("sc", torch.tensor(rung.scale), persistent=False)

    def enc(self, obs, u):
        return self.R.encode(obs, u)

    def encX(self, X):
        return self.R.encode(X[..., :self.R.obs_dim], X[..., self.R.obs_dim:])

    def init_state(self, B: int, device) -> dict:
        return {}

    def predict(self, state: dict, obs, u):
        raise NotImplementedError

    def observe(self, state: dict, obs, u, y) -> dict:
        return state

    def uncertainty(self, state: dict, obs, u):
        """How unsure the learner is about what this command would do, or None if it cannot say."""
        return None

    def unroll(self, X, Y):
        B, T = X.shape[:2]
        O = self.R.obs_dim
        st, out = self.init_state(B, X.device), []
        for t in range(T):
            out.append(self.predict(st, X[:, t, :O], X[:, t, O:]))
            st = self.observe(st, X[:, t, :O], X[:, t, O:], Y[:, t])
        return torch.stack(out, dim=1)


# --------------------------------------------------------------------------- references

class Truth(Learner):
    """Reads the hidden physics straight from the world. A reference line, never a contender."""
    name, trainable = "truth", False

    def __init__(self, rung):
        super().__init__(rung)
        self.world = None

    def predict(self, state, obs, u):
        return self.world.accel(u)


class Kalman(Learner):
    """Knows the form of the training physics (rung.design) and has to find the numbers from the readings."""
    name, trainable = "kalman", False

    def __init__(self, rung, nis_gate: float = 3.0, bank: bool = False):
        super().__init__(rung)
        assert rung.kf is not None, f"{rung.name} has no known form"
        self.nis_gate, self.bank = nis_gate, (Bank() if bank else None)
        if bank:
            self.name = "kalman+bank"
        for k, v in rung.kf.items():
            self.register_buffer("kf_" + k, torch.tensor(v), persistent=False)

    def init_state(self, B, device):
        n = self.kf_prior.numel()
        st = {"theta": self.kf_prior.to(device).repeat(B, 1), "P": torch.diag(self.kf_var.to(device)).repeat(B, 1, 1),
              "s": torch.ones(B, device=device)}
        if self.bank:
            st.update(self.bank.init(B, device, (n,), (self.R.out_dim, n), self.R.out_dim))
        return st

    def predict(self, state, obs, u):
        return torch.einsum("bon,bn->bo", self.R.design(obs, u), state["theta"])

    def uncertainty(self, state, obs, u):
        D = self.R.design(obs, u)
        return torch.einsum("bon,bnm,bom->b", D, state["P"], D)

    def observe(self, state, obs, u, y):
        th, P, s = state["theta"].clone(), state["P"].clone(), state["s"]
        D, dev, out = self.R.design(obs, u), y.device, self.R.out_dim
        nis = torch.zeros(y.shape[0], device=dev)
        e0 = ((y - torch.einsum("bon,bn->bo", D, th)) / self.sc).norm(dim=-1) * A_SCALE
        for ax in range(out):
            phi = D[:, ax]
            Pp = torch.bmm(P, phi[:, :, None]).squeeze(-1)
            S = self.kf_r[ax] + (phi * Pp).sum(-1)
            e = y[:, ax] - (phi * th).sum(-1)
            K = Pp / S[:, None]
            th = th + K * e[:, None]
            P = P - K[:, :, None] * Pp[:, None, :]
            nis = nis + e * e / S / out
        s = 0.7 * s + 0.3 * nis
        gate = s > self.nis_gate                       # the world just changed: reopen to the prior
        P = 0.5 * (P + P.transpose(1, 2))
        idx = torch.arange(th.shape[1], device=dev)
        d = P[:, idx, idx] + self.kf_q
        d = torch.where(gate[:, None], torch.maximum(d, self.kf_var), d)
        P[:, idx, idx] = d
        s = torch.where(gate, torch.ones_like(s), s)
        th = torch.minimum(torch.maximum(th, self.kf_lo), self.kf_hi)
        new = dict(state); new.update(theta=th, P=P, s=s)
        if self.bank:
            pred = lambda Pm, Fm: torch.einsum("bmp,bnop->bmno", Pm, Fm) / self.sc
            th2, did = self.bank.step(new, state["theta"], th, D, y / self.sc, e0, pred)
            if bool(did.any()):
                P = P.clone(); P[did] = torch.diag(0.1 * self.kf_var)
                new.update(theta=th2, P=P)
        return new


# --------------------------------------------------------------------------- baselines

class StaticMLP(Learner):
    name = "mlp"

    def __init__(self, rung, width: int = 96):
        super().__init__(rung)
        self.net = nn.Sequential(nn.Linear(rung.in_dim, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, rung.out_dim))

    def predict(self, state, obs, u):
        return self.sc * self.net(self.enc(obs, u))

    def unroll(self, X, Y):
        return self.sc * self.net(self.encX(X))


class GRULearner(Learner):
    name = "gru"

    def __init__(self, rung, hidden: int = 96):
        super().__init__(rung)
        self.gru = nn.GRU(rung.in_dim + rung.out_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + rung.in_dim, 96), nn.GELU(), nn.Linear(96, rung.out_dim))
        self.hidden = hidden

    def unroll(self, X, Y):
        x = self.encX(X)
        yprev = torch.cat([torch.zeros_like(Y[:, :1]), Y[:, :-1]], dim=1) / self.sc
        h, _ = self.gru(torch.cat([x, yprev], dim=-1))
        return self.sc * self.head(torch.cat([h, x], dim=-1))

    def init_state(self, B, device):
        return {"h": torch.zeros(1, B, self.hidden, device=device), "yprev": torch.zeros(B, self.R.out_dim, device=device)}

    def _step(self, state, obs, u):
        x = self.enc(obs, u)
        out, hn = self.gru(torch.cat([x, state["yprev"] / self.sc], dim=-1)[:, None], state["h"])
        return x, out[:, 0], hn

    def predict(self, state, obs, u):
        x, out, _ = self._step(state, obs, u)
        return self.sc * self.head(torch.cat([out, x], dim=-1))

    def observe(self, state, obs, u, y):
        _, _, hn = self._step(state, obs, u)
        return {"h": hn, "yprev": y}


class LoopedCore(Learner):
    """Depth through time: one small recurrent block applied `loops` times per tick with tied weights.

    With halt=True each stream stops looping when its own halting unit says so (adaptive
    computation time), and training pays a small price per loop used. loops=1 is a plain GRU.
    hidden is the number of units in the block: 96, or a multiple of it for a wider core
    (looped-3-x2 has twice the units, which is close to four times the weights).
    """

    def __init__(self, rung, hidden: int = 96, loops: int = 3, halt: bool = False, ponder_cost: float = 1e-3):
        super().__init__(rung)
        self.name = f"looped-{loops}" + ("-halt" if halt else "") + (f"-x{hidden // 96}" if hidden != 96 else "")
        self.loops, self.halt, self.hidden, self.ponder_cost = loops, halt, hidden, ponder_cost
        self.inp = nn.Linear(rung.in_dim + rung.out_dim, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.stop = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.Linear(hidden + rung.in_dim, 96), nn.GELU(), nn.Linear(96, rung.out_dim))
        self._ponder = None

    def _settle(self, z, x, yprev):
        tok = self.inp(torch.cat([x, yprev / self.sc], dim=-1))
        if not self.halt:
            for _ in range(self.loops):
                z = self.cell(tok, z)
            return z, torch.full((z.shape[0],), float(self.loops), device=z.device)
        acc = torch.zeros(z.shape[0], device=z.device)
        used = torch.zeros_like(acc)
        mix = torch.zeros_like(z)
        for k in range(self.loops):
            z = self.cell(tok, z)
            h = torch.sigmoid(self.stop(z)).squeeze(-1)
            running = (acc < 1 - 1e-6).float()
            p = torch.where((acc + h >= 1) | torch.full_like(acc, k == self.loops - 1).bool(), 1 - acc, h) * running
            mix = mix + p[:, None] * z
            used = used + running
            acc = acc + p
        return mix, used

    def init_state(self, B, device):
        return {"z": torch.zeros(B, self.hidden, device=device), "yprev": torch.zeros(B, self.R.out_dim, device=device)}

    def predict(self, state, obs, u):
        x = self.enc(obs, u)
        z, _ = self._settle(state["z"], x, state["yprev"])
        return self.sc * self.head(torch.cat([z, x], dim=-1))

    def observe(self, state, obs, u, y):
        z, _ = self._settle(state["z"], self.enc(obs, u), state["yprev"])
        return {"z": z, "yprev": y}

    def unroll(self, X, Y):
        B, T = X.shape[:2]
        x = self.encX(X)
        z, yprev = torch.zeros(B, self.hidden, device=X.device), torch.zeros_like(Y[:, 0])
        out, used = [], 0.0
        for t in range(T):
            z, n = self._settle(z, x[:, t], yprev)
            out.append(self.head(torch.cat([z, x[:, t]], dim=-1)))
            used = used + n.mean()
            yprev = Y[:, t]
        self._ponder = used / T
        return self.sc * torch.stack(out, dim=1)

    def extra_loss(self):
        return self.ponder_cost * self._ponder if (self.halt and self._ponder is not None) else 0.0


class TransformerLearner(Learner):
    """Causal transformer over the last `context` ticks. Whatever is older than that is gone."""
    name = "transformer"

    def __init__(self, rung, d: int = 64, layers: int = 2, heads: int = 4, context: int = 64):
        super().__init__(rung)
        self.K, self.tok = context, rung.in_dim + rung.out_dim
        self.inp = nn.Linear(self.tok, d)
        self.pos = nn.Parameter(0.02 * torch.randn(context, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc_ = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, rung.out_dim)
        self.register_buffer("mask", torch.triu(torch.full((context, context), float("-inf")), diagonal=1), persistent=False)

    def _run(self, tok):
        L = tok.shape[1]
        return self.sc * self.out(self.norm(self.enc_(self.inp(tok) + self.pos[:L], mask=self.mask[:L, :L])))

    def unroll(self, X, Y):
        B, T = X.shape[:2]
        K, n = self.K, X.shape[1] // self.K
        x = self.encX(X[:, :n * K]).reshape(B * n, K, -1)
        y = (Y[:, :n * K] / self.sc).reshape(B * n, K, -1)
        yprev = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], dim=1)
        out = self._run(torch.cat([x, yprev], dim=-1)).reshape(B, n * K, -1)
        if n * K < T:      # leftover ticks are predicted from a fresh window
            out = torch.cat([out, self.unroll(X[:, -K:], Y[:, -K:])[:, -(T - n * K):]], dim=1)
        return out

    def init_state(self, B, device):
        return {"buf": torch.zeros(B, self.K - 1, self.tok, device=device), "n": 0, "yprev": torch.zeros(B, self.R.out_dim, device=device)}

    def _window(self, state, obs, u):
        tok = torch.cat([self.enc(obs, u), state["yprev"] / self.sc], dim=-1)[:, None]
        n = min(state["n"], self.K - 1)
        seq = torch.cat([state["buf"][:, self.K - 1 - n:], tok], dim=1).clone()
        seq[:, 0, self.R.in_dim:] = 0.0          # the oldest token's previous reading lies outside the window
        return tok, seq

    def predict(self, state, obs, u):
        return self._run(self._window(state, obs, u)[1])[:, -1]

    def observe(self, state, obs, u, y):
        tok, _ = self._window(state, obs, u)
        return {"buf": torch.cat([state["buf"][:, 1:], tok], dim=1), "n": state["n"] + 1, "yprev": y}

    def load_state_dict(self, sd, *a, **k):      # checkpoints written before the encoder was renamed
        sd = {(("enc_." + n[4:]) if n.startswith("enc.") else n): v for n, v in sd.items()}
        return super().load_state_dict(sd, *a, **k)


class OnlineFinetune(Learner):
    """The trained mlp, with a private copy of every weight per stream, updated by SGD each tick."""
    name, trainable = "finetune", False

    def __init__(self, base: StaticMLP, lr: float = 0.05, window: int = 8, clip: float = 1.0):
        super().__init__(base.R)
        self.base, self.lr, self.window, self.clip = base, lr, window, clip

    def init_state(self, B, device):
        ps = [p.detach().clone().unsqueeze(0).repeat(B, *([1] * p.dim())) for p in self.base.net.parameters()]
        return {"params": ps, "xb": torch.zeros(B, self.window, self.R.in_dim, device=device),
                "yb": torch.zeros(B, self.window, self.R.out_dim, device=device), "n": 0}

    @staticmethod
    def _f(ps, x):
        h = x
        for i in range(0, len(ps), 2):
            h = torch.einsum("boi,bni->bno", ps[i], h) + ps[i + 1][:, None, :]
            if i < len(ps) - 2:
                h = F.gelu(h)
        return h

    def predict(self, state, obs, u):
        return self.sc * self._f(state["params"], self.enc(obs, u)[:, None])[:, 0]

    def observe(self, state, obs, u, y):
        xb = torch.cat([state["xb"][:, 1:], self.enc(obs, u)[:, None]], dim=1)
        yb = torch.cat([state["yb"][:, 1:], (y / self.sc)[:, None]], dim=1)
        n = min(state["n"] + 1, self.window)
        with torch.enable_grad():
            ps = [p.detach().requires_grad_(True) for p in state["params"]]
            loss = ((self._f(ps, xb[:, -n:]) - yb[:, -n:]) ** 2).sum(-1).mean(-1).sum()
            grads = torch.autograd.grad(loss, ps)
        norm = torch.sqrt(sum(g.flatten(1).pow(2).sum(-1) for g in grads))              # one norm per stream
        scale = torch.clamp(self.clip / norm.clamp_min(1e-9), max=1.0)
        new = [(p - self.lr * g * scale.view(-1, *([1] * (g.dim() - 1)))).detach() for p, g in zip(ps, grads)]
        return {"params": new, "xb": xb, "yb": yb, "n": n}


# --------------------------------------------------------------------------- ours

class SparseBlocks(nn.Module):
    """Many small blocks, few awake: each input is routed to the k blocks whose prototype it most resembles.

    Only the chosen blocks compute and only they receive gradient. With ternary=True every block
    weight is rounded to {-1, 0, +1} times one scale per block on the forward pass (straight-through).
    Sparse between blocks, dense within: each awake block is one small dense matmul.
    """

    def __init__(self, din, dout, blocks: int = 32, width: int = 16, k: int = 2, ternary: bool = False):
        super().__init__()
        self.k, self.ternary, self.blocks = k, ternary, blocks
        self.proto = nn.Parameter(torch.randn(blocks, din))
        self.W1 = nn.Parameter(torch.randn(blocks, width, din) / din ** 0.5)
        self.b1 = nn.Parameter(torch.zeros(blocks, width))
        self.W2 = nn.Parameter(torch.randn(blocks, dout, width) / width ** 0.5)
        self.last_idx = None

    def _q(self, W):
        if not self.ternary:
            return W
        s = W.abs().mean(dim=(-1, -2), keepdim=True).clamp_min(1e-8)
        return W + ((W / s).round().clamp(-1, 1) * s - W).detach()

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        sim = F.normalize(flat, dim=-1) @ F.normalize(self.proto, dim=-1).T
        top, idx = sim.topk(self.k, dim=-1)
        w = torch.softmax(8.0 * top, dim=-1)
        h = F.gelu(torch.einsum("nkwd,nd->nkw", self._q(self.W1)[idx], flat) + self.b1[idx])
        o = torch.einsum("nkow,nkw->nko", self._q(self.W2)[idx], h)
        self.last_idx = idx
        return torch.tanh((w[..., None] * o).sum(1)).reshape(*x.shape[:-1], -1)


class FastWeights(Learner):
    """Slow features, a fast readout written at run time, a surprise gate, and a bank of remembered worlds.

    prediction = (W_slow + W_fast) . phi(x),   phi(x) = [features(x), x, 1]

    W_fast starts at zero for every stream and is the only thing that changes at run time.
    No backward pass happens at run time. Training and sleep backpropagate through the unrolled
    writer to shape the slow parts: the features, W_slow, the per-input plasticity and the gate.

    On a rung whose readings have spikes (rung.huber is set), the error the writer uses is clipped
    at that width, so one impact cannot rewrite the fast weights. robust_write=False turns that off.
    """
    robust_write = True

    def __init__(self, rung, feat: int = 24, width: int = 64, writer: str = "hebb", gate: bool = True,
                 bank: bool = False, slots: int = 6, net: str = "mlp", name: str | None = None):
        super().__init__(rung)
        assert writer in ("hebb", "diag", "rls")
        self.writer, self.gate_on, self.slots = writer, gate, slots
        self.bank_on, self.bank = bank, Bank(slots)
        self.name = name or f"fast-{writer}"
        if net == "sparse":
            self.net = SparseBlocks(rung.in_dim, feat)
        elif net == "ternary":
            self.net = SparseBlocks(rung.in_dim, feat, ternary=True)
        else:
            self.net = nn.Sequential(nn.Linear(rung.in_dim, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                     nn.Linear(width, feat), nn.Tanh())
        self.D = feat + rung.in_dim + 1
        self.W_slow = nn.Parameter(torch.zeros(rung.out_dim, self.D))
        self.log_plast = nn.Parameter(torch.zeros(self.D))      # hebb/diag: plasticity of each input line
        self.eta_lo = nn.Parameter(torch.tensor(-2.5))          # hebb/diag: resting learning rate (through a sigmoid)
        self.eta_gain = nn.Parameter(torch.tensor(3.0))         # hebb/diag: how far surprise opens it
        self.gate_k = nn.Parameter(torch.tensor(1.5))
        self.gate_b = nn.Parameter(torch.tensor(-4.0))
        self.log_p0 = nn.Parameter(torch.tensor(0.0))           # rls: starting uncertainty
        self.log_q = nn.Parameter(torch.tensor(-7.0))           # rls: steady drift in uncertainty
        self.log_qg = nn.Parameter(torch.tensor(-2.0))          # rls: extra uncertainty when surprised

    def features(self, x):
        return torch.cat([self.net(x), x, torch.ones_like(x[..., :1])], dim=-1)

    def _fresh(self, B, device):
        st = {"Wf": torch.zeros(B, self.R.out_dim, self.D, device=device), "s": torch.full((B,), 2e-3, device=device)}
        if self.writer == "rls":
            st["P"] = torch.exp(self.log_p0) * torch.eye(self.D, device=device).repeat(B, 1, 1)
        if self.writer == "diag":
            st["v"] = torch.full((B, self.D), 0.1, device=device)
        return st

    def init_state(self, B, device):
        st = self._fresh(B, device)
        if self.bank_on:
            st.update(self.bank.init(B, device, (self.R.out_dim, self.D), (self.D,), self.R.out_dim))
        return st

    def predict(self, state, obs, u):
        return self.sc * torch.einsum("bod,bd->bo", self.W_slow + state["Wf"], self.features(self.enc(obs, u)))

    def uncertainty(self, state, obs, u):
        if "P" not in state:
            return None
        phi = self.features(self.enc(obs, u))
        return torch.einsum("bd,bde,be->b", phi, state["P"], phi)

    def _write(self, state, phi, y_n):
        """One run-time update of the fast weights. Returns the new state pieces."""
        Wf, s = state["Wf"], state["s"]
        e = y_n - torch.einsum("bod,bd->bo", self.W_slow + Wf, phi)
        ew = e
        if self.robust_write and self.R.huber is not None:      # where readings have spikes (impacts), a single one
            ew = e.clamp(-self.R.huber, self.R.huber)           # must not rewrite the fast weights or pass for a new world
        s = 0.6 * s + 0.4 * (ew * ew).sum(-1).detach()
        gate = torch.sigmoid(self.gate_k * (torch.log(s + 1e-5) - self.gate_b)) if self.gate_on else torch.zeros_like(s)
        out = {"s": s, "e": e.detach()}
        if self.writer in ("hebb", "diag"):
            pphi = torch.exp(self.log_plast) * phi
            if self.writer == "diag":                   # each input line keeps its own running variance
                v = 0.98 * state["v"] + 0.02 * (phi * phi).detach()
                pphi, out["v"] = pphi / (1e-3 + v), v
            denom = 1e-3 + (pphi * phi).sum(-1, keepdim=True)
            eta = torch.sigmoid(self.eta_lo + gate * F.softplus(self.eta_gain))
            Wf = Wf + eta[:, None, None] * ew[:, :, None] * (pphi / denom)[:, None, :]
        else:
            eye = torch.eye(self.D, device=phi.device)
            P = state["P"] + (torch.exp(self.log_q) + gate * torch.exp(self.log_qg))[:, None, None] * eye
            Pphi = torch.bmm(P, phi[:, :, None]).squeeze(-1)
            K = Pphi / (1.0 + (phi * Pphi).sum(-1, keepdim=True))
            Wf = Wf + ew[:, :, None] * K[:, None, :]
            P = P - K[:, :, None] * Pphi[:, None, :]
            P = 0.5 * (P + P.transpose(1, 2))
            cap = 20.0 * torch.exp(self.log_p0).detach()
            big = P.diagonal(dim1=1, dim2=2).amax(-1).detach()
            out["P"] = P * torch.clamp(cap / big, max=1.0)[:, None, None]
        out["Wf"] = Wf
        return out

    def observe(self, state, obs, u, y):
        phi = self.features(self.enc(obs, u))
        y_n = y / self.sc
        new = dict(state)
        new.update(self._write(state, phi, y_n))
        if self.bank_on:
            err = new["e"].norm(dim=-1) * A_SCALE
            pred = lambda Pm, Fm: torch.einsum("bmod,bnd->bmno", self.W_slow + Pm, Fm)
            Wf, did = self.bank.step(new, state["Wf"], new["Wf"], phi.detach(), y_n, err, pred)
            new["Wf"] = Wf
            if "P" in new and bool(did.any()):          # confident again, but not closed to correction
                P = new["P"].clone()
                P[did] = 0.3 * torch.exp(self.log_p0) * torch.eye(self.D, device=y.device)
                new["P"] = P
        return new

    def unroll(self, X, Y):
        B, T = X.shape[:2]
        Phi = self.features(self.encX(X))              # features never depend on the fast state
        Yn = Y / self.sc
        st, out = self._fresh(B, X.device), []         # the bank is a run-time faculty and is not trained through
        for t in range(T):
            out.append(torch.einsum("bod,bd->bo", self.W_slow + st["Wf"], Phi[:, t]))
            st.update(self._write(st, Phi[:, t], Yn[:, t]))
        return self.sc * torch.stack(out, dim=1)


class Corrected(Learner):
    """A trained model, used exactly as it is, plus a fast readout that learns what it still gets wrong.

        prediction = core(state, x) + W_fast . [x, 1]

    The core adapts the way it always does, inside its own state. Nothing in it changes here. W_fast
    starts at zero for every stream and is written every tick by recursive least squares on the error
    the core leaves. No part of the readout is trained. Two numbers are set by hand:

        p0        how unsure the readout starts, in units of the usual error (100: a fast weight
                  may be about ten times that error)
        memory    how many ticks the readout averages over once it has settled

    Alone this is not safe: in a world the core already knows, the readout can only fit noise and add
    it to a prediction that was right. Put it beside the bare core under an Arbiter.
    """
    trainable = False

    def __init__(self, core: Learner, p0: float = 100.0, memory: float = 100.0, name: str | None = None):
        super().__init__(core.R)
        self.core, self.p0, self.memory = core, p0, memory
        self.name = name or core.name + "+correction"
        self.D = core.R.in_dim + 1

    def _phi(self, obs, u):
        x = self.enc(obs, u)
        return torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)

    def init_state(self, B, device):
        return {"core": self.core.init_state(B, device), "W": torch.zeros(B, self.R.out_dim, self.D, device=device),
                "P": self.p0 * torch.eye(self.D, device=device).repeat(B, 1, 1)}

    def predict(self, state, obs, u):
        return self.core.predict(state["core"], obs, u) + self.sc * torch.einsum("bod,bd->bo", state["W"], self._phi(obs, u))

    def uncertainty(self, state, obs, u):
        phi = self._phi(obs, u)
        return torch.einsum("bd,bde,be->b", phi, state["P"], phi)

    def observe(self, state, obs, u, y):
        phi, W = self._phi(obs, u), state["W"]
        e = (y - self.core.predict(state["core"], obs, u)) / self.sc - torch.einsum("bod,bd->bo", W, phi)
        if self.R.huber is not None:                                            # one impact must not rewrite the readout
            e = e.clamp(-self.R.huber, self.R.huber)
        P = state["P"] + (1.0 / self.memory ** 2) * torch.eye(self.D, device=y.device)      # slow drift: this sets the memory
        P = P * torch.clamp(self.p0 / P.diagonal(dim1=1, dim2=2).amax(-1), max=1.0)[:, None, None]      # never less sure than at the start
        Pphi = torch.bmm(P, phi[:, :, None]).squeeze(-1)
        K = Pphi / (1.0 + (phi * Pphi).sum(-1, keepdim=True))
        P = P - K[:, :, None] * Pphi[:, None, :]
        return {"core": self.core.observe(state["core"], obs, u, y), "W": W + e[:, :, None] * K[:, None, :], "P": 0.5 * (P + P.transpose(1, 2))}


class Arbiter(Learner):
    """Several learners follow the same flight side by side, and the one with the best recent record speaks.

    Each learner keeps its own state and sees every reading, exactly as it would alone. The record is
    a running mean of each one's squared error against the readings (noisy, but the same noise for
    all). The first learner speaks at the start, and the speaker changes only when another's record
    is better by a margin. Nothing is trained. Two numbers are set by hand:

        watch     how many ticks the records look back
        margin    another learner must have been better by this fraction to take over
    """
    trainable = False

    def __init__(self, learners, watch: float = 20.0, margin: float = 0.1, name: str | None = None):
        super().__init__(learners[0].R)
        self.learners = nn.ModuleList(learners)
        self.watch, self.margin = watch, margin
        self.name = name or "|".join(l.name for l in learners)

    def init_state(self, B, device):
        return {"subs": [l.init_state(B, device) for l in self.learners], "rec": torch.zeros(B, len(self.learners), device=device),
                "n": torch.zeros(B, device=device), "use": torch.zeros(B, dtype=torch.long, device=device)}

    def _all(self, state, obs, u):
        return torch.stack([l.predict(st, obs, u) for l, st in zip(self.learners, state["subs"])], dim=1)      # [B, learners, out]

    def predict(self, state, obs, u):
        return self._all(state, obs, u)[torch.arange(obs.shape[0], device=obs.device), state["use"]]

    def observe(self, state, obs, u, y):
        e = (y[:, None] - self._all(state, obs, u)) / self.sc
        if self.R.huber is not None:                                            # one impact must not sway the records
            e = e.clamp(-self.R.huber, self.R.huber)
        n = state["n"] + 1
        k = torch.clamp(1.0 / n, min=1.0 / self.watch)[:, None]                 # a plain mean at first, a running one after `watch` ticks
        rec = state["rec"] + k * ((e * e).sum(-1) - state["rec"])
        low, best = rec.min(dim=-1)
        use = torch.where(low < (1.0 - self.margin) * rec.gather(1, state["use"][:, None]).squeeze(1), best, state["use"])
        return {"subs": [l.observe(st, obs, u, y) for l, st in zip(self.learners, state["subs"])], "rec": rec, "n": n, "use": use}


class Shared(Arbiter):
    """Several learners side by side, as Arbiter, with who is heard settled by evidence instead of a window.

    Each learner carries a weight. At every tick the weight falls with the learner's squared error, measured against the noise
    the best of them shows (a likelihood, in effect). Then a small share of all the weight is spread evenly, so that a learner
    that was wrong for long is heard again within a few ticks of being right (fixed share: Herbster and Warmuth, 1998). What is
    said is the weighted mean of what they all say (soft), or what the heaviest says. Nothing is trained. Set by hand:

        rate      the share of the weight spread evenly at every tick
        heat      how hard an error counts: 1 takes it at face value, less is more cautious
    """

    def __init__(self, learners, rate: float = 0.01, heat: float = 1.0, soft: bool = True, slow: float = 50.0, name: str | None = None):
        super().__init__(learners, name=name)
        self.rate, self.heat, self.soft, self.slow = rate, heat, soft, slow

    def init_state(self, B, device):
        N = len(self.learners)
        return {"subs": [l.init_state(B, device) for l in self.learners], "lw": torch.full((B, N), -math.log(N), device=device),
                "s2": torch.zeros(B, device=device), "n": torch.zeros(B, device=device)}

    def predict(self, state, obs, u):
        p = self._all(state, obs, u)
        if self.soft:
            return (state["lw"].exp()[..., None] * p).sum(1)
        return p[torch.arange(obs.shape[0], device=obs.device), state["lw"].argmax(-1)]

    def observe(self, state, obs, u, y):
        e = (y[:, None] - self._all(state, obs, u)) / self.sc
        if self.R.huber is not None:                                            # one impact must not sway the weights
            e = e.clamp(-self.R.huber, self.R.huber)
        sq = (e * e).sum(-1)
        n = state["n"] + 1
        k = torch.clamp(1.0 / n, min=1.0 / self.slow)
        s2 = state["s2"] + k * (sq.min(-1).values - state["s2"])               # the noise: what the best of them shows, followed slowly
        lw = state["lw"] - self.heat * sq / (2.0 * s2[:, None].clamp_min(1e-8))
        lw = lw - torch.logsumexp(lw, -1, keepdim=True)
        w = (1.0 - self.rate) * lw.exp() + self.rate / lw.shape[1]             # the share: nobody's weight falls below rate / learners
        return {"subs": [l.observe(st, obs, u, y) for l, st in zip(self.learners, state["subs"])], "lw": w.log(), "s2": s2, "n": n}


def assisted(core: Learner, **kw) -> Arbiter:
    """The core beside a corrected copy of itself: the correction is used only while it has been the better of the two."""
    return Arbiter([core, Corrected(core, **kw)], name=core.name + "+rls")


def either(a: Learner, b: Learner) -> Arbiter:
    """Two learners side by side: whichever has been predicting better speaks."""
    return Arbiter([a, b], name=f"{a.name}|{b.name}")


PLASTICITY = ("log_plast", "eta_lo", "eta_gain", "gate_k", "gate_b")      # the local rule's own numbers (see evolve.py)


def build(name: str, rung: Rung, **kw) -> Learner:
    """truth | kalman[+bank] | mlp | gru | transformer | looped-K[-halt][-xN] | fast-{hebb,diag,rls}[-nogate][-sparse|-ternary][+bank]
    | any trained one with +rls (see assisted) | A|B (see either)"""
    if "|" in name:                # two learners side by side, the better one lately speaks
        a, b = name.split("|", 1)
        return either(build(a, rung, **kw), build(b, rung, **kw))
    if name.endswith("+rls"):      # any trained model with a fast readout on its error, used while it helps
        return assisted(build(name[:-4], rung, **kw))
    bank = name.endswith("+bank")
    base = name[:-5] if bank else name
    if base == "truth": return Truth(rung)
    if base == "kalman": return Kalman(rung, bank=bank)
    if base == "mlp": return StaticMLP(rung, **kw)
    if base == "gru": return GRULearner(rung, **kw)
    if base == "transformer": return TransformerLearner(rung, **kw)
    parts = base.split("-")
    if parts[0] == "looped":
        wide = next((int(p[1:]) for p in parts[2:] if p[:1] == "x" and p[1:].isdigit()), 1)      # looped-3-x2: twice the units
        return LoopedCore(rung, loops=int(parts[1]) if len(parts) > 1 else 3, halt="halt" in parts, **dict({"hidden": 96 * wide}, **kw))
    if parts[0] == "fast":
        net = "sparse" if "sparse" in parts else "ternary" if "ternary" in parts else "mlp"
        return FastWeights(rung, writer=parts[1], gate="nogate" not in parts, bank=bank, net=net, name=name, **kw)
    raise ValueError(name)
