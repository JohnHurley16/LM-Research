"""A bank of remembered worlds, for any learner whose run-time knowledge is a tensor of fast parameters.

File the old world away when a surprise arrives; pick a remembered world up if it explains the
new ticks. A surprise is one tick whose error stands far above the learner's own calm level.
On that tick the fast parameters from just before it are still the old world's: they are stored,
or merged into the memory they came from. For the next ten ticks every stored world is tried
against the ticks seen since the surprise, and the first that explains them is put back.

Run time only. Nothing here is trained and no gradient flows through it. Thresholds are hand-set.
"""
from __future__ import annotations

import torch

from .core import A_SCALE


class Bank:
    def __init__(self, slots: int = 6, buf: int = 32):
        self.M, self.N = slots, buf

    def init(self, B, device, pshape, fshape, out) -> dict:
        z = lambda *shape, dtype=torch.float32: torch.zeros(*shape, dtype=dtype, device=device)
        return dict(bank=z(B, self.M, *pshape), bank_n=z(B, dtype=torch.long), used=z(B, self.M),
                    active=torch.full((B,), -1, dtype=torch.long, device=device), Fb=z(B, self.N, *fshape), Yb=z(B, self.N, out),
                    age=0, since=z(B, dtype=torch.long), open=z(B, dtype=torch.bool), floor=torch.full((B,), 0.5, device=device),
                    recalls=z(B, dtype=torch.long), onsets=z(B, dtype=torch.long))

    @torch.no_grad()
    def step(self, st: dict, before, after, feat, y_n, err, pred):
        """One tick. before/after: fast parameters either side of this tick's update. feat, y_n: this tick's
        features and scaled reading. err [B]: the error made before the update. pred(P [B,M,...], F [B,N,...])
        gives scaled predictions [B,M,N,out]. Returns (parameters to keep, mask of streams that recalled)."""
        M, dev, B = self.M, y_n.device, y_n.shape[0]
        ar = torch.arange(B, device=dev)
        age = st["age"] + 1
        floor, since = st["floor"], st["since"] + 1
        bank, bank_n, used, active = st["bank"].clone(), st["bank_n"].clone(), st["used"].clone(), st["active"].clone()
        recalls, onsets, keep_p = st["recalls"].clone(), st["onsets"].clone(), after.clone()
        inf = float("inf")
        did = torch.zeros(B, dtype=torch.bool, device=dev)

        onset = (since > 10) & (err > torch.maximum(torch.full_like(floor, 1.5), 3.5 * floor))
        if age <= 20:
            onset = torch.zeros_like(onset)
        if bool(onset.any()):                                       # leaving a world: keep what was known about it
            valid = torch.arange(M, device=dev)[None, :] < bank_n[:, None]
            F30 = st["Fb"][:, -30:]
            diff = pred(bank, F30) - pred(before[:, None], F30)
            dist = torch.where(valid, diff.pow(2).sum(-1).mean(-1).sqrt() * A_SCALE, torch.full_like(used, inf))
            dmin, near = dist.min(dim=1)
            keep = onset & (since >= 30)                            # only if it stayed long enough to learn the place
            use_active = keep & (active >= 0) & (dist[ar, active.clamp_min(0)] < 1.5)
            use_near = keep & ~use_active & (dmin < 1.0)
            fresh = keep & ~use_active & ~use_near
            full = bank_n >= M
            oldest = torch.where(valid, used, torch.full_like(used, inf)).argmin(dim=1)
            slot = torch.where(use_active, active, torch.where(use_near, near, torch.where(full, oldest, bank_n.clamp_max(M - 1))))
            blend = (use_active | use_near).view(B, *([1] * (before.dim() - 1)))
            merged = torch.where(blend, 0.5 * bank[ar, slot] + 0.5 * before, before)
            bank[ar[keep], slot[keep]] = merged[keep]
            used[ar[keep], slot[keep]] = float(age)
            bank_n = torch.where(fresh & ~full, bank_n + 1, bank_n)
            active = torch.where(onset, torch.full_like(active, -1), active)
            since = torch.where(onset, torch.zeros_like(since), since)
            onsets = onsets + onset.long()
        Fb = torch.cat([st["Fb"][:, 1:], feat[:, None]], dim=1)
        Yb = torch.cat([st["Yb"][:, 1:], y_n[:, None]], dim=1)
        opened = (st["open"] & (since <= 10)) | onset

        cand = opened & (since >= 1) & (bank_n > 0)
        if bool(cand.any()):                                        # arriving: has it been here before?
            n = 8
            w = (torch.arange(n - 1, -1, -1, device=dev)[None, :] <= since[:, None]).float()      # ticks since the surprise
            valid = torch.arange(M, device=dev)[None, :] < bank_n[:, None]
            mse = (((Yb[:, None, -n:] - pred(bank, Fb[:, -n:])) ** 2).sum(-1) * w[:, None]).sum(-1) / w.sum(-1)[:, None]
            best, idx = torch.where(valid, mse, torch.full_like(mse, inf)).min(dim=1)
            limit = torch.maximum(torch.full_like(floor, 1.0), 2.5 * floor) / A_SCALE
            did = cand & (best < limit ** 2)
            if bool(did.any()):
                keep_p[did] = bank[ar[did], idx[did]]
                used[ar[did], idx[did]] = float(age)
                active = torch.where(did, idx, active)
                recalls, opened = recalls + did.long(), opened & ~did
        floor = torch.where(since > 10, 0.98 * floor + 0.02 * err, floor)
        st.update(bank=bank, bank_n=bank_n, used=used, active=active, Fb=Fb, Yb=Yb, age=age, since=since,
                  open=opened, floor=floor, recalls=recalls, onsets=onsets)
        return keep_p, did
