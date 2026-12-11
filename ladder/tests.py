"""The tests, sleep, and the viewer trace. Written once; every function takes the rung to run on.

Every prediction score is the gap between the acceleration a learner predicted and the one that
truly happened (noise free), in m/s^2 on rung 0 and in the same scaled units on later rungs.

    adapt        a switch between two worlds from the training family
    remember     three worlds visited in rotation, each stay longer than the transformer's context
    extrapolate  home -> a kind of world never trained on -> home again
    drive        the learner's own predictions fly the craft to waypoints
    poke         does choosing its own probes speed adaptation up (learners that know their uncertainty)
    transfer     the same learners dropped into a stand-in for reality (see reality.py)

All streams switch worlds on the same tick, so curves can be averaged across streams.
"""
from __future__ import annotations

import copy
import math
import torch

from .core import A_SCALE, DT, Rung, make_gen
from .learners import Truth


@torch.no_grad()
def fly(learner, phases, B, device, seed, rung: Rung, drive=False, interval=(30, 70), keep=False, probe=False,
        world_fn=None, curious=0, pick="max", reachable=False, battery=0):
    """Fly B streams through phases = [(params, ticks), ...].

    Returns err [T,B], miss [T,B] (NaN except on the tick a waypoint is left), track [T,B], the final
    state, and optionally the sensed flight (keep) or the per-tick record for the viewer (probe).
    world_fn builds a different world (a reality stand-in). curious=K lets the learner choose among
    K jittered versions of the pilot's command: the one it is least sure about, or a random one.
    """
    learner.to(device)            # the reference learners and wrappers carry buffers too; a no-op for a model already there
    gen = make_gen(seed, device)
    world = (world_fn or rung.world)(B, device, gen, phases[0][0])
    driver = rung.driver(B, device, gen, interval=interval, reachable=reachable)
    if isinstance(learner, Truth):
        learner.world = world
    state = learner.init_state(B, device)
    sc = torch.tensor(rung.scale, device=device)
    nan = torch.full((B,), float("nan"), device=device)
    ar = torch.arange(B, device=device)
    err, miss, track, Xs, Ys, rec, bat = [], [], [], [], [], [], []
    bg = make_gen(seed + 999, device)        # a separate stream of numbers, so the battery never disturbs the flight
    for params, ticks in phases:
        world.set_params(params)
        for _ in range(ticks):
            changed, old = driver.update_targets()
            miss.append(torch.where(changed, (world.p - old).norm(dim=-1), nan))
            obs = world.observe()
            u = rung.pilot(learner, state, obs, driver) if drive else driver.act(obs)
            if curious:
                cands = (u[None] + 0.25 * torch.randn(curious, *u.shape, generator=gen, device=device)).clamp(-1, 1)
                best = torch.randint(curious, (B,), generator=gen, device=device)
                scores = [learner.uncertainty(state, obs, c) for c in cands]
                if pick == "max" and scores[0] is not None:
                    best = torch.stack(scores).argmax(dim=0)
                u = cands[best, ar]
            a_hat = learner.predict(state, obs, u)
            if battery:      # how well does it know what *other* commands would do, right now?
                cmds = torch.rand(battery, B, rung.act_dim, generator=bg, device=device) * 2 - 1
                bat.append(torch.stack([((learner.predict(state, obs, c) - world.accel(c)) / sc).norm(dim=-1) for c in cmds]).mean(0) * A_SCALE)
            row = None
            if probe:
                row = [world.p.clone(), world.v.clone(), u.clone(), driver.target.clone(), None, a_hat[:, :2].clone(),
                       rung.probe(learner, state, obs), rung.extra(world)]
            a, y = world.step(u)
            state = learner.observe(state, obs, u, y)
            err.append(((a_hat - a) / sc).norm(dim=-1) * A_SCALE)
            track.append((world.p - driver.target).norm(dim=-1))
            if keep:
                Xs.append(torch.cat([obs, u], dim=-1)); Ys.append(y)
            if probe:
                row[4] = a[:, :2].clone(); rec.append(row)
    out = {"err": torch.stack(err), "miss": torch.stack(miss), "track": torch.stack(track), "state": state}
    if keep:
        out["X"], out["Y"] = torch.stack(Xs, 1), torch.stack(Ys, 1)
    if battery:
        out["bat"] = torch.stack(bat)
    if probe:
        out["rec"] = rec
    return out


def _f(x) -> float:
    return float(x)


def _curve(e):
    return [round(_f(v), 4) for v in e.mean(1)]


def _first_below(curve, level):
    idx = (curve < level).nonzero()
    return int(idx[0]) if len(idx) else None


def test_adapt(learner, B, device, seed, rung, **kw):
    g = make_gen(seed + 101, device)
    e = fly(learner, [(rung.sample(B, "train", g, device), 120), (rung.sample(B, "train", g, device), 120)], B, device, seed + 1, rung, **kw)["err"]
    return {"cold_1s": _f(e[:20].mean()), "settled": _f(e[60:120].mean()), "switch_1s": _f(e[120:140].mean()),
            "switch_settled": _f(e[180:240].mean()), "ticks_to_half": _first_below(e.mean(1)[120:], 0.5), "curve": _curve(e)}


def test_remember(learner, B, device, seed, rung, dwell=100, cycles=3):
    g = make_gen(seed + 202, device)
    worlds = [rung.corner(B, i, g, device) for i in range(3)]
    out = fly(learner, [(worlds[i % 3], dwell) for i in range(3 * cycles)], B, device, seed + 2, rung)
    e = out["err"]
    early = [_f(e[k * dwell:k * dwell + 20].mean()) for k in range(3 * cycles)]      # first second of each stay
    late = [_f(e[k * dwell + 40:(k + 1) * dwell].mean()) for k in range(3 * cycles)]
    first, again = sum(early[1:3]) / 2, sum(early[3:]) / len(early[3:])
    res = {"first_visit_1s": first, "revisit_1s": again, "saving": first - again, "settled": sum(late[1:]) / len(late[1:]),
           "early_by_visit": [round(v, 4) for v in early], "curve": _curve(e)}
    st = out["state"]
    if "recalls" in st:
        res.update(recalls_per_stream=_f(st["recalls"].float().mean()), worlds_remembered=_f(st["bank_n"].float().mean()),
                   surprises_per_stream=_f(st["onsets"].float().mean()))
    return res


def extrapolate_one(learner, B, device, seed, rung, fam, i, keep=False):
    """Home, then one kind of world never trained on, then home again. i picks the draw: the kind's place among the rung's unseen kinds.

    With keep, also returns the sensed flight as two 128-tick slices per stream: one across the switch, one deep in the new world.
    """
    g = make_gen(seed + 303 + i, device)
    home, away = rung.sample(B, "train", g, device), rung.sample(B, fam, g, device)
    out = fly(learner, [(home, 100), (away, 200), (home, 100)], B, device, seed + 3 + i, rung, keep=keep)
    e = out["err"]
    res = {"away_1s": _f(e[100:120].mean()), "away_late": _f(e[200:300].mean()),
           "back_1s": _f(e[300:320].mean()), "back_late": _f(e[340:400].mean()), "curve": _curve(e)}
    if keep:
        return res, [(out["X"][:, 86:214], out["Y"][:, 86:214]), (out["X"][:, 172:300], out["Y"][:, 172:300])]
    return res


def test_extrapolate(learner, B, device, seed, rung, keep=False):
    res, logs = {}, []
    for i, fam in enumerate(rung.families):
        if keep:
            res[fam], slices = extrapolate_one(learner, B, device, seed, rung, fam, i, keep=True)
            logs += slices
        else:
            res[fam] = extrapolate_one(learner, B, device, seed, rung, fam, i)
    if keep:
        return res, (torch.cat([x for x, _ in logs]).cpu(), torch.cat([y for _, y in logs]).cpu())
    return res


def test_drive(learner, B, device, seed, rung, pid=False, world_fn=None):
    g = make_gen(seed + 404, device)
    phases = [(rung.sample(B, "train", g, device), 180), (rung.sample(B, "train", g, device), 180),
              (rung.sample(B, rung.families[0], g, device), 180)]
    out = fly(learner, phases, B, device, seed + 4, rung, drive=not pid, interval=(60, 60), world_fn=world_fn, reachable=True)
    miss, track = out["miss"], out["track"]
    at = lambda ticks: _f(torch.nanmean(miss[ticks]))
    settled = miss[[119, 179, 299, 359]].flatten()
    return {"miss_settled": at([119, 179, 299, 359]), "miss_after_switch": at([239]),
            "miss_wind_first": at([419]), "miss_wind_settled": at([479, 539]), "track_mean": _f(track[60:].mean()),
            "miss_median": _f(settled.nanmedian()), "lost": _f((settled > 3.0).float().mean())}


def test_poke(learner, B, device, seed, rung, k=8):
    """Adapt again, but the command is jittered: once at random, once by picking the jitter the learner is least sure about."""
    g = make_gen(seed + 101, device)
    phases = [(rung.sample(B, "train", g, device), 120), (rung.sample(B, "train", g, device), 120)]
    res = {}
    for pick, tag in (("random", "random"), ("max", "curious")):      # scored on a battery of other commands, not on the one taken
        b = fly(learner, phases, B, device, seed + 1, rung, curious=k, pick=pick, battery=6)["bat"]
        res.update({f"{tag}_cold": _f(b[:20].mean()), f"{tag}_1s": _f(b[120:140].mean()), f"{tag}_settled": _f(b[180:240].mean())})
    return res


def test_transfer(learner, B, device, seed, rung, world_fn):
    """Trained in our world, dropped into the stand-in for reality: predict from a cold start, through one switch, then drive."""
    g = make_gen(seed + 505, device)
    e = fly(learner, [(rung.sample(B, "train", g, device), 160), (rung.sample(B, "train", g, device), 160)], B, device, seed + 5, rung, world_fn=world_fn)["err"]
    res = {"cold_1s": _f(e[:20].mean()), "settled": _f(e[80:160].mean()), "switch_1s": _f(e[160:180].mean()),
           "switch_settled": _f(e[240:320].mean()), "curve": _curve(e)}
    if not isinstance(learner, Truth):
        d = test_drive(learner, B, device, seed, rung, world_fn=world_fn)
        res.update(drive_miss=d["miss_median"], drive_lost=d["lost"])
    return res


def sleep(learner, wake, replay, steps, batch, device, seed, lr=5e-4, log=print, older=None, settle=False, share=0.5):
    """Consolidation. Returns a slept copy; the learner passed in is left as it was.

    The slow weights take gradient steps on the day's log, interleaved half and half with
    replay of older flights so that learning the new kind of world does not cost the old ones.

    older = (X, Y), the logs of earlier days: half of the replay half is then drawn from them.
    replay = None: nothing is rehearsed, and the whole batch is the day's log.
    settle: the step size falls to a twentieth over the night, so that the night ends on small steps.
    share: the part of each batch that is the day's log (a half unless said otherwise).
    """
    slept = copy.deepcopy(learner)
    for mod in slept.modules():      # a copied GRU's weights are scattered on a GPU: cuDNN would re-pack them at every call
        if isinstance(mod, torch.nn.RNNBase):
            mod.flatten_parameters()
    slept.train()
    opt = torch.optim.Adam(slept.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    Xw, Yw = wake
    half = max(1, batch // 2) if share == 0.5 else max(1, round(batch * share))
    rest = half if share == 0.5 else max(1, batch - half)
    n_old = rest // 2 if (older is not None and replay is not None) else 0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / max(1, steps))))) if settle else None
    for i in range(steps):
        if replay is None:
            iw = torch.randint(len(Xw), (batch,), generator=gen)
            X, Y = Xw[iw].to(device), Yw[iw].to(device)
        else:
            iw = torch.randint(len(Xw), (half,), generator=gen)
            ir = torch.randint(len(replay[0]), (rest - n_old,), generator=gen)
            Xs, Ys = [Xw[iw], replay[0][ir]], [Yw[iw], replay[1][ir]]
            if n_old:
                io = torch.randint(len(older[0]), (n_old,), generator=gen)
                Xs.append(older[0][io]); Ys.append(older[1][io])
            X, Y = torch.cat(Xs).to(device), torch.cat(Ys).to(device)
        loss = slept.R.loss(slept.unroll(X, Y), Y, slept.sc)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(slept.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        if i % max(1, steps // 3) == 0 or i == steps - 1:
            log(f"  [sleep {learner.name}] step {i:>5}/{steps}  loss {loss.item():.4f}")
    slept.eval()
    return slept


def make_trace(learners: dict, device, seed, rung, dwell=120, note=""):
    """One shared flight over the rung's named tour, with every learner's predictions alongside.

    The pilot is the model-free one, so all learners watch exactly the same flight. Returns a
    list: a header dict followed by one row per tick (the header names the columns).
    """
    tour = list(rung.tour)
    names = sorted(set(tour), key=tour.index)
    phases = [(rung.named(w, 1, device), dwell) for w in tour]
    world_idx = [names.index(w) for w in tour for _ in range(dwell)]
    recs, ref = {}, None
    for key, learner in learners.items():
        out = fly(learner, phases, 1, device, seed, rung, probe=True)
        flight = torch.stack([torch.cat([r[0][0], r[1][0], r[2][0], r[3][0], r[4][0]] + [x[0].reshape(-1) for x in r[7]]) for r in out["rec"]])
        if ref is None:
            ref = flight
        assert torch.allclose(ref, flight, atol=1e-4), f"{key} did not see the same flight"
        recs[key] = torch.stack([torch.cat([r[5][0], r[6][0]]) for r in out["rec"]])
    cols = ["t", "world", "px", "py", "vx", "vy", "ux", "uy", "tx", "ty", "ax", "ay"] + (["th"] if rung.heading else [])
    header = {"format": "thruster-trace-1", "rung": rung.name, "dt": DT, "note": note, "heading": rung.heading, "arena": rung.arena,
              "worlds": [dict(id=w, name=rung.display.get(w, w), **rung.named_worlds[w]) for w in names],
              "learners": [{"id": k, "name": getattr(v, "label", k)} for k, v in learners.items()],
              "columns": cols, "per_learner": ["ax", "ay", "alpha", "beta", "gx", "gy"]}
    rows = [header]
    for k in range(ref.shape[0]):
        row = [round((k + 1) * DT, 2), world_idx[k]] + [round(v, 3) for v in ref[k].tolist()]
        for key in learners:
            row += [round(v, 3) for v in recs[key][k].tolist()]
        rows.append(row)
    return rows
