"""A week of days and nights on rung 0.

Each day the craft meets a kind of world it was never trained on. Each night the looped core
sleeps on the day's log. Each morning everything is asked again: a switch at home, and every
kind of world, whether it has been met or not. The question is whether this adds up over a week,
or whether each night costs what the nights before it bought.

    python -m ladder.week --models runs/rung0-full/seed0/models --preset full --device cuda --seed 0 --out runs/rung0-week/seed0
    python -m ladder.week --models runs/cpu-assist/models --preset quick --device cpu            # minutes: checks the plumbing

Nothing is trained before the first night: the looped core and the RLS fast weights are loaded as
a rung-0 run left them. Only the core sleeps. The fast weights stay as they are all week.

Who is asked each morning:

    core     the looped core alone, as it is that morning
    pair     that core side by side with the fast weights, whichever has predicted better lately speaking

Ways of sleeping, each a week of its own from the same start:

    replay   half of every batch is the day's log, a quarter home flights, a quarter the logs of earlier days
    home     half the day's log, half home flights: earlier days are not rehearsed
    none     the day's log and nothing else
    rest     the control: as replay, but every day is spent at home and nothing new is met. What it costs is the cost of sleeping itself
    long     the replay week, then six nights more with nothing new: half of every batch home flights, half the logs of the whole week
    bank     nothing is overwritten. Each night a fresh copy of the core as trained sleeps on the day's log (half of every batch)
             and home flights (half), and joins a bank of experts. Asked each morning: the core as trained and the experts side by
             side, whoever has predicted best lately speaking ("core"), and the same with the fast weights among them ("pair")
    bank-pure  as bank, with each expert sleeping on the day's log alone
    bank-gated  as bank-pure, but the night's sleeper joins the bank only if the day was new to the bank. The bank is not told:
             it holds back some of the day's flights from sleep (a probe), and on them asks how much of what the night's
             sleeper gained over the core as trained the bank's best member already had (see gate). A day it knew adds nothing
    bank-refine  as bank-gated, and on a day the bank knew, the member that knew it best sleeps on the day's log and is
             replaced by its slept self if that is plainly better on the probe: practice, without growth
             A bank's sleepers are kept in OUT/experts. --experts loads them into a later run instead of sleeping, and --choose
             sets how the bank chooses its speaker, so the same bank can be asked again in other ways at the price of the mornings
    settle   as replay, with the step size falling to a twentieth over each night
    even     as settle, with the batch in thirds: the day's log, home flights, earlier days

The day's flight is flown by the model-free pilot, so its log is the same whoever watches, and every
way of sleeping learns from the same six logs (the week at home from six logs of its own). The morning's worlds are other worlds of the
same kinds, and the same ones every morning, so two mornings differ only in the learner.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import torch

from . import tests as T
from .core import flights, get_rung, make_gen
from .learners import Arbiter, Shared, Truth, build, either
from .report import FAMILY, _table

PRESETS = {
    "quick": dict(batch=96, flight=128, eval_streams=96, night_steps=200, replay=768, probe=96,
                  note="Quick preset: 96 streams and 200 steps a night, one seed. It shows the week running. It is not a result."),
    "full": dict(batch=512, flight=128, eval_streams=2048, night_steps=1000, replay=4096, probe=256, note="Full preset."),
    "tiny": dict(batch=16, flight=128, eval_streams=8, night_steps=2, replay=32, probe=8,
                 note="Tiny preset: a smoke test, two steps a night. The numbers mean nothing."),
}
ARMS = {"replay": "sleeping with home and earlier days rehearsed",
        "home": "sleeping with home rehearsed, earlier days not",
        "none": "sleeping on the day's log alone",
        "rest": "a week at home: sleeping every night with nothing new met",
        "long": "sleeping with home and earlier days rehearsed, then six nights more with nothing new and the whole week rehearsed",
        "bank": "a bank of experts: each night a fresh copy of the core as trained sleeps on the day's log and home flights, and nothing is overwritten",
        "bank-pure": "a bank of experts, each slept on its day's log alone",
        "bank-gated": "a bank of experts that grows only when a day is new to it",
        "bank-refine": "a bank of experts that grows only when a day is new to it, and whose experts sleep again on the days they knew",
        "settle": "sleeping with home and earlier days rehearsed, on a falling step size",
        "even": "sleeping on thirds of the day, home and earlier days, on a falling step size"}
HOW = {"replay": dict(), "home": dict(older=False), "none": dict(older=False, home=False), "rest": dict(rest=True), "long": dict(more=6),
       "bank": dict(bank=True, older=False), "bank-pure": dict(bank=True, older=False, home=False),
       "bank-gated": dict(bank=True, older=False, home=False, gated=True), "bank-refine": dict(bank=True, older=False, home=False, gated=True, refine=True),
       "settle": dict(settle=True), "even": dict(settle=True, share=1 / 3)}
DEFAULT_ARMS = ("replay", "none", "rest", "home")       # in the order they matter, should the clock run out
BANK = dict(watch=20.0, margin=0.0)                     # how a bank of experts chooses its speaker (learners.Arbiter): the best record over the last second, no margin
GATE = dict(rho=0.1, z=4.0)                             # a day is new to a gated bank if the bank lacked more than this share of what the night's sleeper gained, plainly


def load(name, rung, folder, device):
    model = build(name, rung).to(device)
    model.load_state_dict(torch.load(os.path.join(folder, f"{name}.pt"), map_location=device))
    model.eval()
    return model


def morning(learner, B, device, s, rung, kinds):
    """What one learner is asked on one morning: a switch at home, then every kind of world (first second in it, settled, first second back home)."""
    a = T.test_adapt(learner, B, device, s, rung)
    out = {"home": {"first": a["switch_1s"], "settled": a["switch_settled"]}}
    for kind in kinds:
        r = T.extrapolate_one(learner, B, device, s + 500, rung, kind, rung.week_kinds.index(kind))
        out[kind] = {"first": r["away_1s"], "settled": r["away_late"], "back": r["back_1s"]}
    return out


def day_log(rung, kind, B, device, s, draw=None):
    """The sensed flight of one day in a kind of world: two 128-tick slices per stream, as the sleep test keeps them.

    kind "train" is a day at home: other worlds of the kind the models were trained on, with draw naming the day."""
    draw = rung.week_kinds.index(kind) if draw is None else draw
    _, slices = T.extrapolate_one(Truth(rung).to(device), B, device, s, rung, kind, draw, keep=True)
    return torch.cat([x for x, _ in slices]).cpu(), torch.cat([y for _, y in slices]).cpu()


@torch.no_grad()
def _stream_errors(model, flight, device, n=512):
    """Each sequence's mean squared error against the readings, teacher-forced as in sleep, in the loss's units."""
    X, Y = flight
    out = []
    for i in range(0, len(X), n):
        x, y = X[i:i + n].to(device), Y[i:i + n].to(device)
        z = (model.unroll(x, y) - y) / model.sc
        out.append((z * z).mean(dim=(1, 2)))
    return torch.cat(out)


def gate(bank, sleeper, probe, device):
    """Was the day new to the bank? Asked on a probe: flights of the same day that the night's sleeper did not sleep on.

    Every member's squared error against the readings holds the sensors' noise, which is most of it. The noise is the same
    for all of them on the same flights, so differences between members are free of it. Two differences, stream by stream:

        worth    what the sleeper gained over the core as trained: what a night's sleep was worth today
        lacks    what the sleeper gained over the bank's best member on the probe: what the bank did not have

    rho = lacks / worth is near 0 if the bank already knew the day and near 1 if it knew nothing of it. z says how plain
    the lack is: on how many of the probe's streams the sleeper was the better of the two, as a count of standard deviations
    above half of them (a count of streams, because one wild stream can swamp a mean). Returns them with the best member's index."""
    sq = [_stream_errors(m, probe, device) for m in bank]
    c = _stream_errors(sleeper, probe, device)
    best = min(range(len(bank)), key=lambda i: float(sq[i].mean()))
    worth, lacks = sq[0] - c, sq[best] - c
    w, l = float(worth.mean()), float(lacks.mean())
    return {"best": best, "worth": w, "lacks": l, "rho": l / w if w > 0 else 0.0, "z": _plain(lacks), "errors": sq}


def _plain(d):
    """On how many streams d is above zero, as standard deviations above half of them. All streams: the square root of their number."""
    return (float((d > 0).float().mean()) - 0.5) * 2.0 * len(d) ** 0.5


def week(cfg, rung, device, seed, models, log, arms=DEFAULT_ARMS, order=None, core="looped-3", partner="fast-rls", save=None, keep=None, experts=None, choose=None):
    """One seed's week in every way of sleeping asked for. save(metrics so far) is called after the first morning and after every night.

    For a bank of experts: keep(name, expert) is called with every night's sleeper, so that a later run can ask the same bank again;
    experts is a folder of sleepers kept that way, loaded instead of sleeping where it has the night's; choose overrides week.BANK.
    With a rate in choose, every set of learners side by side is heard by weight (learners.Shared): the banks, and the pairs too."""
    order = list(order or rung.week_kinds)
    kinds = list(rung.week_kinds)
    B, s, began = cfg["eval_streams"], seed * 1000, time.time()
    torch.manual_seed(seed)
    cur0, fast = load(core, rung, models, device), load(partner, rung, models, device)

    g = make_gen(seed * 1000 + 7, device)        # home flights to rehearse: drawn as run.py draws them for its sleep test
    rep = [tuple(t.cpu() for t in flights(rung, cfg["batch"], cfg["flight"], device, g)[:2]) for _ in range(max(1, cfg["replay"] // cfg["batch"]))]
    home = (torch.cat([x for x, _ in rep]), torch.cat([y for _, y in rep]))
    seeds, met = [], {}                          # a kind met again is another day: other worlds of the kind, another flight
    for kind in order:
        seeds.append(s + 10000 * met.get(kind, 0))
        met[kind] = met.get(kind, 0) + 1
    logs = [day_log(rung, kind, B, device, ds) for kind, ds in zip(order, seeds)]
    gated = any(HOW[a].get("gated") for a in arms)      # a gated bank holds back some of each day's flights: other streams of the same day
    probes = [day_log(rung, kind, cfg["probe"], device, ds + 77) for kind, ds in zip(order, seeds)] if gated else []
    at_home = [day_log(rung, "train", B, device, s, draw=100 + n) for n in range(len(order))] if any(HOW[a].get("rest") for a in arms) else []
    per = [len(order) + HOW[a].get("more", 0) for a in arms]        # nights in each way of sleeping
    log(f"plan nights:{len(order)} steps:{cfg['night_steps']} arms:{','.join(arms)} order:{','.join(order)} per:{','.join(map(str, per))}")

    def show(tag, who, r):      # pod/progress.py counts these lines and reads the seconds at their end
        log(f"{tag:<22} {who:<7} home {r['home']['first']:.2f}/{r['home']['settled']:.2f}  " + "  ".join(f"{k} {r[k]['settled']:.2f}" for k in kinds)
            + f"  ({time.time() - began:.0f}s)")

    pick = dict(BANK, **(choose or {}))
    if "rate" in pick:              # weights by evidence and a weighted mean (learners.Shared) instead of a window: the pair is then heard that way too
        side = lambda members, name: Shared(members, name=name, rate=pick["rate"], heat=pick.get("heat", 1.0), soft=pick.get("soft", 1.0) > 0)
        pair = lambda a: side([a, fast], f"{a.name}|{fast.name}")
    else:
        side = lambda members, name: Arbiter(members, name=name, watch=pick["watch"], margin=pick["margin"])
        pair = lambda a: either(a, fast)
    t0 = time.time()
    m = {"rung": rung.name, "order": order, "kinds": kinds, "night_steps": cfg["night_steps"], "core": core, "partner": partner,
         "start": {"core": morning(cur0, B, device, s, rung, kinds), "partner": morning(fast, B, device, s, rung, kinds),
                   "pair": morning(pair(cur0).to(device), B, device, s, rung, kinds)}, "arms": {}, "seconds": {}}
    for who in ("core", "partner", "pair"):
        show("as trained", who, m["start"][who])
    m["seconds"]["morning"] = (time.time() - t0) / 3
    if save:
        save(m)
    slept = {}                      # this run's bank sleepers by (way of sleeping, night): ways that sleep alike do not sleep twice
    asked, alive = {}, []           # and a bank is asked once: its answers by its members. alive keeps every sleeper, so that no two are mistaken for one
    for arm in arms:
        how = dict(dict(older=True, home=True, settle=False, share=0.5, rest=False, more=0, bank=False, gated=False, refine=False), **HOW[arm])
        days = [("home", day) for day in at_home] if how["rest"] else list(zip(order, logs))
        nights = days + [("nothing", None)] * how["more"]         # after the week: nights with no new day behind them
        cur, rows = cur0, m["arms"].setdefault(arm, [])
        bank, whose = [cur0], ["home"]                            # a bank of experts: the core as trained, and every night's sleeper; whose is for scoring only
        founding = [None]                                         # a gated bank keeps the probe of the day that made each expert: what practice must not cost
        for n, (kind, day) in enumerate(nights):
            older = None
            if day is None:                                       # nothing new: half the batch home, half the logs of the whole week
                day = (torch.cat([d[0] for _, d in days]), torch.cat([d[1] for _, d in days]))
            elif how["older"] and n:
                older = (torch.cat([d[0] for _, d in days[:n]]), torch.cat([d[1] for _, d in days[:n]]))
            t0 = time.time()
            alike = "bank-pure" if how["bank"] and not how["home"] else arm      # bank arms that sleep alike share their sleepers, kept ones too
            names = [f"{a}-{n + 1}-{kind}.pt" for a in dict.fromkeys((arm, alike))]
            kept = next((os.path.join(experts, f) for f in names if os.path.exists(os.path.join(experts, f))), None) if experts and how["bank"] else None
            if how["bank"] and (alike, n) in slept:               # slept this run already, in another way of banking
                cur = slept[(alike, n)]
            elif kept:                                            # this night was slept in an earlier run: its sleeper is asked again
                cur = copy.deepcopy(cur0)
                cur.load_state_dict(torch.load(kept, map_location=device))
                cur.eval()
                log(f"  [kept {arm} night {n + 1}] {kept}")
            else:
                if experts and how["bank"]:
                    log(f"  [no kept sleeper {os.path.join(experts, names[0])}: sleeping]")
                cur = T.sleep(cur0 if how["bank"] else cur, day, home if how["home"] else None, cfg["night_steps"], cfg["batch"], device, seed * 100 + n,
                              log=log, older=older, settle=how["settle"], share=how["share"])
                if keep and how["bank"]:
                    keep(f"{arm}-{n + 1}-{kind}", cur)
            if how["bank"]:
                slept[(alike, n)] = cur
                alive.append(cur)
            m["seconds"].setdefault("night", time.time() - t0)
            row = {"met": kind}
            if how["gated"]:     # the sleeper joins only if the day was new to the bank; the bank is not told which days are
                v = gate(bank, cur, probes[n], device)
                new = v["rho"] > GATE["rho"] and v["z"] > GATE["z"]
                first = kind not in order[:n]
                row["gate"] = {"new": float(new), "right": float(new == first), "owner": float(new or whose[v["best"]] == kind), "rho": v["rho"], "z": v["z"]}
                did = "new: its sleeper joins the bank"
                if new:
                    bank.append(cur); whose.append(kind); founding.append(probes[n])
                else:
                    i = v["best"]
                    did = f"known to member {i} ({whose[i]}): nothing is added"
                    if how["refine"] and i > 0:                   # practice: the member that knew the day sleeps on it; its slept self takes its place
                        again = T.sleep(bank[i], day, None, cfg["night_steps"], cfg["batch"], device, seed * 100 + n + 50, log=log)
                        gain = v["errors"][i] - _stream_errors(again, probes[n], device)                      # if plainly better on today's probe,
                        cost = _stream_errors(again, founding[i], device) - _stream_errors(bank[i], founding[i], device)      # and not plainly worse on its own
                        better = _plain(gain) > GATE["z"] and _plain(cost) < GATE["z"] / 2
                        row["gate"]["refined"] = float(better)
                        did += f"; member {i} slept on the day (better on today's probe: z {_plain(gain):.1f}; worse on its own day's: z {_plain(cost):.1f}) and was " + (
                            "replaced by its slept self" if better else "left as it was")
                        alive.append(again)
                        if better:
                            bank[i] = again
                            founding[i] = (torch.cat([founding[i][0], probes[n][0]]), torch.cat([founding[i][1], probes[n][1]]))
                            if keep:
                                keep(f"{arm}-{n + 1}-{kind}-refined", again)
                if how["refine"]:
                    row["gate"].setdefault("refined", 0.0)
                row["gate"]["size"] = float(len(bank))
                log(f"  [gate {arm} night {n + 1} ({kind})] worth {v['worth']:.5f} lacks {v['lacks']:.5f} rho {v['rho']:.2f} z {v['z']:.1f}: {did} (members: {len(bank)})")
            elif how["bank"]:    # nothing is overwritten: the sleeper joins the bank, and whoever has predicted best lately speaks
                bank.append(cur); whose.append(kind)
            members = tuple(id(x) for x in bank) if how["bank"] else None
            if members in asked:                                  # the same members were asked this run already: the same questions have the same answers
                row.update(copy.deepcopy(asked[members]))
                log(f"  [a bank of these {len(bank)} members was asked earlier in this run: its answers are repeated]")
            else:
                if how["bank"]:
                    alone, beside = side(bank, "bank"), side(bank + [fast], "bank|" + fast.name)
                else:
                    alone, beside = cur, pair(cur)
                row.update(core=morning(alone.to(device), B, device, s, rung, kinds), pair=morning(beside.to(device), B, device, s, rung, kinds))
                if how["bank"]:
                    asked[members] = {"core": row["core"], "pair": row["pair"]}
            rows.append(row)
            for who in ("core", "pair"):
                show(f"{arm} night {n + 1} ({kind})", who, row[who])
            if save:
                save(m)
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    return m


def _cell(v, dp=2):
    return f"{v[0]:.{dp}f} ± {v[1]:.{dp}f}" if isinstance(v, (list, tuple)) else f"{v:.{dp}f}"


def aggregate(per_seed):
    """Mean and standard deviation over seeds of every number, keeping the shape of one seed's metrics."""
    def go(items):
        first = items[0]
        if isinstance(first, dict):
            return {k: go([it[k] for it in items]) for k in first}
        if isinstance(first, list) and first and isinstance(first[0], dict):
            return [go([it[i] for it in items]) for i in range(len(first))]
        if isinstance(first, (int, float)) and not isinstance(first, bool):
            t = torch.tensor([float(it) for it in items], dtype=torch.float64)
            return [t.mean().item(), (t.std(unbiased=False).item() if len(items) > 1 else 0.0)]
        return first
    return {k: (go([m[k] for m in per_seed]) if k in ("start", "arms", "seconds") else v) for k, v in per_seed[0].items()}


def summary(m, title, note=""):
    """The week as tables: one per way of sleeping and per who is asked. A row is a morning, a column what was asked."""
    kinds, order = m["kinds"], m["order"]
    name = lambda k: {"home": "At home, nothing new", "nothing": "Nothing new, the week rehearsed"}.get(k) or FAMILY.get(k, k)
    head = ["Morning", "Met the day before", "Home, first second", "Home, settled"] + [name(k) for k in kinds]
    row = lambda tag, met, r: [tag, met, _cell(r["home"]["first"]), _cell(r["home"]["settled"])] + [_cell(r[k]["settled"]) for k in kinds]
    md = [f"# {title}", ""] + ([note, ""] if note else [])
    md += ["Scores are the gap between predicted and true acceleration in m/s², settled in the world asked about unless it says first second. Lower is better.",
           f"The kinds are met in this order, one a day: {', '.join(name(k) for k in order)}. Each night is {m['night_steps']:,} steps.", ""]
    md += ["## As trained, before the first night", "",
           _table(head, [row("Looped core", "", m["start"]["core"]), row("Fast weights, RLS", "", m["start"]["partner"]),
                         row("The pair", "", m["start"]["pair"])]), ""]
    for arm, rows in m["arms"].items():
        bank = arm.startswith("bank")
        for who, what in (("core", "The bank without the fast weights" if bank else "The looped core alone"), ("pair", "The bank with the fast weights" if bank else "The pair")):
            md += [f"## {what}, {ARMS.get(arm, arm)}", "",
                   _table(head, [row("as trained", "", m["start"][who])] + [row(str(n + 1), name(r["met"]), r[who]) for n, r in enumerate(rows)]), ""]
        if rows and "gate" in rows[0]:      # a gated bank: what it did each night. Over several seeds a cell is the share of seeds, or a mean
            g = lambda r, k: _cell(r["gate"][k]) if k in r["gate"] else ""
            md += [f"## What the gate did, {ARMS.get(arm, arm)}", "",
                   "Joined: the night's sleeper joined the bank (1) or the day was known to it (0). Right: the day was new, or was not, as the gate said. "
                   "Owner: the member that knew the day best was made on a day of its kind. Rho: the share of the sleeper's gain that the bank lacked.", "",
                   _table(["Night", "Met the day before", "Joined", "Right", "Owner", "Rho", "Members"] + (["Practised"] if "refined" in rows[0]["gate"] else []),
                          [[str(n + 1), name(r["met"]), g(r, "new"), g(r, "right"), g(r, "owner"), g(r, "rho"), g(r, "size")] + ([g(r, "refined")] if "refined" in r["gate"] else [])
                           for n, r in enumerate(rows)]), ""]
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="folder with the trained models of a rung-0 run (looped-3.pt, fast-rls.pt)")
    ap.add_argument("--preset", default="quick", choices=list(PRESETS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="output folder (default runs/rung0-week-<preset>)")
    ap.add_argument("--seed", type=int, default=0, help="the seed the models were trained with: it sets the home flights and the test worlds")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS), help="ways of sleeping to run, out of: " + ", ".join(ARMS))
    ap.add_argument("--order", default=None, help="comma-separated kinds, one per day (default: " + ",".join(get_rung(0).week_kinds) + ")")
    ap.add_argument("--night-steps", type=int, default=None, help="override the steps of every night")
    ap.add_argument("--core", default="looped-3")
    ap.add_argument("--experts", default=None, help="a bank's sleepers kept by an earlier run (its OUT/experts): they are loaded instead of sleeping")
    ap.add_argument("--choose", default="", help="how a bank chooses its speaker, as name=number pairs: watch=10,margin=0.05 for learners.Arbiter; "
                    "rate=0.01,heat=1 for weights by evidence and a weighted mean (learners.Shared; soft=0: the heaviest speaks)")
    args = ap.parse_args()

    rung = get_rung(0)
    cfg = copy.deepcopy(PRESETS[args.preset])
    if args.night_steps is not None:
        cfg["night_steps"] = args.night_steps
    out = args.out or os.path.join("runs", f"rung0-week-{args.preset}")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    def save(m):            # the week so far, for pod/export_week.py --partial: nothing is lost if the run is cut short
        json.dump(m, open(os.path.join(out, "partial.tmp"), "w"))
        os.replace(os.path.join(out, "partial.tmp"), os.path.join(out, "partial.json"))

    log(f"week on {rung.name} | preset {args.preset} | device {args.device} | torch {torch.__version__} | seed {args.seed} | models {args.models}")
    t0 = time.time()
    def keep(name, expert):            # a bank's sleepers, so that the same bank can be asked again without sleeping (--experts)
        os.makedirs(os.path.join(out, "experts"), exist_ok=True)
        torch.save(expert.state_dict(), os.path.join(out, "experts", name + ".pt"))

    choose = {k: float(v) for k, v in (p.split("=") for p in args.choose.split(",") if p)}
    if choose:
        log(f"a bank chooses its speaker with {choose} over {BANK}")
    m = week(cfg, rung, args.device, args.seed, args.models, log, arms=tuple(a for a in args.arms.split(",") if a),
             order=args.order.split(",") if args.order else None, core=args.core, save=save, keep=keep, experts=args.experts, choose=choose)
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"))
    os.remove(os.path.join(out, "partial.json"))
    open(os.path.join(out, "summary.md"), "w").write(summary(m, f"A week on {rung.name}, {args.preset} preset, seed {args.seed}", cfg["note"]))
    log(f"done in {time.time() - t0:.0f}s. Results in {out}/summary.md")


if __name__ == "__main__":
    main()
