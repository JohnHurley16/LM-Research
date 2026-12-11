"""Run one rung end to end: train the contenders, run the tests, sleep, write a trace for the viewer.

    python -m ladder.run --rung 0 --preset tiny                       # a smoke test of every stage: the numbers mean nothing
    python -m ladder.run --rung 0 --preset quick                      # minutes on CPU: checks the plumbing
    python -m ladder.run --rung 0 --preset full --device cuda --seeds 5
    python -m ladder.run --rung 1 --preset full --device cuda --seeds 5
    python -m ladder.run --rung 2 --preset full --device cuda --reality shim,mujoco
    python -m ladder.run --rung 0 --preset pieces --device cuda       # the brain-like pieces side by side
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
from .learners import Kalman, OnlineFinetune, Truth, assisted, build, either
from .report import LABELS, aggregate, summary
from .train import make_pool, train

BASE = ["mlp", "gru", "transformer", "fast-hebb", "fast-rls"]
ASSIST = ("gru", "looped")     # frozen models that are also tested in two teams: "+rls" and "|fast-rls" (see learners.assisted, either)
PRESETS = {
    "quick": dict(batch=96, flight=128, eval_streams=96, sleep_steps=200, replay=768,
                  steps={"mlp": 800, "gru": 1500, "transformer": 1000, "fast-hebb": 800, "fast-rls": 500},
                  note="Quick preset: small batches, about a thousand training steps per learner, one seed. It shows the pipeline working. It is not a result."),
    "full": dict(batch=512, flight=128, eval_streams=2048, sleep_steps=2000, replay=4096, pool=131072,
                 steps={k: 20000 for k in BASE + ["looped-3", "fast-diag", "fast-hebb-nogate"]}, note="Full preset."),
    "tiny": dict(batch=16, flight=128, eval_streams=8, sleep_steps=2, replay=32,
                 steps={"mlp": 2, "gru": 2, "transformer": 2, "looped-3-halt": 2, "fast-diag": 2, "fast-rls": 2},
                 note="Tiny preset: a smoke test of the whole pipeline, two training steps per learner. The numbers mean nothing."),
    "pieces": dict(batch=96, flight=128, eval_streams=96, sleep_steps=0, replay=0,
                   steps={"mlp": 800, "gru": 1500, "looped-3": 1500, "looped-3-halt": 1500, "fast-hebb": 800, "fast-diag": 800,
                          "fast-rls": 500, "fast-rls-sparse": 500, "fast-rls-ternary": 500},
                   note="Pieces preset: the looped core, the diagonal local rule and the sparse low-bit blocks beside their plain counterparts, at quick-preset size."),
}


def release(device):
    """Hand cached GPU memory back between learners: seeds run side by side on one card and each keeps what it has touched."""
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()


def run_seed(cfg, rung, device, seed, out, log, reuse=False, finetune_lr=None, family="train", reality=()):
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    log("plan " + " ".join(f"{k}:{v}" for k, v in cfg["steps"].items()) + f" sleep:{cfg['sleep_steps']}")     # pod/progress.py reads this
    torch.manual_seed(seed)
    trained, replay, hist, pool = {}, None, {}, None
    for name, steps in cfg["steps"].items():
        model = build(name, rung).to(device)
        path = os.path.join(out, "models", f"{name}.pt")
        if reuse and os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=device)); model.eval()
            log(f"loaded {name}")
        else:
            if cfg.get("pool") and pool is None:
                t0 = time.time()
                pool = make_pool(rung, cfg["pool"], cfg["batch"], cfg["flight"], device, seed * 1000 + 3, family=family)
                log(f"flew a pool of {pool[0].shape[0]:,} training flights ({time.time() - t0:.0f}s)")
            log(f"training {name} ({sum(p.numel() for p in model.parameters()):,} weights, {steps} steps)")
            hist[name], rp = train(model, steps, cfg["batch"], cfg["flight"], device, seed * 1000 + 7, log=log,
                                   keep_replay=cfg["replay"] if replay is None else 0, family=family, pool=pool)
            torch.save(model.state_dict(), path)
            replay = replay or rp
            release(device)
        trained[name] = model
    if not replay and cfg["replay"]:      # everything was reloaded: draw replay flights afresh from the same generator
        g = make_gen(seed * 1000 + 7, device)
        replay = [tuple(t.cpu() for t in flights(rung, cfg["batch"], cfg["flight"], device, g, family=family)[:2])
                  for _ in range(max(1, cfg["replay"] // cfg["batch"]))]
    if replay:
        replay = (torch.cat([x for x, _ in replay]), torch.cat([y for _, y in replay]))

    B, s = cfg["eval_streams"], seed * 1000
    roster = {"truth": Truth(rung).to(device)}
    if rung.kf is not None:
        roster["kalman"], roster["kalman+bank"] = Kalman(rung).to(device), Kalman(rung, bank=True).to(device)
    for name, model in trained.items():
        roster[name] = model
        if name == "mlp":
            if finetune_lr is None:     # give the fine-tuning baseline its best step size on a separate draw of the Adapt test
                scores = {}
                for lr in (0.02, 0.05, 0.1, 0.2, 0.4):
                    r = T.test_adapt(OnlineFinetune(model, lr=lr), max(16, B // 2), device, s + 77, rung)
                    scores[lr] = r["switch_1s"] + r["switch_settled"]
                finetune_lr = min(scores, key=lambda k: scores[k] if scores[k] == scores[k] else float("inf"))
                log(f"fine-tune step size {finetune_lr} chosen from {({k: round(v, 2) for k, v in scores.items()})}")
            roster["finetune"] = OnlineFinetune(model, lr=finetune_lr).to(device)
        if name.startswith("fast-") and "nogate" not in name:
            banked = copy.deepcopy(model); banked.bank_on = True; banked.name = name + "+bank"
            roster[name + "+bank"] = banked
        if name == "fast-rls":          # control: the same learner with slow features left as they were born.
            rng = torch.random.get_rng_state()      # If training the slow tier matters, the trained one must beat this.
            torch.manual_seed(seed * 1000 + 11)
            raw = build(name, rung).to(device); raw.eval(); raw.name = "fast-rls-untrained"
            torch.random.set_rng_state(rng)
            roster["fast-rls-untrained"] = raw

    teams = {}      # learners made out of trained ones, with nothing more trained: name -> how to build it from a dict of models
    for name in trained:
        if name.split("-")[0] in ASSIST:
            teams[name + "+rls"] = lambda ms, n=name: assisted(ms[n])
            if "fast-rls" in trained:
                teams[name + "|fast-rls"] = lambda ms, n=name: either(ms[n], ms["fast-rls"])
    for key, make in teams.items():
        roster[key] = make(trained).to(device)

    m = {"rung": rung.name, "family": family, "finetune_lr": finetune_lr, "adapt": {}, "remember": {}, "extrapolate": {}, "drive": {},
         "sleep": {}, "poke": {}, "transfer": {}, "passes": {}, "train": hist,
         "sizes": {k: sum(p.numel() for p in v.parameters()) for k, v in trained.items()}}
    for name, model in trained.items():      # how many passes per tick the looped cores use, on fresh training-family flights
        if hasattr(model, "_ponder"):
            with torch.no_grad():
                X, Y, _ = flights(rung, min(B, 64), cfg["flight"], device, make_gen(s + 31, device), family=family)
                model.unroll(X, Y)
            m["passes"][name] = float(model._ponder)
    wake = {}
    for key, learner in roster.items():
        t0 = time.time()
        m["adapt"][key] = T.test_adapt(learner, B, device, s, rung)
        m["remember"][key] = T.test_remember(learner, B, device, s, rung)
        if key in trained and key != "mlp" and cfg["sleep_steps"]:
            m["extrapolate"][key], wake[key] = T.test_extrapolate(learner, B, device, s, rung, keep=True)
        else:
            m["extrapolate"][key] = T.test_extrapolate(learner, B, device, s, rung)
        m["drive"][key] = T.test_drive(learner, B, device, s, rung)
        if key in ("kalman", "fast-rls"):
            m["poke"][key] = T.test_poke(learner, B, device, s, rung)
        ex = m["extrapolate"][key]
        log(f"tested {key:<17} adapt {m['adapt'][key]['switch_1s']:.2f}/{m['adapt'][key]['switch_settled']:.2f}  revisit {m['remember'][key]['revisit_1s']:.2f}  "
            + "  ".join(f"{f} {ex[f]['away_late']:.2f}" for f in ex) + f"  drive {m['drive'][key]['miss_settled']:.2f} m  ({time.time() - t0:.0f}s)")
        release(device)
    m["drive"]["pid"] = T.test_drive(roster["truth"], B, device, s, rung, pid=True)

    # sleep: one day of the unseen kinds, consolidated with replay; then new unseen worlds and a forgetting check
    rested = {}
    for key, log_xy in wake.items():
        slept = T.sleep(trained[key], log_xy, replay, cfg["sleep_steps"], cfg["batch"], device, seed, log=log)
        m["sleep"][key] = {"before": T.test_extrapolate(trained[key], B, device, s + 500, rung),      # same new worlds, unslept
                           "extrapolate": T.test_extrapolate(slept, B, device, s + 500, rung), "adapt": T.test_adapt(slept, B, device, s, rung)}
        b, a = m["sleep"][key]["before"], m["sleep"][key]["extrapolate"]
        log(f"slept  {key:<17} " + "  ".join(f"{f} {b[f]['away_late']:.2f} -> {a[f]['away_late']:.2f}" for f in a)
            + f"  adapt {m['adapt'][key]['switch_1s']:.2f} -> {m['sleep'][key]['adapt']['switch_1s']:.2f}")
        rested[key] = slept
        release(device)
    for key, make in teams.items():      # the same team, each member after its own night
        try:
            both = make(rested).to(device)
        except KeyError:                 # a member did not sleep
            continue
        m["sleep"][key] = {"before": T.test_extrapolate(roster[key], B, device, s + 500, rung),
                           "extrapolate": T.test_extrapolate(both, B, device, s + 500, rung), "adapt": T.test_adapt(both, B, device, s, rung)}
        b, a = m["sleep"][key]["before"], m["sleep"][key]["extrapolate"]
        log(f"rested {key:<17} " + "  ".join(f"{f} {b[f]['away_late']:.2f} -> {a[f]['away_late']:.2f}" for f in a)
            + f"  adapt {m['adapt'][key]['switch_1s']:.2f} -> {m['sleep'][key]['adapt']['switch_1s']:.2f}")
        release(device)
    del rested

    # transfer: the same learners, no further training, in a stand-in for reality
    if reality:
        from .reality import world_fn
        for kind in reality:
            fn, Bt = world_fn(kind, rung), (min(B, 32) if kind == "mujoco" else B)
            m["transfer"][kind] = {k: T.test_transfer(v, Bt, device, s, rung, fn) for k, v in roster.items() if k != "truth"}
            log(f"transfer {kind}: " + "  ".join(f"{k} {v['settled']:.2f}" for k, v in m["transfer"][kind].items()))

    shown = {k: v for k, v in roster.items() if k != "truth"}
    for k, v in shown.items():
        v.label = LABELS.get(k, k)
    return m, T.make_trace(shown, device, s + 9, rung, note=cfg["note"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rung", default="0", help="0 (point craft), 1 (rotation and torque), 2 (contacts)")
    ap.add_argument("--preset", default="quick", choices=list(PRESETS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="output folder (default runs/<rung>-<preset>)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1, help="run this many seeds and report mean ± std")
    ap.add_argument("--reuse", action="store_true", help="load trained models from the output folder if present")
    ap.add_argument("--train-steps", type=int, default=None, help="override the training steps of every learner")
    ap.add_argument("--learners", default=None, help="comma-separated learners to train instead of the preset's")
    ap.add_argument("--family", default="train", help="training family: train, wide (rung 0: adds crosswind and tether), "
                                                      "or all (rung 0: adds the six kinds of the week test)")
    ap.add_argument("--sleep-steps", type=int, default=None, help="override the steps of the sleep test (0: leave it out)")
    ap.add_argument("--reality", default="", help="comma-separated stand-ins for reality to transfer into: shim, mujoco")
    ap.add_argument("--pool", type=int, default=None, help="train from a pool of this many pre-flown flights (0: fly fresh every step)")
    ap.add_argument("--finetune-lr", type=float, default=None, help="fix the online fine-tuning step size (default: best of five)")
    args = ap.parse_args()

    rung = get_rung(args.rung)
    cfg = copy.deepcopy(PRESETS[args.preset])
    if args.learners:
        cfg["steps"] = {k: cfg["steps"].get(k, 1000) for k in args.learners.split(",")}
    if args.train_steps:
        cfg["steps"] = {k: args.train_steps for k in cfg["steps"]}
        cfg["note"] = (f"The {args.preset} preset's sizes with every learner trained for {args.train_steps:,} steps."
                       + ("" if args.train_steps >= 5000 else " It shows the pipeline working. It is not a result."))
    if args.pool is not None:
        cfg["pool"] = args.pool
    if args.sleep_steps is not None:
        cfg["sleep_steps"] = args.sleep_steps
    out = args.out or os.path.join("runs", f"{rung.name}-{args.preset}" + ("" if args.family == "train" else f"-{args.family}"))
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    log(f"{rung.name} | preset {args.preset} | device {args.device} | torch {torch.__version__} | seeds {args.seeds} | family {args.family}")
    per_seed, t0 = [], time.time()
    reality = tuple(k for k in args.reality.split(",") if k)
    for i in range(args.seeds):
        seed = args.seed + i
        sub = out if args.seeds == 1 else os.path.join(out, f"seed{seed}")
        log(f"--- seed {seed} ---")
        m, trace = run_seed(cfg, rung, args.device, seed, sub, log, reuse=args.reuse, finetune_lr=args.finetune_lr,
                            family=args.family, reality=reality)
        json.dump(m, open(os.path.join(sub, "metrics.json"), "w"))
        with open(os.path.join(sub, "trace.json"), "w") as f:      # one record per line, for the viewer
            f.write("[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in trace) + "\n]\n")
        open(os.path.join(sub, "summary.md"), "w").write(summary(m, f"{rung.name}, {args.preset} preset, seed {seed}", cfg["note"]))
        per_seed.append(m)
    if args.seeds > 1:
        agg = aggregate([{k: v for k, v in m.items() if k not in ("train", "sizes", "finetune_lr", "rung", "family")} for m in per_seed])
        json.dump(agg, open(os.path.join(out, "metrics_mean_std.json"), "w"))
        open(os.path.join(out, "summary.md"), "w").write(summary(agg, f"{rung.name}, {args.preset} preset, {args.seeds} seeds (mean ± std)", cfg["note"]))
    log(f"done in {time.time() - t0:.0f}s. Results in {out}/summary.md; load {out}/trace.json in the viewer.")


if __name__ == "__main__":
    main()
