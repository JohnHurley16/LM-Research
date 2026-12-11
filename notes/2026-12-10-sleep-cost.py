"""What a night of sleep costs at home, and why: one night on a run's looped core, eight ways.

    python3 notes/2026-12-10-sleep-cost.py runs/cpu-assist/models        # about ten minutes on two CPU cores

The table in notes/2026-12-10-week-test.md is this script's output on the CPU trial's models. A "day at home" is a night
with nothing new in it: what it costs is the cost of sleeping itself.
"""
import copy, math, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ladder import tests as T
from ladder import week as W
from ladder.core import flights, get_rung, make_gen

MODELS = sys.argv[1] if len(sys.argv) > 1 else "runs/cpu-assist/models"
rung, dev, B, s = get_rung(0), "cpu", 96, 0
torch.manual_seed(0)
core = W.load("looped-3", rung, MODELS, dev)
g = make_gen(7, dev)
rep = [tuple(t.cpu() for t in flights(rung, 96, 128, dev, g)[:2]) for _ in range(8)]
home = (torch.cat([x for x, _ in rep]), torch.cat([y for _, y in rep]))
g2 = make_gen(4242, dev)
pl = [tuple(t.cpu() for t in flights(rung, 96, 128, dev, g2)[:2]) for _ in range(2)]
placebo = (torch.cat([x for x, _ in pl]), torch.cat([y for _, y in pl]))          # a "day" spent at home: as many slices as a day's log
wind = W.day_log(rung, "wind", B, dev, s)
print("sizes: home", tuple(home[0].shape), "placebo", tuple(placebo[0].shape), "wind", tuple(wind[0].shape), flush=True)


def sleep_v(learner, wake, replay, steps, batch, seed, lr, factor=None):
    """A copy of ladder.tests.sleep (half the day's log, half home), with a schedule for the step size."""
    slept = copy.deepcopy(learner); slept.train()
    opt = torch.optim.Adam(slept.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor) if factor else None
    gen = torch.Generator().manual_seed(seed)
    Xw, Yw = wake; half = max(1, batch // 2)
    for i in range(steps):
        iw = torch.randint(len(Xw), (half,), generator=gen)
        ir = torch.randint(len(replay[0]), (half,), generator=gen)
        X, Y = torch.cat([Xw[iw], replay[0][ir]]).to(dev), torch.cat([Yw[iw], replay[1][ir]]).to(dev)
        loss = slept.R.loss(slept.unroll(X, Y), Y, slept.sc)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(slept.parameters(), 1.0)
        opt.step()
        if sched: sched.step()
    slept.eval()
    return slept


def ask(tag, m, t0):
    a = T.test_adapt(m, B, dev, s, rung)
    k = {kind: T.extrapolate_one(m, B, dev, s + 500, rung, kind, rung.week_kinds.index(kind))["away_late"] for kind in ("wind", "tether", "twist")}
    d = math.sqrt(sum(float(((p - q).detach() ** 2).sum()) for p, q in zip(m.parameters(), core.parameters())))
    print(f"{tag:<44} home {a['switch_1s']:.3f}/{a['switch_settled']:.3f}  wind {k['wind']:.3f}  tether {k['tether']:.3f}  twist {k['twist']:.3f}  moved {d:.3f}  ({time.time() - t0:.0f}s)", flush=True)


warmcos = lambda w, n: (lambda i: min(1.0, (i + 1) / w) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, i / n)))))
t0 = time.time()
ask("as trained", core, t0)
quiet = lambda m: None
runs = [
    ("wind, the repo's sleep (5e-4)", lambda: T.sleep(core, wind, home, 200, 96, dev, 0, log=quiet)),
    ("wind, copy of it (must match the line above)", lambda: sleep_v(core, wind, home, 200, 96, 0, 5e-4)),
    ("day at home, 5e-4", lambda: sleep_v(core, placebo, home, 200, 96, 0, 5e-4)),
    ("day at home, 5e-4, 5 steps only", lambda: sleep_v(core, placebo, home, 5, 96, 0, 5e-4)),
    ("day at home, 1e-4", lambda: sleep_v(core, placebo, home, 200, 96, 0, 1e-4)),
    ("wind, 1e-4", lambda: sleep_v(core, wind, home, 200, 96, 0, 1e-4)),
    ("wind, 5e-4, warm 20 then falling", lambda: sleep_v(core, wind, home, 200, 96, 0, 5e-4, warmcos(20, 200))),
    ("wind, 2e-4, warm 20 then falling", lambda: sleep_v(core, wind, home, 200, 96, 0, 2e-4, warmcos(20, 200))),
]
for tag, fn in runs:
    t0 = time.time()
    ask(tag, fn(), t0)
print("END", flush=True)
