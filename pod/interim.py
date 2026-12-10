"""Test learners of one seed that have just finished training, without waiting for the rest.

    python3 pod/interim.py RUN SEED LEARNERS [FAMILY]      # e.g. rung0-full 0 fast-hebb

It loads the named learners' weights from runs/RUN/seedSEED/models and runs Adapt, Remember,
Extrapolate and Drive on them at the full preset's sizes, the same calls with the same seeds as
ladder/run.py makes at the end of a run. The scores are added to
/workspace/interim/RUN/seedSEED/metrics.json, so each call only tests what is new. The reference
learners are tested on the first call. Sleep, Poke and the trace are left to the run itself.
Nothing under runs/ is written.
"""
import copy
import json
import os
import sys
import time

import torch

W = os.environ.get("WORKDIR", "/workspace")
sys.path.insert(0, os.path.join(W, "LM-Research"))
from ladder import run as RUN  # noqa: E402
from ladder import tests as T  # noqa: E402
from ladder.core import get_rung  # noqa: E402
from ladder.learners import Kalman, OnlineFinetune, Truth, build  # noqa: E402

run, seed, learners = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
family = sys.argv[4] if len(sys.argv) > 4 else "train"
device = os.environ.get("DEVICE", "cuda")
rung = get_rung(int(os.environ.get("RUNG", "0")))
B = RUN.PRESETS[os.environ.get("PRESET", "full")]["eval_streams"]
s = seed * 1000
src = os.path.join(W, "LM-Research", "runs", run, f"seed{seed}", "models")
out = os.path.join(W, "interim", run, f"seed{seed}")
os.makedirs(out, exist_ok=True)
path = os.path.join(out, "metrics.json")
m = json.load(open(path)) if os.path.exists(path) else {"rung": rung.name, "family": family, "adapt": {}, "remember": {}, "extrapolate": {}, "drive": {}}

roster = {}
if "truth" not in m["adapt"]:
    roster["truth"] = Truth(rung).to(device)
    if rung.kf is not None:
        roster["kalman"], roster["kalman+bank"] = Kalman(rung).to(device), Kalman(rung, bank=True).to(device)
for name in learners:
    model = build(name, rung).to(device)
    model.load_state_dict(torch.load(os.path.join(src, name + ".pt"), map_location=device))
    model.eval()
    roster[name] = model
    if name == "mlp":                       # the fine-tuning baseline gets its best step size, as in the run
        scores = {}
        for lr in (0.02, 0.05, 0.1, 0.2, 0.4):
            r = T.test_adapt(OnlineFinetune(model, lr=lr), max(16, B // 2), device, s + 77, rung)
            scores[lr] = r["switch_1s"] + r["switch_settled"]
        m["finetune_lr"] = min(scores, key=lambda k: scores[k] if scores[k] == scores[k] else float("inf"))
        roster["finetune"] = OnlineFinetune(model, lr=m["finetune_lr"]).to(device)
    if name.startswith("fast-") and "nogate" not in name:
        banked = copy.deepcopy(model)
        banked.bank_on = True
        banked.name = name + "+bank"
        roster[name + "+bank"] = banked
    if name == "fast-rls":                  # the control: the same learner with its slow features as they were born
        state = torch.random.get_rng_state()
        torch.manual_seed(seed * 1000 + 11)
        raw = build(name, rung).to(device)
        raw.eval()
        raw.name = "fast-rls-untrained"
        torch.random.set_rng_state(state)
        roster["fast-rls-untrained"] = raw

for key, learner in roster.items():
    t0 = time.time()
    m["adapt"][key] = T.test_adapt(learner, B, device, s, rung)
    m["remember"][key] = T.test_remember(learner, B, device, s, rung)
    m["extrapolate"][key] = T.test_extrapolate(learner, B, device, s, rung)
    m["drive"][key] = T.test_drive(learner, B, device, s, rung)
    print(f"tested {key} ({time.time() - t0:.0f}s)", flush=True)
    RUN.release(device)
if "truth" in roster:
    m["drive"]["pid"] = T.test_drive(roster["truth"], B, device, s, rung, pid=True)
json.dump(m, open(path + ".tmp", "w"))
os.replace(path + ".tmp", path)
