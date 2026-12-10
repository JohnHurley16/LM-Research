"""Test the learners of one seed that have finished training, without waiting for the rest.

    python3 pod/interim.py RUN SEED LEARNERS [FAMILY]      # e.g. rung0-full 0 mlp,gru,transformer

It copies the finished learners' weights from runs/RUN/seedSEED/models and runs the tests at the
full preset's sizes into /workspace/interim/RUN/seedSEED. Sleep and the trace are left out: they
are slow, and the run itself does them at its end. Nothing under runs/ is written.
"""
import copy
import json
import os
import shutil
import sys

W = os.environ.get("WORKDIR", "/workspace")
sys.path.insert(0, os.path.join(W, "LM-Research"))
from ladder import run as RUN  # noqa: E402
from ladder.core import get_rung  # noqa: E402

run, seed, learners = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
family = sys.argv[4] if len(sys.argv) > 4 else "train"
device = os.environ.get("DEVICE", "cuda")
src = os.path.join(W, "LM-Research", "runs", run, f"seed{seed}", "models")
out = os.path.join(W, "interim", run, f"seed{seed}")
os.makedirs(os.path.join(out, "models"), exist_ok=True)
if os.path.exists(os.path.join(out, "metrics.json")):
    os.remove(os.path.join(out, "metrics.json"))
for k in learners:
    shutil.copy(os.path.join(src, k + ".pt"), os.path.join(out, "models", k + ".pt"))

cfg = copy.deepcopy(RUN.PRESETS[os.environ.get("PRESET", "full")])
cfg["steps"] = {k: cfg["steps"].get(k, 0) for k in learners}        # every one is loaded, none trained
cfg["sleep_steps"] = cfg["replay"] = 0
RUN.T.make_trace = lambda *a, **k: []
logf = open(os.path.join(out, "log.txt"), "a")


def log(msg):
    logf.write(msg + "\n")
    logf.flush()


m, _ = RUN.run_seed(cfg, get_rung(int(os.environ.get("RUNG", "0"))), device, seed, out, log, reuse=True, family=family)
json.dump(m, open(os.path.join(out, "metrics.json"), "w"))
