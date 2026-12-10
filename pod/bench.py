"""How fast does this machine train each learner of a preset?

    python3 pod/bench.py DEVICE STEPS [RUNG] [PRESET]

Trains every learner of the preset for STEPS steps at the preset's batch size, from a small pool,
and prints milliseconds per step and what the preset's own step count would take. Run one copy
per seed at the same time to see what seeds side by side cost each other.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ladder import run as RUN  # noqa: E402
from ladder.core import get_rung  # noqa: E402
from ladder.learners import build  # noqa: E402
from ladder.train import make_pool, train  # noqa: E402

dev, steps = sys.argv[1], int(sys.argv[2])
rung = get_rung(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
cfg = RUN.PRESETS[sys.argv[4] if len(sys.argv) > 4 else "full"]
cuda = dev.startswith("cuda")
sync = torch.cuda.synchronize if cuda else (lambda: None)
quiet = lambda s: None

t = time.time()
pool = make_pool(rung, 8 * cfg["batch"], cfg["batch"], cfg["flight"], dev, 3)
sync()
print(f"{dev} pool of {pool[0].shape[0]:,} flights: {time.time() - t:.1f}s  (threads {torch.get_num_threads()})", flush=True)
hours = 0.0
for name, full_steps in cfg["steps"].items():
    model = build(name, rung).to(dev)
    train(model, 2, cfg["batch"], cfg["flight"], dev, 7, log=quiet, pool=pool)         # warm up
    sync()
    t = time.time()
    train(model, steps, cfg["batch"], cfg["flight"], dev, 7, log=quiet, pool=pool)
    sync()
    ms = (time.time() - t) / steps * 1000
    hours += ms * full_steps / 3.6e6
    print(f"{dev} {name:<18} {ms:7.0f} ms/step   {full_steps:,} steps = {ms * full_steps / 3.6e6:5.2f} h", flush=True)
    RUN.release(dev)
print(f"{dev} all learners: {hours:.2f} h of training per seed", flush=True)
if cuda:
    print(f"{dev} peak GPU memory in GB, reserved plus half a GB for the driver: {torch.cuda.max_memory_reserved() / 2**30 + 0.5:.2f}", flush=True)
