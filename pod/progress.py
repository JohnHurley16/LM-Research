"""Where the run on this pod stands, as one line of JSON for the dashboard.

    python3 /workspace/progress.py

It reads the files pod/run_step.sh keeps (its status line, the timing, each seed's log) and changes
nothing. It prints {"rows": [...]}: the first row is the run as a whole, then one row per seed.
Progress is work done over work to do, with each learner weighted by what the timing measured
for it on this machine.
"""
import glob
import json
import os
import re
import subprocess
import time

W = os.environ.get("WORKDIR", "/workspace")
L = os.path.join(W, "logs")
OUT = os.path.join(W, "LM-Research", "runs", os.environ.get("RUN_NAME", "rung0-full"))
PRICE = float(os.environ.get("PRICE", "0") or 0)
now = time.time()
iso = lambda t: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def read(path):
    try:
        return open(path).read()
    except OSError:
        return ""


def number(path):
    try:
        return float(read(path).split()[0])
    except (IndexError, ValueError):
        return None


def span(seconds):
    h, m = int(seconds // 3600), int(seconds % 3600 // 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def timing():
    """Milliseconds per step and the number of steps for each learner, as the timing measured them."""
    ms, steps = {}, {}
    for f in glob.glob(os.path.join(L, "bench-*.log")):
        for m in re.finditer(r"^\S+ (\S+)\s+(\d+) ms/step\s+([\d,]+) steps", read(f), re.M):
            ms.setdefault(m.group(1), []).append(float(m.group(2)))
            steps[m.group(1)] = int(m.group(3).replace(",", ""))
    return {k: sum(v) / len(v) for k, v in ms.items()}, steps


def seed_row(path, ms, steps):
    """One seed: what it is doing, and how much of its work is behind it."""
    name = os.path.basename(os.path.dirname(path))
    text = read(path)
    started = re.findall(r"^(?:training|loaded) (\S+)", text, re.M)
    at = {m.group(1): int(m.group(2)) for m in re.finditer(r"^\s+\[(\S+)\] step\s+(\d+)/", text, re.M)}
    tested, slept = len(re.findall(r"^tested ", text, re.M)), len(re.findall(r"^slept ", text, re.M))
    in_sleep = re.findall(r"^\s+\[sleep (\S+)\] step\s+(\d+)/(\d+)", text, re.M)
    training_over = "fine-tune step size" in text or tested > 0
    finished = bool(re.search(r"^done in ", text, re.M))

    sec = {k: ms.get(k, 0) * steps.get(k, 0) / 1000 for k in steps}            # each learner's training, in seconds
    train = sum(sec.values())
    sleepers = [k for k in steps if k != "mlp"]
    sleep_steps = int(in_sleep[-1][2]) if in_sleep else max(steps.values(), default=0) // 10
    sleep = sum(ms.get(k, 0) for k in sleepers) * sleep_steps / 1000
    tests = max(120.0, 0.03 * train)
    total = train + sleep + tests

    done = 0.0
    for k in sec:
        if training_over or (k in started and started.index(k) < len(started) - 1):
            done += sec[k]
        elif k in started:
            done += ms.get(k, 0) * at.get(k, 0) / 1000
    if training_over:
        done += 0.6 * tests * min(1.0, tested / 16)
        done += sum(ms.get(k, 0) for k in sleepers[:slept]) * sleep_steps / 1000
        if in_sleep and slept < len(sleepers):
            done += ms.get(in_sleep[-1][0], 0) * int(in_sleep[-1][1]) / 1000
        done += 0.3 * tests * min(1.0, slept / max(1, len(sleepers)))
    if finished:
        done = total

    if finished:
        state, detail = "finished", "finished"
    elif not started:
        state, detail = "starting", "flying its pool of training flights"
    elif not training_over:
        k = started[-1]
        state, detail = "training", f"training {k}, step {at.get(k, 0):,} of {steps.get(k, 0):,} (learner {len(started)} of {len(steps)})"
    elif in_sleep or slept:
        state, detail = "sleep", f"sleep and its tests, learner {min(slept + 1, len(sleepers))} of {len(sleepers)}"
    else:
        state, detail = "testing", f"testing, {tested} of 16 learners done"
    left = max(0.0, total - done)
    return {"key": name, "kind": "seed", "label": "Seed " + name.replace("seed", ""), "state": state, "detail": detail,
            "progress": round(100 * done / total) if total else 0, "eta": iso(now + left) if left else "", "left": left}


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().split(", ")
        return out[0].replace("NVIDIA ", "").replace("GeForce ", ""), f"{out[1]}% busy, {float(out[2]) / 1024:.1f} of {float(out[3]) / 1024:.0f} GB in use"
    except Exception:
        return "", ""


def main():
    status = read(os.path.join(L, "status")).strip()
    parts = status.split(" ", 2)
    state = parts[1] if len(parts) > 1 else "STARTING"
    said = parts[2] if len(parts) > 2 else "The pod has only just started."
    card, load = gpu()
    started = number(os.path.join(L, "started"))
    hours = (now - started) / 3600 if started else 0.0
    ms, steps = timing()
    seeds = [seed_row(p, ms, steps) for p in sorted(glob.glob(os.path.join(OUT, "seed*", "log.txt")))] if steps else []
    run = {"key": "run", "kind": "run", "label": card or "The pod", "state": state.capitalize(), "detail": said, "progress": None, "eta": "",
           "cost": round(hours * PRICE, 2), "price": PRICE, "hours": round(hours, 2), "gpu": load, "updated": iso(now)}
    if state == "RUNNING" and seeds:
        left = max(s["left"] for s in seeds)
        run["progress"] = round(sum(s["progress"] for s in seeds) / len(seeds))
        run["eta"] = iso(now + left)
        run["detail"] = f"{run['progress']}% done, about {span(left)} left"
    elif state in ("DONE", "STOPPED") and seeds:
        run["progress"] = round(sum(s["progress"] for s in seeds) / len(seeds))
    for s in seeds:
        del s["left"]
        s.update(cost=None, price=None, hours=None, gpu="", updated=run["updated"])
    print(json.dumps({"rows": [run] + seeds}))


try:
    main()
except Exception as e:                                   # the dashboard should always get a row it can show
    print(json.dumps({"rows": [{"key": "run", "kind": "run", "label": "The pod", "state": "Unknown", "detail": f"progress.py failed: {type(e).__name__}: {e}",
                                "progress": None, "eta": "", "cost": None, "price": PRICE, "hours": None, "gpu": "", "updated": iso(now)}]}))
