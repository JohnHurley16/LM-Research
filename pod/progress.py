"""Where the runs on this pod stand, as one line of JSON for the dashboard.

    python3 /workspace/progress.py

It reads the files pod/run_step.sh keeps (its status line, the timing, each seed's log) and changes
nothing. It prints {"rows": [...]}: the first row is the pod as a whole, then one row per seed of
every run under runs/, then the scores so far (pod/interim_loop.py). Time left is worked out from
each seed's own log: how long the learners it has trained really took, and the timing of this
machine for the ones still to come.
"""
import glob
import json
import os
import re
import subprocess
import time

W = os.environ.get("WORKDIR", "/workspace")
L = os.path.join(W, "logs")
RUNS = os.path.join(W, "LM-Research", "runs")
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
    """Seconds per training step for each learner, as the timing run measured them on this machine."""
    ms = {}
    for f in glob.glob(os.path.join(L, "bench-*.log")):
        for m in re.finditer(r"^\S+ (\S+)\s+(\d+) ms/step", read(f), re.M):
            ms.setdefault(m.group(1), []).append(float(m.group(2)) / 1000)
    return {k: sum(v) / len(v) for k, v in ms.items()}


def week_row(path, text, job, name, bench):
    """One seed of a week of days and nights (ladder/week.py): nights done, out of the nights of every way of sleeping."""
    plan = re.search(r"^plan nights:(\d+) steps:(\d+) arms:(\S*) order:(\S*)(?: per:(\S*))?", text, re.M)
    nights, steps = (int(plan.group(1)), int(plan.group(2))) if plan else (6, 1000)
    arms = [a for a in plan.group(3).split(",") if a] if plan else ["replay"]
    per = [int(x) for x in (plan.group(5) or "").split(",") if x] if plan else []          # nights in each way of sleeping
    if len(per) != len(arms):
        per = [nights] * len(arms)
    total = sum(per)
    done = re.findall(r"^\S+ night \d+ \(\w+\)\s+pair .*\((\d+)s\)$", text, re.M)       # the line that ends a night and its morning
    finished = bool(re.search(r"^done in ", text, re.M))
    label = "Seed " + name.replace("seed", "")
    if total == 0:                                           # no nights asked for: only the morning questions, of the learners as they are
        return {"key": f"{job}-{name}", "kind": "seed", "job": job, "label": label, "state": "finished" if finished else "testing",
                "detail": "finished" if finished else "asking the morning questions of the learners as trained",
                "progress": 100 if finished else 50, "eta": "" if finished else iso(now + 60), "left": 0.0 if finished else 60.0}
    per_night = float(done[-1]) / len(done) if done else bench.get("looped-3", 0.3) * steps + 60          # seconds a night and its morning take
    part = 0.0
    tail = text[text.rfind(" pair "):] if done else text
    now_at = re.findall(r"^\s+\[sleep \S+\] step\s+(\d+)/(\d+)", tail, re.M)
    if now_at and not finished:
        part = 0.85 * int(now_at[-1][0]) / max(1, int(now_at[-1][1]))
    n = min(total, len(done) + part)
    left = 0.0 if finished else max(20.0, per_night * (total - n))
    if finished:
        state, detail = "finished", "finished"
    elif not plan or "as trained" not in text:
        state, detail = "starting", "flying the days and testing the learners as trained"
    else:
        i, k = 0, min(total - 1, len(done))
        while k >= per[i]:
            k -= per[i]; i += 1
        state, detail = "sleep", f"night {k + 1} of {per[i]}, way of sleeping {i + 1} of {len(arms)} ({arms[i]})"
    return {"key": f"{job}-{name}", "kind": "seed", "job": job, "label": label, "state": state, "detail": detail,
            "progress": 100 if finished else round(100 * n / total), "eta": iso(now + left) if left else "", "left": left}


def seed_row(path, bench):
    """One seed: what it is doing, how long it has left, and so how far along it is."""
    job, name = path.split(os.sep)[-3], path.split(os.sep)[-2]
    text = read(path)
    if text.startswith("week on "):
        return week_row(path, text, job, name, bench)
    plan = re.search(r"^plan (.*)$", text, re.M)
    steps = {k: int(v) for k, v in (p.split(":") for p in plan.group(1).split())} if plan else {}
    sleep_steps = steps.pop("sleep", 0)
    started = re.findall(r"^(?:training|loaded) (\S+)", text, re.M)
    for k in started:
        steps.setdefault(k, 0)
    last = {}                                             # learner -> (step, seconds) at its latest line
    for m in re.finditer(r"^\s+\[(\S+)\] step\s+(\d+)/\d+ .*\((\d+)s\)", text, re.M):
        last[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    tested, slept = len(re.findall(r"^tested ", text, re.M)), len(re.findall(r"^slept ", text, re.M))
    in_sleep = re.findall(r"^\s+\[sleep (\S+)\] step\s+(\d+)/(\d+)", text, re.M)
    training_over = "fine-tune step size" in text or tested > 0
    finished = bool(re.search(r"^done in ", text, re.M))
    quiet = max(0.0, now - os.path.getmtime(path))        # seconds since the log last grew

    known = [s / i for i, s in last.values() if i > 0]
    typical = sum(known) / len(known) if known else (sum(bench.values()) / len(bench) if bench else 0.3)

    def rate(k):                                          # seconds per step: from its own log, else the timing, else its neighbours
        i, s = last.get(k, (0, 0))
        return s / i if i > 0 else bench.get(k, typical)

    done = left = 0.0
    for k, n in steps.items():
        over = training_over or (k in started and started.index(k) < len(started) - 1)
        if over:
            done += last.get(k, (0, rate(k) * n))[1]
        elif k in started:
            i = min(n, last.get(k, (0, 0))[0] + quiet / max(rate(k), 1e-6))       # the log prints every eighth of the way: fill in since
            done += rate(k) * i
            left += rate(k) * (n - i)
        else:
            left += rate(k) * n
    train = done + left
    sleepers = [k for k in steps if k != "mlp"]
    sleep = sum(rate(k) for k in sleepers) * sleep_steps
    tests = max(120.0, 0.03 * train)
    if finished:
        left = 0.0
    elif not training_over:
        left += sleep + tests
    else:
        slept_work = sum(rate(k) for k in sleepers[:slept]) * sleep_steps
        if in_sleep and slept < len(sleepers):
            slept_work += rate(in_sleep[-1][0]) * int(in_sleep[-1][1])
        gone = 0.6 * tests * min(1.0, tested / 16) + slept_work + 0.3 * tests * min(1.0, slept / max(1, len(sleepers)))
        left = max(30.0, sleep + tests - gone)
        done += gone
    total = done + left

    if finished:
        state, detail = "finished", "finished"
    elif not started:
        state, detail = "starting", "flying its pool of training flights"
    elif not training_over:
        k = started[-1]
        i = int(min(steps[k], last.get(k, (0, 0))[0] + quiet / max(rate(k), 1e-6)))
        state, detail = "training", f"training {k} (learner {len(started)} of {len(steps)}), about step {round(i, -2):,} of {steps[k]:,}"
    elif in_sleep or slept:
        state, detail = "sleep", f"sleep and its tests, learner {min(slept + 1, len(sleepers))} of {len(sleepers)}"
    else:
        state, detail = "testing", f"testing, {tested} learners done"
    return {"key": f"{job}-{name}", "kind": "seed", "job": job, "label": "Seed " + name.replace("seed", ""), "state": state, "detail": detail,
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
    bench = timing()
    seeds = [seed_row(p, bench) for p in sorted(glob.glob(os.path.join(RUNS, "*", "seed*", "log.txt")))]
    run = {"key": "pod", "kind": "pod", "job": "", "label": card or "The pod", "state": state.capitalize(), "detail": said, "progress": None, "eta": "",
           "cost": round(hours * PRICE, 2), "price": PRICE, "hours": round(hours, 2), "gpu": load, "updated": iso(now)}
    busy = [s for s in seeds if s["state"] != "finished"]
    if seeds and state in ("RUNNING", "DONE", "STOPPED"):
        jobs = {s["job"] for s in busy}                  # runs that finished on an earlier day are not part of today's progress
        mine = [s for s in seeds if s["job"] in jobs] or seeds
        run["progress"] = round(sum(s["progress"] for s in mine) / len(mine))
        if busy:
            left = max(s["left"] for s in busy)
            run.update(state="Running", eta=iso(now + left), detail=f"{run['progress']}% done over {len(mine)} seeds, about {span(left)} left")
    note = read(os.path.join(L, "stop-note")).strip()    # when this pod is due to stop, where that was arranged by hand
    if note:
        run["detail"] = run["detail"].rstrip(".") + ". " + note
    for s in seeds:
        del s["left"]
        s.update(cost=None, price=None, hours=None, gpu="", updated=run["updated"])
    scores = []                                          # the scores so far, where pod/interim_loop.py has worked any out
    for f in sorted(glob.glob(os.path.join(L, "interim-*.json"))):
        try:
            scores += json.load(open(f))["rows"]
        except (OSError, ValueError, KeyError):
            pass
    print(json.dumps({"rows": [run] + seeds + scores}))


try:
    main()
except Exception as e:                                   # the dashboard should always get a row it can show
    print(json.dumps({"rows": [{"key": "pod", "kind": "pod", "job": "", "label": "The pod", "state": "Unknown", "detail": f"progress.py failed: {type(e).__name__}: {e}",
                                "progress": None, "eta": "", "cost": None, "price": PRICE, "hours": None, "gpu": "", "updated": iso(now)}]}))
