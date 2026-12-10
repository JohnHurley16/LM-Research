"""Score each learner as soon as it has finished training in every seed of a run, while the runs go on.

    nohup python3 pod/interim_loop.py > /workspace/logs/interim.log 2>&1 &

Every two minutes it reads the seeds' logs. When another learner has finished in all seeds of a
run, it tests the finished learners (pod/interim.py, three seeds at a time), merges the seeds and
writes logs/interim-RUN.json: a short table of scores that pod/progress.py passes on to the
dashboard. When a run's own results arrive it writes those in the same form, marked final. It
leaves when every run is done.
"""
import glob
import json
import os
import re
import subprocess
import sys
import time

W = os.environ.get("WORKDIR", "/workspace")
R = os.path.join(W, "LM-Research")
L = os.path.join(W, "logs")
sys.path.insert(0, R)
sys.path.insert(0, os.path.join(R, "dashboard"))
from build_data import group, pair, tests_of  # noqa: E402
from ladder.report import LABELS  # noqa: E402

RUNS = [("rung0-full", "train", "rows.txt"), ("rung0-wide", "wide", "rows-rung0-wide.txt"), ("rung0-pieces-full", "train", "rows-rung0-pieces-full.txt")]
COLUMNS = {"Adapt: settled": "adapt", "Remember: revisit, first second": "revisit", "Extrapolate: crosswind": "wind",
           "Extrapolate: tether": "tether", "Extrapolate: thick water": "thick", "Drive: craft lost": "lost"}
iso = lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
say = lambda *a: print(iso(), *a, flush=True)


def finished(run):
    """The learners that have finished training in every seed of the run, in training order, and the seeds."""
    done, order, seeds = [], [], []
    for f in sorted(glob.glob(os.path.join(R, "runs", run, "seed*", "log.txt"))):
        text = open(f).read()
        plan = re.search(r"^plan (.*)$", text, re.M)
        if plan:
            order = [p.split(":")[0] for p in plan.group(1).split() if not p.startswith("sleep:")]
        started = re.findall(r"^(?:training|loaded) (\S+)", text, re.M)
        done.append(set(started if re.search(r"^tested ", text, re.M) else started[:-1]))
        seeds.append(int(re.search(r"seed(\d+)", f).group(1)))
    common = set.intersection(*done) if done else set()
    return [k for k in order if k in common], seeds


def table(tests, run):
    """The few columns the dashboard's score table shows, a row per learner."""
    rows = {}
    for test, unit, cells in tests:
        col = COLUMNS.get(test)
        if not col:
            continue
        for learner, value in cells.items():
            mean, std = pair(value)
            if mean is None:
                continue
            scale, digits = (100, 0) if unit.startswith("%") else (1, 2)
            r = rows.setdefault(learner, {"key": f"score-{run}-{learner.replace('+', '-')}", "kind": "score", "job": run, "label": LABELS.get(learner, learner),
                                          "group": group(learner), "order": len(rows)})
            r[col] = round(mean * scale, digits)
            r[col + "_sd"] = None if std is None else round(std * scale, digits)
    return list(rows.values())


def publish(run, rows, count, seeds, final):
    info = {"key": f"scoreinfo-{run}", "kind": "scoreinfo", "job": run, "count": count, "seeds": seeds, "final": final, "updated": iso()}
    tmp = os.path.join(L, f"interim-{run}.tmp")
    json.dump({"rows": [info] + rows}, open(tmp, "w"))
    os.replace(tmp, os.path.join(L, f"interim-{run}.json"))


def wave(run, family, learners, seeds):
    say(f"scoring {run}: {', '.join(learners)} over seeds {seeds}")
    out, procs = os.path.join(W, "interim", run), []
    for s in seeds:
        while sum(p.poll() is None for p in procs) >= 3:
            time.sleep(2)
        procs.append(subprocess.Popen([sys.executable, os.path.join(R, "pod", "interim.py"), run, str(s), ",".join(learners), family],
                                      stdout=open(os.path.join(L, f"interim-{run}-seed{s}.out"), "w"), stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()
    paths = sorted(glob.glob(os.path.join(out, "seed*", "metrics.json")))
    if len(paths) >= 2:
        subprocess.run([sys.executable, "-m", "ladder.report", out], cwd=R, capture_output=True)
        metrics = json.load(open(os.path.join(out, "metrics_mean_std.json")))
    elif paths:
        metrics = json.load(open(paths[0]))
    else:
        say(f"no seed of {run} could be scored: see logs/interim-{run}-seed*.out")
        return
    rows = table(tests_of(metrics, "error"), run)
    publish(run, rows, len(learners), len(paths), False)
    say(f"scored {run}: {len(rows)} rows from {len(paths)} seeds")


def final_rows(path):
    tests = []
    for line in open(path):
        if line.startswith("# "):
            test, unit = line[2:].strip().split("|")
            tests.append((test, unit, {}))
        elif line.strip():
            learner, *v = line.split()
            tests[-1][2][learner] = [float(v[0]), float(v[1])] if len(v) > 1 else float(v[0])
    return tests


def main():
    last, closed = {}, set()
    while True:
        for run, family, rows_file in RUNS:
            if run in closed or not os.path.isdir(os.path.join(R, "runs", run)):
                continue
            try:
                path = os.path.join(L, rows_file)
                learners, seeds = finished(run)
                if os.path.exists(path) and os.path.getsize(path) > 0:       # the run's own results are in: show those, and stop
                    publish(run, table(final_rows(path), run), len(learners), len(seeds), True)
                    closed.add(run)
                    say(f"{run} is finished: its own results are in the table now")
                elif learners and learners != last.get(run):
                    wave(run, family, learners, seeds)
                    last[run] = learners
            except Exception as e:                                           # never let one bad pass end the loop
                say(f"{run}: {type(e).__name__}: {e}")
        there = [r for r in RUNS if os.path.isdir(os.path.join(R, "runs", r[0]))]
        if there and len(closed) == len(there):
            break
        time.sleep(120)
    say("every run is finished")


if __name__ == "__main__":
    main()
