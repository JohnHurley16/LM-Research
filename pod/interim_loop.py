"""Score each learner as soon as it has finished training in every seed of a run, while the runs go on.

    nohup python3 pod/interim_loop.py > /workspace/logs/interim.log 2>&1 &

Every two minutes it reads the seeds' logs. When another learner has finished in all seeds of a
run, it tests that learner in the first three seeds (pod/interim.py), merges them and writes
logs/interim-RUN.json: a short table of scores that pod/progress.py passes on to the dashboard. When a run's own results arrive it writes those in the same form, marked final. It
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
from ladder.report import LABELS, aggregate  # noqa: E402

RUNS = [("rung0-full", "train", "rows.txt"), ("rung0-wide", "wide", "rows-rung0-wide.txt"), ("rung0-pieces-full", "train", "rows-rung0-pieces-full.txt")]
COLUMNS = {"Adapt: settled": "adapt", "Remember: revisit, first second": "revisit", "Extrapolate: crosswind": "wind",
           "Extrapolate: tether": "tether", "Extrapolate: thick water": "thick", "Drive: craft lost": "lost"}
# The scoring shares the pod with the runs, and a pod may only use so many cores: by default one seed
# at a time, and the first three seeds of a run. The run's own results, at its end, cover every seed.
PARALLEL = int(os.environ.get("INTERIM_PARALLEL", "1"))
SEEDS = int(os.environ.get("INTERIM_SEEDS", "3"))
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
    return [k for k in order if k in common], seeds[:SEEDS]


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


def scored(run, seeds):
    """The learners already scored in every seed of the run."""
    sets = []
    for s in seeds:
        try:
            sets.append(set(json.load(open(os.path.join(W, "interim", run, f"seed{s}", "metrics.json")))["adapt"]))
        except (OSError, ValueError, KeyError):
            sets.append(set())
    return set.intersection(*sets) if sets else set()


def wave(run, family, new, count, seeds):
    """Test the learners in `new` in each of the seeds, and publish the table."""
    say(f"scoring {run}: {', '.join(new)} over seeds {seeds}")
    procs = []
    for s in seeds:
        while sum(p.poll() is None for p in procs) >= PARALLEL:
            time.sleep(2)
        procs.append(subprocess.Popen([sys.executable, os.path.join(R, "pod", "interim.py"), run, str(s), ",".join(new), family],
                                      stdout=open(os.path.join(L, f"interim-{run}-seed{s}.out"), "a"), stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()
    per_seed = []
    for s in seeds:
        try:
            per_seed.append(json.load(open(os.path.join(W, "interim", run, f"seed{s}", "metrics.json"))))
        except (OSError, ValueError):
            pass
    whole = set.intersection(*[set(m["adapt"]) for m in per_seed]) if per_seed else set()
    if not whole:
        say(f"no seed of {run} could be scored: see logs/interim-{run}-seed*.out")
        return
    keep = lambda d: {k: v for k, v in d.items() if k in whole or k == "pid"}          # only what every seed has
    trimmed = [{t: keep(m[t]) for t in ("adapt", "remember", "extrapolate", "drive")} for m in per_seed]
    metrics = aggregate(trimmed) if len(trimmed) > 1 else trimmed[0]
    rows = table(tests_of(metrics, "error"), run)
    publish(run, rows, count, len(per_seed), False)
    say(f"scored {run}: {len(rows)} rows from {len(per_seed)} seeds")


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
                else:
                    new = [k for k in learners if k not in scored(run, seeds)]
                    if new and (run, tuple(new)) != last.get(run):
                        last[run] = (run, tuple(new))                       # one try per set of new learners
                        wave(run, family, new, len(learners), seeds)
            except Exception as e:                                           # never let one bad pass end the loop
                say(f"{run}: {type(e).__name__}: {e}")
        there = [r for r in RUNS if os.path.isdir(os.path.join(R, "runs", r[0]))]
        if there and len(closed) == len(there):
            break
        time.sleep(120)
    say("every run is finished")


if __name__ == "__main__":
    main()
