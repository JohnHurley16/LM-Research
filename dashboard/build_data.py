"""Turn the plan, the run state and the runs' metrics into the dashboard's data files.

    python3 dashboard/build_data.py --out OUT      # writes steps, status, runs, results and pixels (.json) into OUT

Inputs, all in this repo: dashboard/plan.json (the steps), dashboard/state.json (where each step
stands and which runs to show), and the metrics files that state.json names. Each output is
{"rows": [...], "meta": [...]}: the rows the dashboard draws, and how they were made.
Numbers are rounded here to what the page prints: errors to 0.01, shares to whole percent.
Where a run has several seeds, a share is their mean and its SD is the spread between them.
"""
import argparse
import datetime
import json
import math
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ladder.report import FAMILY, LABELS  # noqa: E402

REALITY = {"shim": "the harsh shim", "shim-mild": "the mild shim", "mujoco": "MuJoCo"}
EVENTS = {"teleport": "Teleports across the box", "reverse": "Reverses in mid-air", "float": "Gravity flips",
          "vanish": "Vanishes in plain view", "hidden": "Never comes out from behind the screen"}
WATCHERS = {"latent": "Latent watcher", "pixel": "Pixel watcher"}
# A run of ladder/week.py is shown by who stands where on a chosen morning: [id, label, way of sleeping, morning, who].
WEEK_ASKS = [("home", "home, settled"), ("home1", "home, first second")]        # the first is the test the page opens on


def slug(*parts):
    """A row's key: plain lowercase letters, digits and dashes, the same from one build to the next."""
    return "--".join(re.sub(r"[^a-z0-9]+", "-", str(p).lower()).strip("-") for p in parts)


def group(learner):
    if learner.startswith("week-"):                     # a learner on a chosen morning of a week (see week_tests)
        return {"week-rls": "Fast weights", "week-rest": "Control"}.get(learner, "Combined" if "pair" in learner else "Frozen model")
    if learner in ("truth", "pid") or learner.startswith("kalman"):
        return "Reference"
    if learner == "finetune":
        return "Fine-tuned at run time"
    if learner == "fast-rls-untrained":
        return "Control"
    if "|" in learner or learner.endswith("+rls"):      # two learners side by side, or a frozen model with a fast correction
        return "Combined"
    if learner.startswith("fast-"):
        return "Fast weights"
    return "Frozen model"


def pair(x):
    """A metric is a number (one seed) or [mean, std] (several)."""
    mean, std = (x[0], x[1]) if isinstance(x, (list, tuple)) else (x, None)
    ok = lambda v: v is not None and isinstance(v, (int, float)) and math.isfinite(v)
    return (mean if ok(mean) else None), (std if ok(std) else None)


def tests_of(metrics, unit):
    """Yield (test name, unit, {learner: value}) in the order the page shows them."""
    pick = lambda table, field: {k: v[field] for k, v in table.items() if field in v}
    yield "Adapt: first second after a switch", unit, pick(metrics["adapt"], "switch_1s")
    yield "Adapt: settled", unit, pick(metrics["adapt"], "switch_settled")
    yield "Remember: revisit, first second", unit, pick(metrics["remember"], "revisit_1s")
    families = []
    for per in metrics["extrapolate"].values():
        families += [f for f in per if f not in families]
    for fam in families:
        yield f"Extrapolate: {FAMILY.get(fam, fam).lower()}", unit, {k: v[fam]["away_late"] for k, v in metrics["extrapolate"].items() if fam in v}
    sleep = metrics.get("sleep") or {}
    for fam in families:      # the unseen kinds again, on new worlds, before and after a night of consolidation
        name = FAMILY.get(fam, fam).lower()
        yield f"Sleep: {name}, before", unit, {k: v["before"][fam]["away_late"] for k, v in sleep.items() if fam in v.get("before", {})}
        yield f"Sleep: {name}, after", unit, {k: v["extrapolate"][fam]["away_late"] for k, v in sleep.items() if fam in v.get("extrapolate", {})}
    yield "Sleep: adapt afterwards, first second", unit, {k: v["adapt"]["switch_1s"] for k, v in sleep.items() if "adapt" in v}
    poke = metrics.get("poke") or {}
    yield "Poke: settled, random pokes", unit, pick(poke, "random_settled")
    yield "Poke: settled, curious pokes", unit, pick(poke, "curious_settled")
    yield "Drive: craft lost", "% of craft", pick(metrics["drive"], "lost")
    yield "Drive: median miss", "m", pick(metrics["drive"], "miss_median")
    for kind, table in metrics.get("transfer", {}).items():
        yield f"Transfer to {REALITY.get(kind, kind)}: settled", unit, pick(table, "settled")
        yield f"Transfer to {REALITY.get(kind, kind)}: craft lost", "% of craft", pick(table, "drive_lost")


def week_rows(path):
    """{(way of sleeping, morning, who): {asked: (mean, sd)}} and the kinds, from the settled block of a week's rows (pod/export_week.py)."""
    block, rows, kinds = None, {}, []
    for line in open(os.path.join(ROOT, path)):
        p = line.split()
        if line.startswith("# week|"):
            kinds = line.strip().split("|kinds ")[1].split(",")
        elif line.startswith("#"):
            block = "settled" if line.startswith("# settled") else None
        elif block and p:
            tag = (p[0], 0, p[1]) if p[0] == "start" else (p[0], int(p[1]), p[2])
            v = [float(x) for x in p[(2 if p[0] == "start" else 3):]]
            rows[tag] = dict(zip(["home1", "home"] + kinds, zip(v[0::2], v[1::2])))
    return rows, kinds


def week_tests(path, picks, unit, labels):
    """Tests out of weeks' rows: at home and in each kind, the learners picked, each on its morning.

    A pick is [id, label, way of sleeping, morning, who], with a sixth entry where it is read from another rows file than the run's own."""
    files = {f: week_rows(f) for f in {path} | {p[5] for p in picks if len(p) > 5}}
    kinds = files[path][1]
    for col, name in WEEK_ASKS + [(k, FAMILY.get(k, k).lower()) for k in kinds]:
        table = {}
        for ident, label, arm, morning, who, *where in picks:
            labels[ident] = label
            rows = files[where[0] if where else path][0]
            if (arm, morning, who) in rows:
                table[ident] = list(rows[(arm, morning, who)][col])
        yield f"Week: {name}", unit, table


def build(out):
    plan = json.load(open(os.path.join(ROOT, "dashboard", "plan.json")))
    state = json.load(open(os.path.join(ROOT, "dashboard", "state.json")))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    inputs = ["dashboard/plan.json", "dashboard/state.json"]

    steps = []
    for s in plan["steps"]:
        st = state.get("steps", {}).get(s["id"], {})
        steps.append({"step": s["step"], "id": s["id"], "title": s["title"], "question": s["question"], "reads": s["reads"],
                      "kills": s["kills"], "status": st.get("status", "Not started"), "note": st.get("note", ""),
                      "progress": st.get("progress"), "started": st.get("started"), "finished": st.get("finished"),
                      "hours": st.get("hours"), "verdict": st.get("verdict", "")})
    done = sum(r["status"] == "Done" for r in steps)
    status = [{"headline": state["headline"], "pod": state.get("pod", "None"), "job": state.get("job", "Nothing"),
               "gpu_hours": state.get("gpu_hours", 0), "done": done, "total": len(steps), "updated": now}]

    runs, results = [], []
    order, labels = list(LABELS), dict(LABELS)
    for n, run in enumerate(state.get("runs", [])):
        runs.append({k: run[k] for k in ("run", "label", "kind", "rung", "seeds", "trained", "when", "note")} | {"order": n})
        unit = "m/s²" if run["rung"] == 0 else "scaled m/s²"
        if run.get("week"):          # a week of days and nights: the rows pod/export_week.py wrote, and who to show on which morning
            inputs += [run["week"]] + sorted({p[5] for p in run["picks"] if len(p) > 5})
            tests = list(week_tests(run["week"], run["picks"], unit, labels))
        elif run.get("rows"):        # read out of a pod: a "# test|unit" line, then "learner mean [std]" lines (pod/export_rows.py)
            inputs.append(run["rows"])
            tests = []
            for line in open(os.path.join(ROOT, run["rows"])):
                if line.startswith("# "):
                    test, u = line[2:].strip().split("|")
                    tests.append((test, unit if u == "error" else u, {}))
                elif line.strip():
                    learner, *v = line.split()
                    tests[-1][2][learner] = [float(v[0]), float(v[1])] if len(v) > 1 else float(v[0])
        else:
            inputs.append(run["metrics"])
            tests = list(tests_of(json.load(open(os.path.join(ROOT, run["metrics"]))), unit))
        for t, (test, u, table) in enumerate(tests):
            for learner in sorted(table, key=lambda k: order.index(k) if k in order else len(order)):
                mean, std = pair(table[learner])
                if mean is None:
                    continue
                scale, digits = (100, 0) if u.startswith("%") else (1, 2)
                results.append({"key": slug(run["run"], test, learner), "run": run["run"], "test": test, "test_order": t,
                                "learner": learner, "learner_label": labels.get(learner, learner), "group": group(learner),
                                "mean": round(mean * scale, digits), "std": None if std is None else round(std * scale, digits),
                                "unit": u})

    pixels = []
    if state.get("pixels"):
        px = json.load(open(os.path.join(ROOT, state["pixels"]["file"])))
        inputs.append(state["pixels"]["file"])
        seeds = px["runs"] if "runs" in px else [px]                    # several seeds of one run, or a single run
        for mode in seeds[0]["results"]:
            for n, kind in enumerate(seeds[0]["results"][mode]):
                cells = [r["results"][mode][kind] for r in seeds]
                share = [100 * c["accuracy"] for c in cells]
                pixels.append({"key": slug(mode, kind), "watcher": WATCHERS.get(mode, mode), "event": EVENTS.get(kind, kind), "order": n,
                               "share": round(statistics.mean(share)),
                               "share_sd": round(statistics.pstdev(share)) if len(share) > 1 else None,     # spread between seeds
                               "share_clip": round(statistics.mean(100 * c["accuracy_clip"] for c in cells)),
                               "pairs": cells[0]["pairs"], "seeds": len(seeds), "run": state["pixels"]["label"]})

    for name, rows in (("results", results), ("pixels", pixels)):
        keys = [r["key"] for r in rows]
        assert len(keys) == len(set(keys)), f"{name}: two rows share a key"

    code = open(os.path.abspath(__file__)).read()
    meta = [{"label": "build_data.py", "value": code, "type": "code", "lang": "python"}, {"label": "Inputs", "value": ", ".join(inputs)}]
    os.makedirs(out, exist_ok=True)
    for name, rows in (("steps", steps), ("status", status), ("runs", runs), ("results", results), ("pixels", pixels)):
        with open(os.path.join(out, name + ".json"), "w") as f:
            json.dump({"rows": rows, "meta": meta}, f, ensure_ascii=False, allow_nan=False)
        print(f"{name:<8} {len(rows):>4} rows  {os.path.getsize(os.path.join(out, name + '.json')):>7,} bytes")
    return now


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    build(ap.parse_args().out)
