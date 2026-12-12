"""The week of a run as a few kilobytes of text, small enough to read out of a pod: mean and spread over the seeds.

    python3 pod/export_week.py runs/rung0-week > rows-rung0-week.txt
    python3 pod/export_week.py runs/rung0-week --partial        # while it runs: the nights every seed has finished; writes no files

It writes the same numbers that summary.md shows, one line per morning, way of sleeping and who is asked:

    # week|rung0|seeds 5|nights 1000 steps|order wind,tether,...|kinds wind,tether,...
    # settled: home.first home.settled, then each kind (mean sd pairs)
    start core 0.5768 0.0039 0.1208 0.0019 ...
    replay 1 core ...
    # first: the first second in each kind (mean sd pairs)
    start core ...

Read out of the pod, the file is kept as results/rung0-week-rows.txt.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ladder.week import aggregate, summary  # noqa: E402


def so_far(folder):
    """Every seed's week as far as it has got, cut to the nights all of them have finished."""
    per = []
    for d in sorted(glob.glob(os.path.join(folder, "seed*", ""))):
        for name in ("metrics.json", "partial.json"):
            if os.path.exists(os.path.join(d, name)):
                per.append(json.load(open(os.path.join(d, name))))
                break
    for arm in list(per[0]["arms"]) if per else []:
        n = min(len(m["arms"].get(arm, [])) for m in per)
        for m in per:
            m["arms"][arm] = m["arms"].get(arm, [])[:n]
    for m in per:
        m["arms"] = {arm: m["arms"][arm] for arm in per[0]["arms"] if m["arms"][arm]}
        m["seconds"] = {}
    return per


def main(folder, partial=False):
    if partial:
        per = so_far(folder)
        if not per:
            return print("# week|nothing yet")
        m = aggregate(per)
    else:
        per = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(folder, "seed*", "metrics.json")))]
        if not per:
            per = [json.load(open(os.path.join(folder, "metrics.json")))]
        m = aggregate(per)
        json.dump(m, open(os.path.join(folder, "metrics_mean_std.json"), "w"))
        open(os.path.join(folder, "summary.md"), "w").write(summary(m, f"A week on {m['rung']}, {len(per)} seeds (mean ± std)"))
    kinds = m["kinds"]
    n = lambda v: f"{v[0]:.4f} {v[1]:.4f}"
    rows = [("start", who, m["start"][who]) for who in ("core", "partner", "pair")]
    for arm, nights in m["arms"].items():
        for i, night in enumerate(nights):
            rows += [(f"{arm} {i + 1}", who, night[who]) for who in ("core", "pair")]
    print(f"# week|{m['rung']}|seeds {len(per)}|nights {m['night_steps']} steps|order {','.join(m['order'])}|kinds {','.join(kinds)}")
    print("# settled: home.first home.settled, then each kind (mean sd pairs)")
    for tag, who, r in rows:
        print(tag, who, n(r["home"]["first"]), n(r["home"]["settled"]), " ".join(n(r[k]["settled"]) for k in kinds))
    print("# first: the first second in each kind (mean sd pairs)")
    for tag, who, r in rows:
        print(tag, who, " ".join(n(r[k]["first"]) for k in kinds))
    gated = {arm: nights for arm, nights in m["arms"].items() if nights and "gate" in nights[0]}
    if gated:       # what a gated bank did each night. The lines start with # so that readers of the blocks above pass over them
        print("#gate: way, night, kind met, then mean sd pairs: joined (1: the sleeper joined the bank), right (1: the day was new, or was not, as the gate said), "
              "owner (1: the member that knew the day was made on a day of its kind), rho, z, members, and where experts practise, refined")
        for arm, nights in gated.items():
            for i, night in enumerate(nights):
                g = night["gate"]
                print("#gate", arm, i + 1, night["met"], " ".join(n(g[k]) for k in ("new", "right", "owner", "rho", "z", "size", "refined") if k in g))


if __name__ == "__main__":
    main(sys.argv[1], partial="--partial" in sys.argv[2:])
