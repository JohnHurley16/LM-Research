"""Turn metrics into a short, plain summary."""
from __future__ import annotations

LABELS = {
    "truth": "Truth (knows the numbers)", "kalman": "Kalman (knows the form)", "kalman+bank": "Kalman + bank",
    "mlp": "No memory (MLP)", "gru": "GRU, frozen", "looped-3": "Looped core, 3 loops", "looped-3-halt": "Looped core, halting",
    "transformer": "Transformer, frozen", "finetune": "MLP fine-tuned online",
    "gru+rls": "GRU + fast correction, when it helps", "transformer+rls": "Transformer + fast correction, when it helps",
    "looped-3+rls": "Looped core + fast correction, when it helps", "looped-3-halt+rls": "Looped core, halting + fast correction, when it helps",
    "gru|fast-rls": "GRU or RLS, the better one lately", "transformer|fast-rls": "Transformer or RLS, the better one lately",
    "looped-3|fast-rls": "Looped core or RLS, the better one lately", "looped-3-halt|fast-rls": "Looped core, halting, or RLS, the better one lately",
    "fast-hebb": "Fast weights, Hebbian", "fast-hebb+bank": "Fast weights, Hebbian + bank",
    "fast-diag": "Fast weights, diagonal rule", "fast-diag+bank": "Fast weights, diagonal rule + bank",
    "fast-rls": "Fast weights, RLS", "fast-rls+bank": "Fast weights, RLS + bank", "fast-rls-untrained": "Fast weights, RLS, untrained features",
    "fast-hebb-nogate": "Fast weights, Hebbian, no gate",
    "fast-rls-sparse": "Fast weights, RLS, sparse blocks", "fast-rls-sparse+bank": "Fast weights, RLS, sparse blocks + bank",
    "fast-rls-ternary": "Fast weights, RLS, ternary blocks", "fast-rls-ternary+bank": "Fast weights, RLS, ternary blocks + bank",
    "pid": "Model-free pilot",
}
FAMILY = {"wind": "Crosswind", "tether": "Tether", "thick": "Thick water", "skew": "Skewed thrust", "couple": "Thrust twists",
          "ice": "Ice", "bouncy": "Bouncy walls", "twist": "Crooked thruster", "eddy": "Eddy", "fade": "Thrust fade"}


def label(k):
    return LABELS.get(k, k)


def _table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def _n(v, dp=2):
    if v is None:
        return "–"
    if isinstance(v, (list, tuple)):          # (mean, std) across seeds
        return f"{v[0]:.{dp}f} ± {v[1]:.{dp}f}"
    return f"{v:.{dp}f}"


def _m(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def summary(metrics: dict, title: str, note: str = "") -> str:
    order = [k for k in LABELS if k in metrics["adapt"]] + [k for k in metrics["adapt"] if k not in LABELS]
    ex = metrics["extrapolate"]
    fams = list(next(iter(ex.values())).keys()) if ex else []
    md = [f"# {title}", ""] + ([note, ""] if note else [])
    md += ["Prediction scores are the gap between predicted and true acceleration (m/s² on rung 0, the same scaled units later). Lower is better, 0 is perfect.", ""]

    md += ["## Adapt", "A switch between two worlds from the training family.", ""]
    md.append(_table(["Learner", "First second after switch", "Settled (3 to 6 s)", "Ticks to get under 0.5"],
                     [[label(k), _n(metrics["adapt"][k]["switch_1s"]), _n(metrics["adapt"][k]["switch_settled"]),
                       _n(metrics["adapt"][k]["ticks_to_half"], 0)] for k in order]))

    if metrics.get("passes"):
        md += ["", "Passes per tick used by the looped cores: " + ", ".join(f"{label(k)} {_n(v)}" for k, v in metrics["passes"].items()) + "."]

    md += ["", "## Remember", "Three worlds in rotation. Each stay (5 s) is longer than the transformer's context (3.2 s).", ""]
    md.append(_table(["Learner", "First visit, first second", "Revisit, first second", "Saving"],
                     [[label(k), _n(metrics["remember"][k]["first_visit_1s"]), _n(metrics["remember"][k]["revisit_1s"]),
                       _n(metrics["remember"][k]["saving"])] for k in order if k in metrics["remember"]]))

    banks = [k for k in order if k in metrics["remember"] and metrics["remember"][k].get("recalls_per_stream") is not None]
    if banks:
        md += ["", "What the banks did in that test, per stream (8 switches, 3 worlds, 6 revisits):", ""]
        md.append(_table(["Learner", "Surprises", "Worlds stored", "Recalls"],
                         [[label(k), _n(metrics["remember"][k].get("surprises_per_stream"), 1), _n(metrics["remember"][k].get("worlds_remembered"), 1),
                           _n(metrics["remember"][k].get("recalls_per_stream"), 1)] for k in banks]))

    md += ["", "## Extrapolate", "Home, then a kind of world never trained on (seconds 5 to 10 of the stay), then home again.", ""]
    md.append(_table(["Learner"] + [FAMILY.get(f, f) for f in fams] + ["Back home, first second"],
                     [[label(k)] + [_n(ex[k][f]["away_late"]) for f in fams] + [_n(sum(_m(ex[k][f]["back_1s"]) for f in fams) / len(fams))]
                      for k in order if k in ex]))

    if metrics.get("sleep"):
        md += ["", "## Sleep", "One day of the unseen kinds is consolidated into the slow weights, with replay of older flights. "
               "Each cell is before → after on the same set of new unseen worlds. The last column checks what sleep cost on the training family.", ""]
        sl = metrics["sleep"]
        cell = lambda k, f: f'{_n(sl[k]["before"][f]["away_late"])} → {_n(sl[k]["extrapolate"][f]["away_late"])}'
        md.append(_table(["Learner"] + [FAMILY.get(f, f) for f in fams] + ["Adapt, first second"],
                         [[label(k)] + [cell(k, f) for f in fams] + [f'{_n(metrics["adapt"][k]["switch_1s"])} → {_n(sl[k]["adapt"]["switch_1s"])}']
                          for k in order if k in sl]))

    md += ["", "## Drive", "The learner's own predictions fly the craft. Miss is the distance from each waypoint on arrival, in metres. "
           "Lost is the share of settled arrivals that missed by more than 3 m.", ""]
    dr = metrics["drive"]
    md.append(_table(["Pilot", "Settled, median", "Settled, mean", "Lost", "First waypoint after a switch", "Unseen kind, settled"],
                     [[label(k), _n(dr[k].get("miss_median")), _n(dr[k]["miss_settled"]), _n(dr[k].get("lost")), _n(dr[k]["miss_after_switch"]),
                       _n(dr[k]["miss_wind_settled"])] for k in [k for k in LABELS if k in dr]]))

    if metrics.get("poke"):
        md += ["", "## Poke", "Adapt with a jittered command: a random jitter against the jitter the learner is least sure about. Scored on a battery of other commands, so it measures what was learned about the world, not about the command taken.", ""]
        pk = metrics["poke"]
        md.append(_table(["Learner", "Random, first second", "Chosen, first second", "Random, settled", "Chosen, settled"],
                         [[label(k), _n(pk[k]["random_1s"]), _n(pk[k]["curious_1s"]), _n(pk[k]["random_settled"]), _n(pk[k]["curious_settled"])] for k in pk]))

    if metrics.get("transfer"):
        for kind, tr in metrics["transfer"].items():
            md += ["", f"## Transfer: {kind}", "Trained in our world, then dropped into a stand-in for reality with no further training.", ""]
            md.append(_table(["Learner", "Cold start, first second", "Settled", "After a switch, first second", "Settled again", "Drive miss, median (m)", "Drive lost"],
                             [[label(k), _n(tr[k]["cold_1s"]), _n(tr[k]["settled"]), _n(tr[k]["switch_1s"]), _n(tr[k]["switch_settled"]),
                               _n(tr[k].get("drive_miss")), _n(tr[k].get("drive_lost"))] for k in tr]))
    md.append("")
    return "\n".join(md)


def aggregate(per_seed: list[dict]) -> dict:
    """Mean and standard deviation of every number across seeds. Curves and lists are averaged."""
    import statistics as st

    def walk(items):
        first = items[0]
        if isinstance(first, dict):
            return {k: walk([it[k] for it in items if k in it]) for k in first}
        if isinstance(first, list):
            return [sum(col) / len(col) for col in zip(*items)]
        vals = [v for v in items if v is not None]
        if not vals:
            return None
        return [sum(vals) / len(vals), st.pstdev(vals) if len(vals) > 1 else 0.0]
    return walk(per_seed)


def main():
    """Merge seeds that were run one at a time (for example side by side on one GPU) into a mean ± std summary.

        python -m ladder.report runs/rung0-full        # reads runs/rung0-full/seed*/metrics.json
    """
    import glob
    import json
    import os
    import sys

    if len(sys.argv) != 2:
        sys.exit("usage: python -m ladder.report <run folder holding seed0/, seed1/, ...>")
    out = sys.argv[1]
    paths = sorted(glob.glob(os.path.join(out, "seed*", "metrics.json")))
    if len(paths) < 2:
        sys.exit(f"need at least two seed*/metrics.json under {out}, found {len(paths)}")
    per_seed = [json.load(open(p)) for p in paths]
    kinds = {(m.get("rung"), m.get("family")) for m in per_seed}
    if len(kinds) != 1:
        sys.exit(f"these seeds are not the same experiment: {sorted(map(str, kinds))}")
    rung, family = kinds.pop()
    agg = aggregate([{k: v for k, v in m.items() if k not in ("train", "sizes", "finetune_lr", "rung", "family")} for m in per_seed])
    json.dump(agg, open(os.path.join(out, "metrics_mean_std.json"), "w"))
    names = ", ".join(os.path.basename(os.path.dirname(p)) for p in paths)
    title = f"{rung}, {len(per_seed)} seeds (mean ± std)" + ("" if family in (None, "train") else f", {family} family")
    open(os.path.join(out, "summary.md"), "w").write(summary(agg, title, f"Merged from {names}."))
    print(f"merged {len(per_seed)} seeds into {os.path.join(out, 'summary.md')}")


if __name__ == "__main__":
    main()
