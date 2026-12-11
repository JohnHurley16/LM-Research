"""Step 11's rows read by the rules PLAN.md set before the run: is there room in a core of this size, and does more sleep get there?

    python3 notes/2026-12-11-ceiling-reading.py results/rung0-week-rows.txt results/rung0-all-week-rows.txt results/rung0-long-rows.txt

The first file is Step 10's week (its marks and its rehearsed week, which the longer sleep repeats), the second the morning
questions asked of the core trained on everything, the third the rehearsed week followed by six nights with nothing new.
Written before the run was in.
"""
import sys

KINDS = ["wind", "tether", "thick", "twist", "eddy", "fade"]


def read(path):
    """{(way of sleeping, morning, who): {asked: (mean, sd)}} from the settled block of a week's rows, and the same from its first-second block."""
    S, F, block = {}, {}, None
    for line in open(path):
        p = line.split()
        if line.startswith("# settled"):
            block = S
        elif line.startswith("# first"):
            block = F
        elif not line.startswith("#") and p:
            tag = (p[0], 0, p[1]) if p[0] == "start" else (p[0], int(p[1]), p[2])
            v = [float(x) for x in p[(2 if p[0] == "start" else 3):]]
            pairs = list(zip(v[0::2], v[1::2]))
            block[tag] = dict(zip((["home1", "home"] if block is S else []) + KINDS, pairs))
    return S, F


def win(a, b):
    """a beats b by the plan's rule: a lower mean, by more than the two standard deviations added."""
    return a[0] < b[0] and (b[0] - a[0]) > (a[1] + b[1])


def main(week_path, all_path, long_path):
    W, _ = read(week_path)
    A, _ = read(all_path)
    L, _ = read(long_path)
    spec, rls = W[("start", 0, "core")], W[("start", 0, "partner")]
    cols = ["home1", "home"] + KINDS
    line = lambda name, r: "  %-34s " % name + "  ".join("%.3f" % r[c][0] for c in cols)
    print("asked:                               home1  home   " + "  ".join("%-5s" % k for k in KINDS))

    # 1. the ceiling
    core = A[("start", 0, "core")]
    print("\nTHE CEILING: a core of the same size trained from the start on home and all six kinds")
    print(line("the specialist (Step 2's core)", spec)); print(line("trained on everything", core)); print(line("RLS", rls))
    print(line("Step 10's core, end of the week", W[("replay", 6, "core")]))
    print("  spreads of the core trained on everything: " + "  ".join("%.4f" % core[c][1] for c in cols))
    mark = 1.25 * spec["home"][0]
    beats = [k for k in KINDS if win(core[k], rls[k])]
    loses = [k for k in KINDS if win(rls[k], core[k])]
    at_home = "ahead of" if win(core["home"], rls["home"]) else ("behind" if win(rls["home"], core["home"]) else "level with")
    print("  at home settled %.4f: x%.2f of the specialist's %.4f (the mark is %.3f); %s RLS (%.4f)" % (core["home"][0], core["home"][0] / spec["home"][0], spec["home"][0], mark, at_home, rls["home"][0]))
    print("  beats RLS on %d of 6: %s; loses to RLS on: %s" % (len(beats), beats, loses))
    room = core["home"][0] <= mark and len(beats) >= 4
    no_room = (not win(core["home"], rls["home"])) or len(beats) < 3
    print("  READING: " + ("THERE IS ROOM" if room else "THERE IS NO ROOM" if no_room else "IN BETWEEN: neither mark is met"))
    print("  against Step 10's core the morning after each kind's own night: " + "  ".join(
        "%s %.3f vs %.3f" % (k, core[k][0], W[("replay", i + 1, "core")][k][0]) for i, k in enumerate(KINDS)))
    if ("start", 0, "pair") in A:
        print(line("the pair with it (and Step 2's RLS)", A[("start", 0, "pair")]))

    # 2. more sleep
    print("\nMORE SLEEP: the rehearsed week, then six nights with nothing new")
    nights = sorted(n for (arm, n, who) in L if arm == "long" and who == "core")
    again = [abs(L[("long", n, who)][c][0] - W[("replay", n, who)][c][0]) for n in range(1, 7) for who in ("core", "pair") for c in cols
             if ("long", n, who) in L]
    if again:
        print("  nights 1 to 6 against Step 10's rehearsed week: largest difference between means %.4f over %d numbers (%d the same to four digits)" % (
            max(again), len(again), sum(d < 5e-5 for d in again)))
    for n in nights:
        print(line("morning %2d, core" % n, L[("long", n, "core")]))
    last = L[("long", nights[-1], "core")]
    marks = {k: 1.25 * W[("replay", i + 1, "core")][k][0] for i, k in enumerate(KINDS)}
    held = [k for k in KINDS if last[k][0] <= marks[k]]
    print("  after night %d: home settled %.4f (the mark is %.3f); kinds within their marks: %d of 6 %s" % (nights[-1], last["home"][0], mark, len(held), held))
    print("  the marks: " + "  ".join("%s %.3f" % (k, marks[k]) for k in KINDS))
    ahead = win(last["home"], rls["home"])
    there = last["home"][0] <= mark and len(held) == 6
    print("  at home it is %s RLS (%.4f +- %.4f against %.4f +- %.4f)" % ("ahead of" if ahead else "not ahead of", *last["home"], *rls["home"]))
    print("  READING: " + ("MORE SLEEP GETS THERE" if there else "MORE SLEEP DOES NOT GET THERE" if not ahead else "IN BETWEEN: ahead of RLS at home again, short of the marks"))
    if len(nights) >= 12:
        six, twelve = L[("long", 6, "core")], L[("long", 12, "core")]
        print("  from morning 6 to morning 12: " + "  ".join("%s %.3f to %.3f" % (c, six[c][0], twelve[c][0]) for c in cols))
        better = [c for c in cols if win(twelve[c], six[c])]
        worse = [c for c in cols if win(six[c], twelve[c])]
        print("  better by the rule after the six nights: %s; worse: %s" % (better, worse))
        last3 = [L[("long", n, "core")]["home"][0] for n in (10, 11, 12)]
        print("  home settled on the last three mornings: " + "  ".join("%.4f" % v for v in last3))
        print("  against the core trained on everything, morning 12: " + "  ".join("%s %.3f vs %.3f" % (c, twelve[c][0], core[c][0]) for c in cols))
    for n in nights:
        if ("long", n, "pair") in L:
            print(line("morning %2d, pair" % n, L[("long", n, "pair")]))


if __name__ == "__main__":
    main(*sys.argv[1:4])
