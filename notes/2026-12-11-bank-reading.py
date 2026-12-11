"""Step 12's rows read by the rules PLAN.md set before the run: does a bank of experts keep home and beat a core trained on everything?

    python3 notes/2026-12-11-bank-reading.py results/rung0-week-rows.txt results/rung0-all-week-rows.txt results/rung0-bank-rows.txt \\
        [results/rung0-all-x2-week-rows.txt results/rung0-all-x3-week-rows.txt]

The first file is Step 10's week (the specialist and RLS as trained), the second Step 11's core trained on everything, the third
the bank's week (ladder.week --arms bank-pure,bank). The last two, when they are in, are single cores with more weights trained
on everything: the size control. Written before the run was in.
"""
import sys

KINDS = ["wind", "tether", "thick", "twist", "eddy", "fade"]
COLS = ["home1", "home"] + KINDS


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
            block[tag] = dict(zip((["home1", "home"] if block is S else []) + KINDS, zip(v[0::2], v[1::2])))
    return S, F


def win(a, b):
    """a beats b by the plan's rule: a lower mean, by more than the two standard deviations added."""
    return a[0] < b[0] and (b[0] - a[0]) > (a[1] + b[1])


def versus(a, b, cols=COLS):
    return [c for c in cols if win(a[c], b[c])], [c for c in cols if win(b[c], a[c])]


def line(name, r, cols=COLS):
    return "  %-46s " % name + "  ".join("%.3f" % r[c][0] for c in cols)


def main(week_path, all_path, bank_path, *wider):
    W, WF = read(week_path)
    A, AF = read(all_path)
    B, BF = read(bank_path)
    spec, rls = W[("start", 0, "core")], W[("start", 0, "partner")]
    joint, joint_pair = A[("start", 0, "core")], A[("start", 0, "pair")]
    print("asked:" + " " * 43 + "home1  home   " + "  ".join("%-5s" % k for k in KINDS))
    for name, r in (("the specialist (Step 2's core)", spec), ("RLS", rls), ("the pair as trained", W[("start", 0, "pair")]),
                    ("trained on everything (Step 11)", joint), ("trained on everything, with RLS", joint_pair)):
        print(line(name, r))
    mark = 1.25 * spec["home"][0]
    for arm in sorted({a for (a, n, w) in B if a != "start"}, key=lambda a: a != "bank-pure"):
        nights = sorted(n for (a, n, w) in B if a == arm and w == "core")
        last = nights[-1]
        alone, whole = B[(arm, last, "core")], B[(arm, last, "pair")]
        print("\nTHE BANK (%s), morning %d" % (arm, last))
        print(line("the bank without RLS", alone)); print(line("the bank with RLS", whole))
        print("  spreads, with RLS: " + "  ".join("%.4f" % whole[c][1] for c in COLS))
        print("  at home settled, with RLS: %.4f (x%.2f of the specialist's %.4f; the mark is %.3f): %s" % (
            whole["home"][0], whole["home"][0] / spec["home"][0], spec["home"][0], mark, "within the mark" if whole["home"][0] <= mark else "NOT within the mark"))
        held = [k for i, k in enumerate(KINDS) if whole[k][0] <= 1.25 * B[(arm, i + 1, "pair")][k][0]]
        print("  kinds within a quarter of the morning after their own night: %d of 6 %s" % (len(held), [k for k in KINDS if k not in held] and "not: %s" % [k for k in KINDS if k not in held] or ""))
        print("  morning after its own night, with RLS: " + "  ".join("%s %.3f" % (k, B[(arm, i + 1, "pair")][k][0]) for i, k in enumerate(KINDS)))
        won, lost = versus(whole, joint_pair)
        kinds_won = [k for k in won if k in KINDS]
        print("  against the core trained on everything with RLS: the bank wins on %s; loses on %s" % (won, lost))
        result = whole["home"][0] <= mark and len(held) == 6 and "home" in won and len(kinds_won) >= 4
        killed = "home" not in won or len(kinds_won) < 3
        print("  READING: " + ("A RESULT: every mark is met" if result else "KILLED" if killed else "IN BETWEEN: not killed, and not every mark is met"))
        won, lost = versus(alone, joint)
        print("  without RLS, against the core trained on everything alone: the bank wins on %s; loses on %s" % (won, lost))
        won, lost = versus(whole, rls)
        print("  with RLS, against RLS alone: wins on %s; loses on %s" % (won, lost))
        f_whole, f_alone = BF[(arm, last, "pair")], BF[(arm, last, "core")]
        print("  first second in each kind: bank with RLS " + "  ".join("%.3f" % f_whole[k][0] for k in KINDS) + " | everything with RLS " + "  ".join(
            "%.3f" % AF[("start", 0, "pair")][k][0] for k in KINDS) + " | RLS " + "  ".join("%.3f" % WF[("start", 0, "partner")][k][0] for k in KINDS))
        won, lost = versus(f_whole, AF[("start", 0, "pair")], KINDS)
        print("  first second, bank with RLS against everything with RLS: wins on %s; loses on %s" % (won, lost))
        won, lost = versus(f_alone, AF[("start", 0, "core")], KINDS)
        print("  first second, bank alone against everything alone: wins on %s; loses on %s" % (won, lost))
        print("  home, morning by morning, with RLS: " + "  ".join("%.3f/%.3f" % (B[(arm, n, "pair")]["home1"][0], B[(arm, n, "pair")]["home"][0]) for n in nights))
        print("  home, morning by morning, without:  " + "  ".join("%.3f/%.3f" % (B[(arm, n, "core")]["home1"][0], B[(arm, n, "core")]["home"][0]) for n in nights))
        for path in wider:
            X, XF = read(path)
            big = X[("start", 0, "core")]
            print("  SIZE CONTROL %s:" % path)
            print(line("    a wider core trained on everything", big))
            won, lost = versus(alone, big)
            more = "home" in won and len([k for k in won if k in KINDS]) >= 4
            print("    the bank without RLS wins on %s; loses on %s -> %s" % (won, lost, "MORE THAN SIZE" if more else "not more than size by the rule"))
            won, lost = versus(big, joint)
            print("    the wider core against Step 11's: wins on %s; loses on %s; at home x%.2f of the specialist" % (won, lost, big["home"][0] / spec["home"][0]))


if __name__ == "__main__":
    main(*sys.argv[1:])
