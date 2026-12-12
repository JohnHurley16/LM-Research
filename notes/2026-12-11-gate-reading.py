"""Step 13's rows read by the rules PLAN.md set before the run: does a bank know which days are new to it?

    python3 notes/2026-12-11-gate-reading.py results/rung0-fortnight-rows.txt [more rows files of the same two weeks]

The rows are those of ladder.week --arms bank-gated,bank-pure,bank-refine over twelve days (pod/export_week.py): the settled
block, the first-second block, and the lines that start with #gate. Several files are read as one (a way of sleeping per
file is fine). Written before the run was in.
"""
import sys

KINDS = ["wind", "tether", "thick", "twist", "eddy", "fade"]
COLS = ["home1", "home"] + KINDS
GATE = ["new", "right", "owner", "rho", "z", "size", "refined"]


def read(paths):
    """settled {(way, night, who): {asked: (mean, sd)}}, first seconds likewise, gate {(way, night): {what: (mean, sd)}}, the kinds met, seeds."""
    S, F, G, met, seeds, block = {}, {}, {}, {}, 1, None
    for path in paths:
        for line in open(path):
            p = line.split()
            if line.startswith("# week|"):
                seeds = int(line.split("|seeds ")[1].split("|")[0])
            elif line.startswith("# settled"):
                block = S
            elif line.startswith("# first"):
                block = F
            elif line.startswith("#gate ") and len(p) > 4:
                v = [float(x) for x in p[4:]]
                G[(p[1], int(p[2]))] = dict(zip(GATE, zip(v[0::2], v[1::2])))
                met[int(p[2])] = p[3]
            elif not line.startswith("#") and p:
                tag = (p[0], 0, p[1]) if p[0] == "start" else (p[0], int(p[1]), p[2])
                v = [float(x) for x in p[(2 if p[0] == "start" else 3):]]
                block[tag] = dict(zip((["home1", "home"] if block is S else []) + KINDS, zip(v[0::2], v[1::2])))
    return S, F, G, met, seeds


def win(a, b):
    """a beats b by the plan's rule: a lower mean, by more than the two standard deviations added."""
    return a[0] < b[0] and (b[0] - a[0]) > (a[1] + b[1])


def line(name, r, cols=COLS):
    return "  %-44s " % name + "  ".join("%.3f" % r[c][0] for c in cols)


def main(*paths):
    S, F, G, met, seeds = read(paths)
    ways = sorted({a for (a, n) in G})
    nights = sorted({n for (a, n) in G})
    print("%d seeds, %d nights. The kinds met: %s" % (seeds, len(nights), " ".join(met[n] for n in nights)))
    first = {n: met[n] not in [met[k] for k in nights if k < n] for n in nights}
    verdicts = {}
    for way in ways:
        print("\nTHE GATE (%s)" % way)
        print("  night  met      new day?  joined  right  owner  rho     z      members" + ("  practised" if "refined" in G[(way, nights[0])] else ""))
        right = owner = known = 0.0
        for n in nights:
            g = G[(way, n)]
            right += g["right"][0] * seeds
            if not first[n]:
                known += seeds
                owner += g["owner"][0] * seeds
            print("  %5d  %-7s  %-8s  %.2f    %.2f   %.2f   %5.2f  %6.1f  %.2f" % (n, met[n], "new" if first[n] else "known", g["new"][0], g["right"][0], g["owner"][0],
                                                                                  g["rho"][0], g["z"][0], g["size"][0]) + ("     %.2f" % g["refined"][0] if "refined" in g else ""))
        total = seeds * len(nights)
        print("  right on %d of %d nights; on the days the bank had met before, the member that knew the day was the expert of its kind on %d of %d" % (
            round(right), total, round(owner), round(known)))
        news = [G[(way, n)]["rho"][0] for n in nights if first[n]]
        olds = [G[(way, n)]["rho"][0] for n in nights if not first[n]]
        if news and olds:
            print("  rho on new days: %.2f to %.2f; on days met before: %.2f to %.2f" % (min(news), max(news), min(olds), max(olds)))
        verdicts[way] = (round(right), total, round(owner), round(known))
    last = nights[-1]
    print("\nTHE LAST MORNING (%d)        asked: home1  home   %s" % (last, "  ".join("%-5s" % k for k in KINDS)))
    for way in sorted({a for (a, n, w) in S if a != "start"}, key=lambda a: (a != "bank-gated", a)):
        for who, what in (("core", "without RLS"), ("pair", "with RLS")):
            if (way, last, who) in S:
                print(line("%s, %s" % (way, what), S[(way, last, who)]))
    if ("bank-gated", last, "pair") in S and ("bank-pure", last, "pair") in S:
        g, p = S[("bank-gated", last, "pair")], S[("bank-pure", last, "pair")]
        ratio = {c: g[c][0] / p[c][0] for c in COLS[1:]}
        print("\n  the gated bank with RLS against the bank that grew every night, settled: " + "  ".join("%s x%.3f" % (c, ratio[c]) for c in COLS[1:]))
        behind5 = [c for c in COLS[1:] if ratio[c] > 1.05]
        behind10 = [c for c in COLS[1:] if ratio[c] > 1.10]
        size = G[("bank-gated", last)]["size"][0]
        print("  members after two weeks: gated %.2f, growing every night %d" % (size, len(nights) + 1))
        r, total, o, k = verdicts["bank-gated"]
        result = r >= total - 3 and o >= k - 3 and not behind5
        killed = (total - r) > 12 or "home" in behind10 or len([c for c in behind10 if c in KINDS]) >= 2
        print("  READING: " + ("A RESULT: the gate is right on %d of %d, the owner on %d of %d, and the gated bank is within 5%% everywhere" % (r, total, o, k) if result
                               else "KILLED" if killed else "IN BETWEEN: not killed, and not every mark is met (behind by more than 5%%: %s)" % behind5))
    if ("bank-refine", last, "pair") in S and ("bank-gated", last, "pair") in S:
        for who, what in (("core", "without RLS"), ("pair", "with RLS")):
            a, b = S[("bank-refine", last, who)], S[("bank-gated", last, who)]
            won = [c for c in COLS if win(a[c], b[c])]
            lost = [c for c in COLS if win(b[c], a[c])]
            print("  PRACTICE, %s: the bank whose experts practised wins on %s; loses on %s; ratios " % (what, won, lost) + "  ".join("%s x%.3f" % (c, a[c][0] / b[c][0]) for c in COLS[1:]))


if __name__ == "__main__":
    main(*sys.argv[1:])
