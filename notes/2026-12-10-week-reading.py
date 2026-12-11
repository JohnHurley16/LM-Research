"""The week's rows read by the plan's rules (PLAN.md, Step 10): the kill rule, what would have been a result, the pair against RLS.

    python3 notes/2026-12-10-week-reading.py results/rung0-week-rows.txt

The readings in notes/2026-12-10-week-test.md are this script's output.
"""
import sys
path = sys.argv[1]
kinds = ["wind", "tether", "thick", "twist", "eddy", "fade"]
S, F, block = {}, {}, None
for line in open(path):
    p = line.split()
    if line.startswith("# settled"): block = S; continue
    if line.startswith("# first"): block = F; continue
    if line.startswith("#"): continue
    tag = (p[0], 0, p[1]) if p[0] == "start" else (p[0], int(p[1]), p[2])
    v = [float(x) for x in p[(2 if p[0] == "start" else 3):]]
    pairs = list(zip(v[0::2], v[1::2]))
    if block is S: block[tag] = dict(zip(["home1", "home"] + kinds, pairs))
    else: block[tag] = dict(zip(kinds, pairs))
win = lambda a, b: a[0] < b[0] and (b[0] - a[0]) > (a[1] + b[1])      # a beats b by the plan's rule
st, rls, pair0 = S[("start", 0, "core")], S[("start", 0, "partner")], S[("start", 0, "pair")]
end = S[("replay", 6, "core")]
print("KILL RULE, clause 1: core at home after the replay week %.4f±%.4f vs RLS as trained %.4f±%.4f -> RLS wins: %s (gap %.4f, sds %.4f; core is %.1f%% behind)" % (
    *end["home"], *rls["home"], win(rls["home"], end["home"]), end["home"][0] - rls["home"][0], end["home"][1] + rls["home"][1], 100 * (end["home"][0] / rls["home"][0] - 1)))
better = [k for k in kinds if win(end[k], st[k])]
print("KILL RULE, clause 2: better than it started on", len(better), "of 6:", better)
print("RESULT: home within a quarter? %.3f vs %.3f -> x%.2f" % (end["home"][0], st["home"][0], end["home"][0] / st["home"][0]))
for i, k in enumerate(kinds):
    own = S[("replay", i + 1, "core")][k]
    print("   %-6s morning after its night %.3f, end of week %.3f -> x%.2f | RLS %.3f | core beat RLS the morning after: %s, at the end: %s" % (
        k, own[0], end[k][0], end[k][0] / own[0], rls[k][0], win(own, rls[k]), win(end[k], rls[k])))
print("home, first second: start %.3f, end replay %.3f (x%.2f)" % (st["home1"][0], end["home1"][0], end["home1"][0] / st["home1"][0]))
print()
print("END OF WEEK, core alone (home first, home settled, kinds):")
rows = [("as trained", st), ("replay", S[("replay", 6, "core")]), ("home", S[("home", 6, "core")]), ("none", S[("none", 6, "core")]), ("rest", S[("rest", 6, "core")]), ("RLS as trained", rls)]
for name, r in rows:
    print("  %-15s %.3f %.3f  " % (name, r["home1"][0], r["home"][0]) + "  ".join("%.3f" % r[k][0] for k in kinds))
print()
print("HOME SETTLED by morning:")
for arm in ("replay", "home", "none", "rest"):
    print("  %-7s" % arm + "  ".join("%.3f" % S[(arm, n, "core")]["home"][0] for n in range(1, 7)))
print("HOME FIRST SECOND by morning:")
for arm in ("replay", "home", "none", "rest"):
    print("  %-7s" % arm + "  ".join("%.3f" % S[(arm, n, "core")]["home1"][0] for n in range(1, 7)))
print()
print("THE PAIR (replay week) vs RLS, settled: mornings where RLS wins by the rule, per kind:")
for k in kinds:
    lost = [n for n in range(1, 7) if win(rls[k], S[("replay", n, "pair")][k])]
    won = [n for n in range(1, 7) if win(S[("replay", n, "pair")][k], rls[k])]
    worst = max(S[("replay", n, "pair")][k][0] / rls[k][0] for n in range(1, 7))
    print("   %-6s RLS wins on mornings %s, pair wins on %s, pair at worst x%.3f of RLS" % (k, lost, won, worst))
pe = S[("replay", 6, "pair")]
print("pair at the end: home %.3f/%.3f (as trained %.3f/%.3f; RLS %.3f/%.3f); kinds " % (pe["home1"][0], pe["home"][0], pair0["home1"][0], pair0["home"][0], rls["home1"][0], rls["home"][0]) + "  ".join("%.3f" % pe[k][0] for k in kinds))
print("pair home settled by morning (replay):", "  ".join("%.3f" % S[("replay", n, "pair")]["home"][0] for n in range(1, 7)))
print("pair home first by morning (replay):  ", "  ".join("%.3f" % S[("replay", n, "pair")]["home1"][0] for n in range(1, 7)))
print()
print("REST week: home settled wins over as trained at the end:", win(S[("rest", 6, "core")]["home"], st["home"]), "| first second worse by rule:", win(st["home1"], S[("rest", 6, "core")]["home1"]),
      "| kinds worse by rule:", [k for k in kinds if win(st[k], S[("rest", 6, "core")][k])])
print("NONE week: at the end worse than as trained by rule on:", [k for k in kinds if win(st[k], S[("none", 6, "core")][k])], "| better on:", [k for k in kinds if win(S[("none", 6, "core")][k], st[k])])
print("HOME-ONLY week: at the end better than as trained on:", [k for k in kinds if win(S[("home", 6, "core")][k], st[k])], "| vs replay at the end, replay wins on:", [k for k in kinds if win(end[k], S[("home", 6, "core")][k])], "| home: home-only wins:", win(S[("home", 6, "core")]["home"], end["home"]))
print("after two nights (wind, tether), replay: home %.3f/%.3f wind %.3f tether %.3f" % (S[("replay", 2, "core")]["home1"][0], S[("replay", 2, "core")]["home"][0], S[("replay", 2, "core")]["wind"][0], S[("replay", 2, "core")]["tether"][0]))
print("first second in each kind, core: start", "  ".join("%.3f" % F[("start", 0, "core")][k][0] for k in kinds), "| end replay", "  ".join("%.3f" % F[("replay", 6, "core")][k][0] for k in kinds), "| RLS", "  ".join("%.3f" % F[("start", 0, "partner")][k][0] for k in kinds))
print("replay 1 == home 1 (no earlier days yet):", S[("replay", 1, "core")] == S[("home", 1, "core")] and S[("replay", 1, "pair")] == S[("home", 1, "pair")])
