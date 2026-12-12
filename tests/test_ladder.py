"""Checks for every piece of the ladder. Fast by default.

    python tests/test_ladder.py                    # about a minute on a laptop CPU
    python tests/test_ladder.py --slow             # adds tiny end-to-end runs of every rung
    LADDER_DEVICE=cuda python tests/test_ladder.py # the same checks on a GPU: run this first on a new machine
"""
import copy
import json
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from ladder import tests as T  # noqa: E402
from ladder.core import DT, flights, get_rung, make_gen  # noqa: E402
from ladder.learners import Corrected, Kalman, Learner, OnlineFinetune, SparseBlocks, Truth, assisted, build, either  # noqa: E402

DEV = os.environ.get("LADDER_DEVICE", "cpu")
R0, R1, R2 = get_rung(0), get_rung(1), get_rung(2)
ALL = ("mlp", "gru", "transformer", "looped-3", "looped-3-halt", "fast-hebb", "fast-diag", "fast-rls", "fast-rls-sparse", "fast-rls-ternary")


def test_rung0_is_the_formula():
    w = R0.world(3, DEV, make_gen(0, DEV), R0.named("tether", 3, DEV))
    w.p, w.v = torch.tensor([[1.0, 2.0]] * 3, device=DEV), torch.tensor([[0.5, -1.0]] * 3, device=DEV)
    a, _ = w.step(torch.tensor([[0.3, 0.4]] * 3, device=DEV))
    want = torch.tensor([20 * 0.3 - 0.5 * 0.5 - 0.9 * 1.0, 20 * 0.4 + 0.5 - 9.8 - 0.9 * 2.0], device=DEV)
    assert torch.allclose(a[0], want, atol=1e-4)
    assert torch.allclose(w.v[0], torch.tensor([0.5, -1.0], device=DEV) + DT * want, atol=1e-4)


def test_rung1_is_the_formula():
    P = R1.named("skew", 2, DEV); P[:, 7] = 3.0                      # skewed thruster that also twists the craft
    w = R1.world(2, DEV, make_gen(0, DEV), P)
    w.th, w.w, w.v = torch.full((2,), 0.5, device=DEV), torch.full((2,), 2.0, device=DEV), torch.tensor([[1.0, -2.0]] * 2, device=DEV)
    a = w.accel(torch.tensor([[0.5, -0.25]] * 2, device=DEV))[0]
    c, s = torch.cos(torch.tensor(0.9)), torch.sin(torch.tensor(0.9))
    want = torch.tensor([20 * 0.5 * c - 0.5 * 1.0, 20 * 0.5 * s + 0.5 * 2.0 - 9.8, 14 * -0.25 - 1.0 * 2.0 + 3.0 * 0.5], device=DEV)
    assert torch.allclose(a, want, atol=1e-4)


def test_rung2_contacts_behave():
    from ladder import rung2
    B = 4
    w = R2.world(B, DEV, make_gen(0, DEV), R2.named("earth", B, DEV))
    zero = torch.zeros(B, 2, device=DEV)
    before = (w.p.clone(), w.v.clone())
    a = w.accel(zero)
    assert torch.equal(w.p, before[0]) and torch.equal(w.v, before[1]), "accel() must not move the world"
    assert torch.allclose(a, w.step(zero)[0]), "accel() must be what step() then does"
    for _ in range(200):
        w.step(zero)                                                   # fall and settle
    rest = rung2.FLOOR + rung2.RADIUS - 9.8 / 1000.0                   # weight balanced by the floor spring
    assert torch.allclose(w.p[:, 1], torch.full((B,), rest, device=DEV), atol=5e-3) and w.v.abs().max() < 1e-2
    w.v = torch.tensor([[30.0, 0.0]] * B, device=DEV)                  # throw it at the right wall
    for _ in range(100):
        w.step(zero)
    assert w.p[:, 0].max() < rung2.WALL and torch.isfinite(w.p).all()


def test_online_matches_training_unroll():
    for R in (R0, R1, R2):
        X, Y, _ = flights(R, 4, 64, DEV, make_gen(1, DEV))
        O = R.obs_dim
        for name in ALL:
            m = build(name, R).to(DEV).eval()
            with torch.no_grad():
                st, outs = m.init_state(4, DEV), []
                for t in range(64):
                    outs.append(m.predict(st, X[:, t, :O], X[:, t, O:]))
                    st = m.observe(st, X[:, t, :O], X[:, t, O:], Y[:, t])
                assert torch.allclose(torch.stack(outs, 1), m.unroll(X, Y), atol=2e-3), (R.name, name)


def test_truth_is_exact_on_every_rung():
    for R in (R0, R1, R2):
        g = make_gen(2, DEV)
        assert T.fly(Truth(R), [(R.sample(4, "train", g, DEV), 60)], 4, DEV, 3, R)["err"].max() < 1e-3, R.name


def test_kalman_finds_the_numbers():
    for R, n in ((R0, 4), (R1, 6)):
        P = R.named("earth", 8, DEV)
        out = T.fly(Kalman(R).to(DEV), [(P, 240)], 8, DEV, 3, R)
        assert out["err"][-60:].mean() < 0.3, R.name
        assert (out["state"]["theta"].mean(0) - P[0, :n]).abs().max() < 1.5, R.name


def test_every_learner_sees_the_same_flight():
    for R in (R0, R1, R2):
        P = R.named("earth", 2, DEV)
        a = T.fly(Truth(R), [(P, 50)], 2, DEV, 5, R, keep=True)
        b = T.fly(build("gru", R).to(DEV), [(P, 50)], 2, DEV, 5, R, keep=True)
        assert torch.allclose(a["X"], b["X"]) and torch.allclose(a["Y"], b["Y"]), R.name


def test_rung0_reproduces_the_saved_run():
    """The quick-preset models shipped in sample_run must score exactly what sample_run/metrics.json says."""
    d = os.path.join(ROOT, "sample_run")
    if not os.path.exists(os.path.join(d, "models", "fast-rls.pt")):
        return "skipped (no sample_run/models)"
    old = json.load(open(os.path.join(d, "metrics.json")))
    for name in ("gru", "fast-rls"):
        m = build(name, R0); m.load_state_dict(torch.load(os.path.join(d, "models", name + ".pt"), map_location="cpu")); m.eval()
        banked = copy.deepcopy(m); banked.bank_on = True
        for key, learner in ((name, m), (name + "+bank", banked)):
            if key not in old["adapt"]:
                continue
            a, r = T.test_adapt(learner, 96, "cpu", 0, R0), T.test_remember(learner, 96, "cpu", 0, R0)
            assert abs(a["switch_1s"] - old["adapt"][key]["switch_1s"]) < 1e-4, key
            assert abs(r["revisit_1s"] - old["remember"][key]["revisit_1s"]) < 1e-4, key


def test_bank_recognises_worlds_it_has_seen():
    r = T.test_remember(Kalman(R0, bank=True).to(DEV), 64, DEV, 0, R0)
    plain = T.test_remember(Kalman(R0).to(DEV), 64, DEV, 0, R0)
    assert r["recalls_per_stream"] > 5 and 2.9 < r["worlds_remembered"] < 3.5, r      # six revisits, three worlds
    assert r["revisit_1s"] < plain["revisit_1s"] - 0.05


def test_poking_where_unsure_teaches_more():
    r = T.test_poke(Kalman(R0).to(DEV), 96, DEV, 0, R0)
    assert r["curious_1s"] < r["random_1s"] and r["curious_cold"] < r["random_cold"], r


class _Blank(Learner):
    """Predicts no acceleration at all. Everything is left for a correction to learn."""
    name, trainable = "blank", False

    def predict(self, state, obs, u):
        return torch.zeros(obs.shape[0], self.R.out_dim, device=obs.device)


def test_correction_learns_what_the_core_leaves():
    """On rung 0 without thick water the whole physics is linear in what the readout sees, tether included."""
    out = T.fly(Corrected(_Blank(R0)).to(DEV), [(R0.named("tether", 8, DEV), 300)], 8, DEV, 3, R0)
    assert out["err"][:3].mean() > 3.0 and out["err"][-100:].mean() < 0.35, (out["err"][:3].mean(), out["err"][-100:].mean())


def test_arbiter_lets_the_better_learner_speak():
    P = R0.named("earth", 8, DEV)
    bad, kal = build("gru", R0).to(DEV).eval(), Kalman(R0).to(DEV)             # an untrained GRU speaks first
    solo = T.fly(kal, [(P, 200)], 8, DEV, 3, R0)
    out = T.fly(either(bad, kal).to(DEV), [(P, 200)], 8, DEV, 3, R0)
    assert bool((out["state"]["use"] == 1).all()), "the Kalman filter should have taken over"
    assert abs(out["err"][-60:].mean() - solo["err"][-60:].mean()) < 1e-4
    assert torch.allclose(out["state"]["subs"][1]["theta"], solo["state"]["theta"]), "a member must fly exactly as it would alone"
    both = T.fly(assisted(kal).to(DEV), [(P, 200)], 8, DEV, 3, R0)             # a core that is already right is left alone
    assert both["err"][-60:].mean() < solo["err"][-60:].mean() + 0.03, (both["err"][-60:].mean(), solo["err"][-60:].mean())


def test_teams_run_on_every_rung():
    for R in (R0, R1, R2):
        for name in ("looped-3+rls", "gru|fast-rls"):
            out = T.fly(build(name, R).to(DEV).eval(), [(R.named("earth", 4, DEV), 40)], 4, DEV, 6, R)
            assert torch.isfinite(out["err"]).all(), (R.name, name)


def test_finetune_stays_finite():
    out = T.fly(OnlineFinetune(build("mlp", R0).to(DEV), lr=0.4), [(R0.named("thick", 4, DEV), 80)], 4, DEV, 4, R0)
    assert torch.isfinite(out["err"]).all()


def test_sparse_blocks_are_sparse_and_ternary():
    sb = SparseBlocks(9, 12, blocks=16, width=8, k=2, ternary=True).to(DEV)
    x = torch.randn(32, 9, device=DEV)
    y = sb(x)
    assert y.shape == (32, 12) and sb.last_idx.shape == (32, 2)
    y.sum().backward()
    touched = (sb.W1.grad.abs().sum(dim=(1, 2)) > 0)
    assert set(touched.nonzero().flatten().tolist()) == set(sb.last_idx.unique().tolist()), "only awake blocks may learn"
    q = sb._q(sb.W1.detach())
    s = sb.W1.detach().abs().mean(dim=(-1, -2), keepdim=True)
    assert ((q / s).round() - q / s).abs().max() < 1e-4 and (q / s).abs().max() <= 1 + 1e-4


def test_looped_core_stops_when_it_wants():
    m = build("looped-4-halt", R0).to(DEV)
    X, Y, _ = flights(R0, 8, 32, DEV, make_gen(1, DEV))
    m.unroll(X, Y)
    assert 1.0 <= float(m._ponder) <= 4.0 and float(m.extra_loss()) > 0


def test_evolution_improves_the_rule():
    from ladder.evolve import evolve, fitness
    m = build("fast-hebb", R0).to(DEV)
    X, Y, A = flights(R0, 64, 128, DEV, make_gen(99, DEV))
    before = fitness(m, X, Y, A)
    evolve(m, gens=12, pop=16, batch=32, device=DEV, seed=1, log=lambda s: None)
    assert fitness(m, X, Y, A) > before, "twelve generations should already beat the untuned rule"


def test_training_from_a_pool():
    from ladder.train import make_pool, train
    pool = make_pool(R1, 64, 32, 64, DEV, 0)
    assert pool[0].shape == (64, 64, 9)
    h, _ = train(build("gru", R1).to(DEV), 6, 16, 64, DEV, 1, log=lambda s: None, pool=pool)
    assert h[-1]["loss"] == h[-1]["loss"]


def test_wide_family_adds_the_held_out_kinds():
    P = R0.sample(4000, "wide", make_gen(0, DEV), DEV)
    assert 0.2 < (P[:, 2] != 0).float().mean() < 0.3 and 0.2 < (P[:, 4] != 0).float().mean() < 0.3 and (P[:, 5] == 0).all()


def test_reality_shim_runs_on_every_rung():
    from ladder.reality import world_fn
    for R in (R0, R1, R2):
        r = T.test_transfer(Kalman(R).to(DEV), 8, DEV, 0, R, world_fn("shim-mild", R))
        assert r["settled"] == r["settled"] and "drive_miss" in r, R.name


def test_mujoco_agrees_with_our_free_flight():
    """From the same state and command, one tick of MuJoCo must give nearly our acceleration (it integrates drag inside the tick)."""
    try:
        import mujoco  # noqa: F401
    except ImportError:
        return "skipped (mujoco not installed)"
    from ladder.reality import MujocoWorld
    B, g = 6, make_gen(0, "cpu")
    P = R1.sample(B, "couple", g, "cpu"); P[:, 6] = 0.3; P[:, 1] = P[:, 1].clamp(max=1.0); P[:, 5] = P[:, 5].clamp(max=1.0)
    ours, mj = R1.world(B, "cpu", make_gen(1, "cpu"), P), MujocoWorld(B, "cpu", make_gen(1, "cpu"), P, R1)
    R1.randomize(ours, g)
    diffs = []
    for _ in range(30):
        ours.w = ours.w.clamp(-1, 1)                                   # at high spin the heading turns inside a tick and the two rightly differ
        for i, d in enumerate(mj.datas):                               # put MuJoCo in exactly our state
            d.qpos[:] = (ours.p[i, 0].item(), ours.p[i, 1].item(), ours.th[i].item())
            d.qvel[:] = (ours.v[i, 0].item(), ours.v[i, 1].item(), ours.w[i].item())
        u = torch.rand(B, 2, generator=g) * 2 - 1
        diffs.append((ours.step(u)[0] - mj.step(u)[0]).abs())
    diffs = torch.stack(diffs)
    assert diffs.mean() < 0.3 and diffs.max() < 1.5, (diffs.mean().item(), diffs.max().item())


def test_pixel_world_shows_what_it_should():
    from ladder import pixels as P
    g = make_gen(0, DEV)
    x = torch.tensor([P.HIDE[0], sum(P.HIDE) / 2, P.HIDE[1]], device=DEV)       # behind the screen nothing of the ball shows
    img = P.render(x, torch.full((3,), 12.0, device=DEV), torch.ones(3, device=DEV), True)
    assert torch.cat([img[:, :, :P.BAR[0]], img[:, :, P.BAR[1]:]], -1).max() < 0.05
    for kind in P.KINDS:
        ok, bad, differs = P.twins(kind, 64, 24, g, DEV)
        assert ok.shape == (64, 24, 1, P.S, P.S) and ok.min() >= 0 and ok.max() <= 1.0
        assert differs.float().mean() > 0.9, kind                                # the impossible event shows on screen
        first = ((ok - bad).abs().flatten(2).amax(2) > 0.05).float().argmax(1)
        assert first[differs].min() >= 5, kind                                   # and the twins match until it happens


def test_watchers_learn_to_predict_frames():
    from ladder import pixels as P
    open_clips = P.clip(P.start(64, make_gen(5, DEV), DEV), 24)                  # no screen, so the screen cannot pass for content
    for mode in ("latent", "pixel"):
        torch.manual_seed(0)
        m = P.Watcher(mode).to(DEV)
        h = P.train(m, 60, batch=32, T=16, device=DEV, seed=0, log=lambda s: None)
        assert sum(h[-5:]) < 0.8 * sum(h[:5]), (mode, h[0], h[-1])
        r = P.violation_test(m, pairs=32, device=DEV)
        assert set(r) == set(P.KINDS) and all(0 <= v["accuracy"] <= 1 and 0 <= v["accuracy_clip"] <= 1 for v in r.values())
        err, z = m(P.twins("vanish", 4, 24, make_gen(1, DEV), DEV)[0])
        assert err.shape == (4, 23) and torch.isfinite(err).all(), mode
        assert m.rank(open_clips) > 1.25, (mode, m.rank(open_clips))            # about 1.0 is an encoding collapsed to one number


def test_seeds_run_apart_can_be_merged():
    import shutil
    import subprocess
    import tempfile
    src = os.path.join(ROOT, "sample_run", "metrics.json")
    if not os.path.exists(src):
        return "skipped (no sample_run)"
    d = tempfile.mkdtemp()
    for s in (0, 1):
        os.makedirs(os.path.join(d, f"seed{s}"))
        shutil.copy(src, os.path.join(d, f"seed{s}", "metrics.json"))
    subprocess.run([sys.executable, "-m", "ladder.report", d], cwd=ROOT, check=True, capture_output=True)
    text = open(os.path.join(d, "summary.md")).read()
    assert "2 seeds" in text and "±" in text and "## Remember" in text


def slow_every_rung_runs_end_to_end():
    from ladder import run as RUN
    for R, reality in ((R0, ("shim",)), (R1, ("shim-mild",)), (R2, ())):
        cfg = copy.deepcopy(RUN.PRESETS["tiny"])
        m, trace = RUN.run_seed(cfg, R, DEV, 0, f"/tmp/ladder_tiny_{R.name}", lambda s: None, reality=reality)
        from ladder.report import aggregate, summary
        assert "## Drive" in summary(m, "tiny") and len(trace) == 1 + 120 * len(R.tour), R.name
        summary(aggregate([{k: v for k, v in m.items() if k not in ("train", "sizes", "finetune_lr", "rung", "family")}] * 2), "agg")


def test_week_kinds_are_the_formula():
    import math
    P = torch.tensor([[20.0, 0.5, 0.0, -9.8, 0.0, 0.0, 0.5, 1.2, 0.4]] * 2, device=DEV)      # crooked by 0.5 rad, in an eddy, with thrust fade
    w = R0.world(2, DEV, make_gen(0, DEV), P)
    w.p, w.v = torch.tensor([[1.0, 2.0]] * 2, device=DEV), torch.tensor([[0.5, -1.0]] * 2, device=DEV)
    a = w.accel(torch.tensor([[0.3, 0.4]] * 2, device=DEV))[0]
    c, s, k, e = math.cos(0.5), math.sin(0.5), 20 * (1 - 0.4 * 0.5), 1.2 / (1 + 5 / 36)
    want = torch.tensor([k * (0.3 * c - 0.4 * s) - 0.25 - 2.0 * e, k * (0.3 * s + 0.4 * c) + 0.5 - 9.8 + 1.0 * e], device=DEV)
    assert torch.allclose(a, want, atol=1e-4), (a, want)
    plain = R0.world(2, DEV, make_gen(0, DEV), torch.cat([P[:, :6], torch.zeros(2, 3, device=DEV)], dim=-1))      # no twist, eddy or fade:
    old = R0.world(2, DEV, make_gen(0, DEV), P[:, :6])                                                            # the older formula
    plain.p, plain.v, old.p, old.v = w.p, w.v, w.p, w.v
    u = torch.tensor([[0.3, 0.4]] * 2, device=DEV)
    assert torch.allclose(plain.accel(u), old.accel(u), atol=1e-5)


def test_week_kinds_leave_the_older_worlds_alone():
    """The earlier results were measured on worlds drawn by this code. Adding kinds must not move them, nor what is drawn next."""
    gold = {"train": 782.2819164991379, "wind": 876.1388057470322, "tether": 838.8422901034355, "thick": 736.445644646883, "wide": 820.337740778923}
    after = {}
    for fam in list(gold) + ["twist", "eddy", "fade"]:
        g = make_gen(123, "cpu")
        p = R0.sample(64, fam, g, "cpu")
        after[fam] = torch.rand(3, generator=g)
        if fam in gold:
            assert tuple(p.shape) == (64, 6) and abs(p.double().sum().item() - gold[fam]) < 1e-3, fam
        else:
            assert tuple(p.shape) == (64, 9) and (p[:, 6:] != 0).sum(-1).eq(1).all(), fam      # one new hidden number each
            assert p[:, 0].max() < 25 and torch.equal(after[fam], after["train"]), fam
    r = T.test_extrapolate(Kalman(R0), 32, "cpu", 5000, R0)
    got = [round(r[k][f], 4) for k in ("wind", "tether", "thick") for f in ("away_1s", "away_late", "back_1s")]
    assert got == [0.9676, 0.0945, 1.1195, 1.2853, 0.5032, 1.0695, 1.2581, 0.5308, 2.0466], got


def test_week_kinds_are_new_and_flyable():
    B, note = 64, []
    for i, kind in enumerate(R0.week_kinds):
        g = make_gen(40 + i, DEV)
        phases = [(R0.sample(B, "train", g, DEV), 100), (R0.sample(B, kind, g, DEV), 300)]
        out = T.fly(Truth(R0), phases, B, DEV, 5 + i, R0)
        assert out["err"].max() < 1e-3, kind                    # the truth reads the world's own formula
        assert out["track"].max() < 60, kind                    # the pilot who knows nothing keeps the craft in hand
        e = T.fly(Kalman(R0), phases, B, DEV, 5 + i, R0)["err"]
        home, away = e[60:100].mean().item(), e[200:400].mean().item()
        note.append(f"{kind} {away:.2f}")
        assert kind == "wind" or away > 2.5 * home, (kind, home, away)      # a filter that knows the form of home must not fit a new kind (a crosswind it can)
    return "Kalman, settled: " + ", ".join(note)


def test_all_family_holds_home_and_the_six_kinds():
    """The family of a core that is to meet nothing new in the week: half ordinary worlds, a twelfth each of the six kinds."""
    from ladder.train import train
    B = 6000
    p = R0.sample(B, "all", make_gen(77, "cpu"), "cpu")
    assert tuple(p.shape) == (B, 9)
    marks = torch.stack([p[:, 2] != 0, p[:, 4] != 0, p[:, 5] != 0, p[:, 6] != 0, p[:, 7] != 0, p[:, 8] != 0], dim=-1)      # wind, tether, thick, twist, eddy, fade
    assert marks.sum(-1).max() == 1                                  # a world is of one kind at most
    assert abs((marks.sum(-1) == 0).float().mean().item() - 0.5) < 0.03
    assert all(abs(marks[:, i].float().mean().item() - 1 / 12) < 0.02 for i in range(6))
    inside = lambda col, i, lo, hi: bool(((p[:, col].abs() >= lo - 1e-6) & (p[:, col].abs() <= hi + 1e-6))[marks[:, i]].all())
    assert inside(2, 0, 3.0, 6.0) and inside(4, 1, 0.5, 1.2) and inside(5, 2, 0.3, 0.8) and inside(6, 3, 0.26, 0.61) \
        and inside(7, 4, 0.8, 1.6) and inside(8, 5, 0.3, 0.55)       # each kind in the ranges of its own family
    g = make_gen(41, DEV)
    out = T.fly(Truth(R0), [(R0.sample(64, "train", g, DEV), 100), (R0.sample(64, "all", g, DEV), 300)], 64, DEV, 9, R0)
    assert out["err"].max() < 1e-3 and out["track"].max() < 60       # the truth reads it, and the pilot who knows nothing flies it
    model = build("gru", R0).to(DEV)
    hist, _ = train(model, 2, 8, 32, DEV, 0, log=lambda s: None, family="all")      # and a learner trains on it
    assert hist[-1]["loss"] == hist[-1]["loss"]


def test_wider_cores_and_many_side_by_side():
    """looped-3-x2 is the looped core with twice the units; and any number of learners can stand side by side."""
    from ladder.learners import Arbiter
    narrow, wide = build("looped-3", R0), build("looped-3-x2", R0)
    size = lambda m: sum(p.numel() for p in m.parameters())
    assert (narrow.name, narrow.hidden, wide.name, wide.hidden) == ("looped-3", 96, "looped-3-x2", 192) and 3 < size(wide) / size(narrow) < 4
    assert build("looped-3-halt", R0).name == "looped-3-halt" and build("looped-3-x3", R0).hidden == 288
    torch.manual_seed(0)
    X, Y = torch.randn(4, 12, R0.in_dim), torch.randn(4, 12, R0.out_dim)
    assert tuple(wide.unroll(X, Y).shape) == (4, 12, R0.out_dim)
    members = [build("looped-3", R0), build("looped-3", R0), build("looped-3-x2", R0), build("fast-rls", R0)]
    for m in members:
        m.eval()
    g = make_gen(5, DEV)
    out = T.fly(Arbiter(members, margin=0.0), [(R0.sample(8, "train", g, DEV), 60)], 8, DEV, 3, R0)
    alone = [T.fly(m, [(R0.sample(8, "train", make_gen(5, DEV), DEV), 60)], 8, DEV, 3, R0)["err"].mean() for m in members]
    assert out["err"].mean() == out["err"].mean() and out["err"].mean() < 1.5 * min(alone)      # four untrained learners: no worse than the best by much


def test_weights_by_evidence():
    """Shared: learners side by side, heard by weight. The weights are a distribution, nobody's falls below the share, and the right learner carries them."""
    from ladder.learners import Shared
    torch.manual_seed(0)
    members = [build("looped-3", R0), Kalman(R0), build("gru", R0)]            # a filter that knows the physics between two untrained learners
    for m in members:
        m.eval()
    world = R0.sample(8, "train", make_gen(5, DEV), DEV)
    alone = [T.fly(m, [(world, 80)], 8, DEV, 3, R0)["err"][40:].mean() for m in members]
    assert alone[1] < min(alone[0], alone[2])
    for soft in (True, False):
        both = Shared(members, soft=soft)
        out = T.fly(both, [(world, 80)], 8, DEV, 3, R0)
        w = out["state"]["lw"].exp()
        assert torch.allclose(w.sum(-1), torch.ones(8), atol=1e-5) and float(w.min()) >= both.rate / 3 - 1e-7
        assert float(w[:, 1].mean()) > 0.9, w                                   # the filter carries the weight
        assert out["err"][40:].mean() < 1.1 * alone[1], (soft, out["err"][40:].mean(), alone)
    assert Shared(members).name == "looped-3|kalman|gru" and Shared(members, name="bank").name == "bank"


def test_gate_tells_a_known_day_from_a_new_one():
    """week.gate: on flights held back from sleep, how much of what a night's sleeper gained did the bank already have?"""
    from ladder import week as W
    torch.manual_seed(0)
    core, quiet = build("looped-3", R0).to(DEV), (lambda s: None)
    core.eval()
    day = lambda kind, seed, B=16: W.day_log(R0, kind, B, DEV, seed)
    first = T.sleep(core, day("twist", 0), None, 40, 16, DEV, 1, log=quiet)       # an untrained core learns a great deal in forty steps
    v = W.gate([core], first, day("twist", 77), DEV)
    assert v["best"] == 0 and v["worth"] > 0 and v["rho"] == 1.0 and v["z"] > W.GATE["z"], v        # a bank of one: all the sleeper gained, the bank lacked
    again = T.sleep(core, day("twist", 10000), None, 40, 16, DEV, 2, log=quiet)   # the kind again, another day: the bank has its expert
    v = W.gate([core, first], again, day("twist", 10077), DEV)
    assert v["best"] == 1 and abs(v["rho"]) < 0.5 * W.GATE["rho"] * 10 and v["rho"] < 0.5, v
    same = W.gate([core, first], first, day("twist", 77), DEV)                   # asked about itself, the bank lacks nothing
    assert same["best"] == 1 and same["lacks"] == 0.0 and same["rho"] == 0.0 and same["z"] < 0       # better on no stream at all
    assert W._plain(torch.ones(100)) == 10.0 and W._plain(-torch.ones(100)) == -10.0 and W._plain(torch.tensor([1.0, -1.0, 2.0, -5e9])) == 0.0
    assert W.gate([core], core, day("twist", 77), DEV)["rho"] == 0.0             # a sleeper that gained nothing is worth nothing


def slow_gated_bank_runs_end_to_end():
    """A bank that grows only when a day is new to it, one whose experts practise, and the bank that grows every night, in one run."""
    from ladder import week as W
    folder = "/tmp/ladder_week_models"
    os.makedirs(folder, exist_ok=True)
    torch.manual_seed(0)
    for name in ("looped-3", "fast-rls"):
        torch.save(build(name, R0).state_dict(), os.path.join(folder, f"{name}.pt"))
    cfg = dict(W.PRESETS["tiny"], eval_streams=4, night_steps=12, probe=32)      # 64 probe flights: with 16 no count of streams is four deviations above half
    slept, real, kept, lines = [], W.T.sleep, {}, []
    W.T.sleep = lambda learner, *a, **k: (slept.append(id(learner)), real(learner, *a, **k))[1]
    try:
        m = W.week(cfg, R0, DEV, 0, folder, lines.append, arms=("bank-gated", "bank-refine", "bank-pure"), order=("twist", "wind", "twist"),
                   keep=lambda name, expert: kept.setdefault(name, expert))
    finally:
        W.T.sleep = real
    g, r, p = (m["arms"][a] for a in ("bank-gated", "bank-refine", "bank-pure"))
    assert [x["met"] for x in g] == ["twist", "wind", "twist"] and all("gate" in x for x in g + r) and not any("gate" in x for x in p)
    assert g[0]["gate"]["new"] == 1.0 and g[0]["gate"]["rho"] == 1.0 and g[0]["gate"]["size"] == 2.0       # the first night's sleeper always joins: a bank of one lacks all of it
    for x in g + r:
        assert set(x["gate"]) >= {"new", "right", "owner", "rho", "z", "size"} and x["gate"]["size"] <= 4.0
    assert all("refined" in x["gate"] for x in r) and not any("refined" in x["gate"] for x in g)
    joined = sum(x["gate"]["new"] for x in g)
    assert g[-1]["gate"]["size"] == 1.0 + joined
    core0 = slept[0]
    practice = len(slept) - 3                                                # three nights, slept once for all three ways; the rest is practice
    assert slept[:3] == [core0] * 3                                          # the three nights' sleepers all start from the core as trained
    assert practice == len([l for l in lines if "slept on the day" in l]) and all(i != core0 for i in slept[3:])      # practice never starts from the core as trained
    assert sorted(k for k in kept if "refined" not in k) == ["bank-gated-1-twist", "bank-gated-2-wind", "bank-gated-3-twist"]
    assert p[0]["core"] == g[0]["core"] and len(p) == 3                      # the first morning's bank is the same in all three
    if joined == 3.0:                                                        # a gate that let every sleeper in has grown the bank that grows every night
        assert [x["core"] for x in p] == [x["core"] for x in g]
    assert sum(1 for l in lines if "answers are repeated" in l) >= 2         # the same bank is asked once
    md = W.summary(W.aggregate([m, m]), "two weeks")
    assert "What the gate did" in md and "| Joined |" in md and "Practised" in md
    json.dumps(m)


def test_sleep_can_rehearse_earlier_days_or_nothing():
    model, g, quiet = build("gru", R0).to(DEV), make_gen(3, DEV), (lambda s: None)
    home, wind, twist = (tuple(t.cpu() for t in flights(R0, 16, 64, DEV, g, family=f)[:2]) for f in ("train", "wind", "twist"))
    flat = lambda m: torch.cat([p.detach().flatten().cpu() for p in m.parameters()])
    a = T.sleep(model, twist, home, 3, 8, DEV, 0, log=quiet)
    again = T.sleep(model, twist, home, 3, 8, DEV, 0, log=quiet)
    b = T.sleep(model, twist, home, 3, 8, DEV, 0, log=quiet, older=wind)
    c = T.sleep(model, twist, None, 3, 8, DEV, 0, log=quiet)
    assert torch.allclose(flat(a), flat(again), atol=1e-6)
    assert not torch.equal(flat(a), flat(model)) and not torch.equal(flat(a), flat(b)) and not torch.equal(flat(a), flat(c))


def test_week_tables():
    from ladder import week as W
    one = lambda v: {"home": {"first": v, "settled": v / 2}} | {k: {"first": v, "settled": v + i, "back": v} for i, k in enumerate(R0.week_kinds)}
    m = {"rung": "rung0", "order": ["twist", "wind"], "kinds": list(R0.week_kinds), "night_steps": 2, "core": "looped-3", "partner": "fast-rls",
         "start": {w: one(1.0) for w in ("core", "partner", "pair")}, "seconds": {"night": 1.0, "morning": 2.0},
         "arms": {"replay": [{"met": "twist", "core": one(2.0), "pair": one(3.0)}, {"met": "wind", "core": one(4.0), "pair": one(5.0)}]}}
    other = json.loads(json.dumps(m)); other["arms"]["replay"][1]["core"]["wind"]["settled"] = 6.0
    agg = W.aggregate([m, other])
    assert agg["arms"]["replay"][1]["core"]["wind"]["settled"] == [5.0, 1.0] and agg["arms"]["replay"][1]["met"] == "wind" and agg["order"] == ["twist", "wind"]
    for metrics in (m, agg):
        md = W.summary(metrics, "t")
        assert "## The pair, sleeping with home and earlier days rehearsed" in md and "| 2 | Crosswind |" in md and "Crooked thruster" in md


def slow_week_runs_end_to_end():
    from ladder import week as W
    folder = "/tmp/ladder_week_models"
    os.makedirs(folder, exist_ok=True)
    torch.manual_seed(0)
    for name in ("looped-3", "fast-rls"):
        torch.save(build(name, R0).state_dict(), os.path.join(folder, f"{name}.pt"))
    cfg = dict(W.PRESETS["tiny"], eval_streams=4)
    seen = []                                                              # what is saved as the week goes: the arms and nights so far
    m = W.week(cfg, R0, DEV, 0, folder, lambda s: None, arms=("replay", "none", "rest"), order=("twist", "wind"),
               save=lambda x: seen.append({a: len(r) for a, r in x["arms"].items()}))
    assert seen == [{}, {"replay": 1}, {"replay": 2}, {"replay": 2, "none": 1}, {"replay": 2, "none": 2},
                    {"replay": 2, "none": 2, "rest": 1}, {"replay": 2, "none": 2, "rest": 2}], seen
    assert [r["met"] for r in m["arms"]["replay"]] == ["twist", "wind"] and set(m["start"]) == {"core", "partner", "pair"}
    assert [r["met"] for r in m["arms"]["rest"]] == ["home", "home"]       # the control week meets nothing new
    vals = [m["arms"][a][n][w][k]["settled"] for a in m["arms"] for n in range(2) for w in ("core", "pair") for k in ["home"] + list(R0.week_kinds)]
    assert all(v == v and v < 100 for v in vals)
    assert m["arms"]["replay"][0]["core"] != m["start"]["core"]            # a night changes the core
    md = W.summary(W.aggregate([m, m]), "week")
    assert "| 2 | Crosswind |" in md and "| 1 | At home, nothing new |" in md

    # the longer sleep: the same nights as the rehearsed week, then nights with nothing new (one here, six in earnest)
    more, lines = W.HOW["long"]["more"], []
    W.HOW["long"]["more"] = 1
    try:
        lg = W.week(cfg, R0, DEV, 0, folder, lines.append, arms=("long",), order=("twist", "wind"))
    finally:
        W.HOW["long"]["more"] = more
    assert [r["met"] for r in lg["arms"]["long"]] == ["twist", "wind", "nothing"] and lg["start"] == m["start"]
    assert lg["arms"]["long"][:2] == m["arms"]["replay"]                   # night for night the rehearsed week
    assert lg["arms"]["long"][2]["core"] != lg["arms"]["long"][1]["core"]
    assert any(l.startswith("plan nights:2 ") and l.endswith(" per:3") for l in lines), lines[:3]
    assert "| 3 | Nothing new, the week rehearsed |" in W.summary(lg, "long")
    none = W.week(cfg, R0, DEV, 0, folder, lambda s: None, arms=())        # no nights: the morning questions of the learners as they are
    assert none["arms"] == {} and none["start"] == m["start"] and "As trained" in W.summary(none, "as trained")

    # a bank of experts: every night a fresh copy of the core as trained sleeps, and nothing is overwritten
    slept, real = [], W.T.sleep
    W.T.sleep = lambda learner, *a, **k: (slept.append(id(learner)), real(learner, *a, **k))[1]
    kept = "/tmp/ladder_week_experts"
    os.makedirs(kept, exist_ok=True)
    for f in os.listdir(kept):
        os.remove(os.path.join(kept, f))
    try:
        bk = W.week(cfg, R0, DEV, 0, folder, lambda s: None, arms=("bank-pure", "bank"), order=("twist", "wind"),
                    keep=lambda name, expert: torch.save(expert.state_dict(), os.path.join(kept, name + ".pt")))
        n = len(slept)             # the sleepers were kept: a later run loads them instead of sleeping, and asks the same bank
        again = W.week(cfg, R0, DEV, 0, folder, lambda s: None, arms=("bank-pure",), order=("twist", "wind"), experts=kept)
        other = W.week(cfg, R0, DEV, 0, folder, lambda s: None, arms=("bank-pure",), order=("twist", "wind"), experts=kept, choose=dict(watch=2.0, margin=0.5))
        heard = W.week(cfg, R0, DEV, 0, folder, lambda s: None, arms=("bank-pure",), order=("twist", "wind"), experts=kept, choose=dict(rate=0.01))
        assert len(slept) == n
    finally:
        W.T.sleep = real
    assert len(slept) == 4 and len(set(slept)) == 1                        # the same core as trained every night, in both banks
    assert sorted(os.listdir(kept)) == ["bank-1-twist.pt", "bank-2-wind.pt", "bank-pure-1-twist.pt", "bank-pure-2-wind.pt"]
    assert again["arms"]["bank-pure"] == bk["arms"]["bank-pure"] and other["arms"]["bank-pure"] != bk["arms"]["bank-pure"]
    assert other["start"] == bk["start"]                                   # a window with other numbers: the learners as trained are asked as before
    assert heard["start"]["core"] == bk["start"]["core"] and heard["start"]["pair"] != bk["start"]["pair"]      # by weight, the pair as trained is heard by weight too
    assert heard["arms"]["bank-pure"] != bk["arms"]["bank-pure"]
    assert [r["met"] for r in bk["arms"]["bank-pure"]] == ["twist", "wind"] and bk["start"] == m["start"]
    assert bk["arms"]["bank-pure"][0]["core"] != m["arms"]["none"][0]["core"]      # the first expert beside the core as trained is not the expert alone
    assert bk["arms"]["bank"][0]["core"] != bk["arms"]["bank-pure"][0]["core"]     # experts that rehearsed home are other experts
    vals = [bk["arms"][a][n][w][k]["settled"] for a in bk["arms"] for n in range(2) for w in ("core", "pair") for k in ["home"] + list(R0.week_kinds)]
    assert all(v == v and v < 100 for v in vals)

    # what the pod reads out while the week runs: the nights every seed has finished, whatever each has got to
    import subprocess
    run = "/tmp/ladder_week_run"
    subprocess.run(["rm", "-rf", run]); os.makedirs(f"{run}/seed0"); os.makedirs(f"{run}/seed1")
    short = json.loads(json.dumps(m)); short["arms"] = {"replay": m["arms"]["replay"][:2], "none": m["arms"]["none"][:1]}
    json.dump(m, open(f"{run}/seed0/metrics.json", "w")); json.dump(short, open(f"{run}/seed1/partial.json", "w"))
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out = subprocess.run([sys.executable, os.path.join(here, "pod", "export_week.py"), run, "--partial"], capture_output=True, text=True, check=True).stdout
    rows = [line.split() for line in out.split("# first")[0].splitlines() if not line.startswith("#")]
    tags = [" ".join(r[:2] if r[0] == "start" else r[:3]) for r in rows]
    assert tags == ["start core", "start partner", "start pair", "replay 1 core", "replay 1 pair", "replay 2 core", "replay 2 pair",
                    "none 1 core", "none 1 pair"], tags
    assert all(len(r) == (2 if r[0] == "start" else 3) + 2 * (2 + len(R0.week_kinds)) for r in rows)
    assert not os.path.exists(f"{run}/summary.md")                         # reading the week so far writes nothing
    json.dump(m, open(f"{run}/seed1/metrics.json", "w"))
    out = subprocess.run([sys.executable, os.path.join(here, "pod", "export_week.py"), run], capture_output=True, text=True, check=True).stdout
    assert out.count("rest 2 pair") == 2 and os.path.exists(f"{run}/summary.md") and "seeds 2" in out.splitlines()[0]


if __name__ == "__main__":
    import time
    names = [n for n in list(globals()) if n.startswith("test_") or (n.startswith("slow_") and "--slow" in sys.argv)]
    failed = 0
    for n in names:
        t0 = time.time()
        try:
            note = globals()[n]() or ""
            print(f"ok    {n}  ({time.time() - t0:.1f}s) {note}")
        except Exception as e:                                         # keep going: show every failure
            failed += 1
            print(f"FAIL  {n}: {type(e).__name__}: {e}")
    print(f"{len(names) - failed}/{len(names)} passed on {DEV}")
    sys.exit(1 if failed else 0)
