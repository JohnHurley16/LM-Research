# Ladder

One question, asked on a ladder of small worlds:

> Does a learner with fast weights, memory and sleep beat a frozen model that adapts inside its context window?

Every simulator here is a few dozen lines and trivially correct, so results are about the learner. Start with `PLAN.md` for what to run and in what order.

## The rungs

| Rung | World | What it adds |
|---|---|---|
| 0 | A point craft pushed by a thrust vector, with hidden thrust gain, drag and pull | The smallest world that can ask the question |
| 1 | The craft gets a heading, one thruster along it, and a torque | Thrust acts through the heading, so the physics are no longer linear in what is sensed |
| 2 | The craft is a disc in an arena with a floor and two walls | Forces that switch on and off with position: stiff contact, friction, spin |
| 3 | The same learners dropped, untouched, into a stand-in for reality | `shim`: actuator lag, a sensor delay, quantised commands, sensor bias. `mujoco`: a second physics engine with its own integrator and contact solver |

In every rung a learner senses the craft's state with noise and, after each 0.05 s tick, gets a noisy reading of the acceleration that happened. Its whole job is to predict that reading before it arrives. Worlds switch without warning. Each rung trains on one family of worlds and holds back kinds it never sees (a sideways pull, a tether, quadratic drag, a skewed thruster, ice, bouncy walls) for the Extrapolate test. The formulas are at the top of `ladder/rung0.py`, `rung1.py` and `rung2.py`.

## The contenders

| Name | What it is |
|---|---|
| `truth` | Knows the hidden numbers. The floor. Not a contender. |
| `kalman` | Knows the form of the training physics, fits the numbers with a Kalman filter whose plasticity jumps on surprise. The ceiling inside the training family, blind outside that form. |
| `mlp` | No memory. It must fail, or the tests are not testing adaptation. |
| `gru` | Frozen recurrent net. Adapts inside its hidden state. |
| `transformer` | Frozen causal transformer with a 64-tick (3.2 s) context. |
| `finetune` | The mlp with every weight nudged by SGD at run time. |
| `fast-hebb` | Ours. Slow features plus a fast readout written at run time by a local rule: change = gate × error × input. No backward pass at run time. |
| `fast-diag` | The same rule with each input line scaled by its own running variance. Still local. |
| `fast-rls` | The fast readout written by recursive least squares. Not local. The gap to the local rules is the price of locality. |
| `…+bank` | Any of the above with the memory bank: fast parameters are filed away when a surprise arrives and tried again on the next one. `kalman+bank` is the ceiling for Remember. |
| `looped-K`, `looped-K-halt` | A recurrent core that settles: the same weights applied K times per tick, optionally stopping itself early. |
| `fast-rls-sparse`, `fast-rls-ternary` | Ours with the feature net replaced by routed blocks (two of 32 awake per input), optionally with weights rounded to {-1, 0, +1}. |
| `fast-hebb-nogate` | The surprise gate removed. |
| `fast-rls-untrained` | A control added to every run that trains `fast-rls`: the same learner with slow features that were never trained. |

Ours is the simplest design with all three timescales: features that change only in training and sleep, fast weights that change every tick, and a bank that holds fast weights across worlds. Its relatives are fast weights (Ba et al. 2016), ALPaCA and other last-layer meta-learners, and differentiable plasticity.

## The tests

| Test | What happens | What would support the idea |
|---|---|---|
| Adapt | A switch between two training-family worlds | A tie with the frozen models is the realistic hope. |
| Remember | Three worlds in rotation, each stay (5 s) longer than the transformer's context | Revisits cost less than first visits for the bank, and not for frozen models. |
| Extrapolate | Home, then an untrained kind of world, then home | Lower error in the new kind than frozen models reach. |
| Sleep | One day of the untrained kinds consolidated into the slow weights, with replay | Better on new unseen worlds afterwards, no worse on the training family. |
| Drive | The learner's own predictions fly the craft to waypoints | Smaller miss, fewer lost craft. |
| Poke | The learner picks which jitter to add to its command: the one it is least sure about | It learns more about other commands than with random jitter. |
| Transfer | Trained in our world, dropped into a reality stand-in | It keeps predicting and keeps flying. |

Two claims are scored separately. **Multi-timescale memory beats a context window**: compare the best writer (`fast-rls`, with and without bank) against the frozen models `gru`, `transformer` and `looped-3`. **A local rule is good enough to write it**: compare `fast-hebb` and `fast-diag` with `fast-rls`. The first can hold while the second fails.

What kills it: if no fast-weight learner beats every frozen model on Remember or Extrapolate across five seeds of the full preset, the fast tier is not earning its keep.

## Run it

    pip install -r requirements.txt            # torch; add `pip install mujoco` for the MuJoCo stand-in
    python tests/test_ladder.py                # about a minute; add --slow for tiny end-to-end runs
    LADDER_DEVICE=cuda python tests/test_ladder.py

    python -m ladder.run --rung 0 --preset tiny                 # a smoke test of every stage; the numbers mean nothing
    python -m ladder.run --rung 0 --preset quick
    python -m ladder.run --rung 0 --preset full --device cuda --seeds 5
    python -m ladder.run --rung 2 --preset full --device cuda --reality shim-mild,shim,mujoco
    python -m ladder.run --rung 0 --preset pieces --device cuda
    python -m ladder.evolve --rung 0 --init runs/rung0-full/seed0/models/fast-hebb.pt --gens 200 --device cuda
    python -m ladder.report runs/rung0-full                     # merge seeds that were run one at a time
    python -m ladder.pixels --steps 3000 --device cuda          # the watching track
    python -m ladder.week --models runs/rung0-full/seed0/models --preset full --device cuda --out runs/rung0-week/seed0   # a week of days and nights
    python -m ladder.run --rung 0 --preset full --family all --learners looped-3 --sleep-steps 0   # one core trained on home and all six kinds

Useful switches: `--reuse` (re-test with models already trained), `--train-steps N`, `--learners a,b,c`, `--family wide` (train on a wider family), `--pool N` (fly N training flights once instead of fresh ones every step).

Running several at once on a CPU: set `OMP_NUM_THREADS=1` for each. Two multi-threaded runs on the 2-core machine this was built on slowed each other eightfold.

Each run writes `summary.md`, `metrics.json` (every number plus error curves), `trace.json` (one shared flight with every learner's predictions, for the viewer), `models/` and `log.txt` into `runs/<rung>-<preset>/`. With `--seeds N` each seed gets its own folder and the top-level summary reports mean ± standard deviation.

## Watch it

Open `viewer/index.html`, choose **Recorded run**, then **Load a run file** and pick a `trace.json`. Three sample traces sit beside it (`viewer/sample-run.json`, `sample-rung1.json`, `sample-rung2.json`). The three sample buttons load them when the page is served (`python -m http.server` inside `viewer/`, or the published page); a page opened straight from disk cannot read its neighbours, so use **Load a run file** there. Every learner in a trace watched the same flight, so switching learners compares them like for like. The blue ring is where the learner's last 0.6 s of predictions put the craft. The belief gauges are read off by asking the learner counterfactual questions, so they work for any learner. On rungs 1 and 2 the craft shows its heading and the arena is drawn.

## The watching track

`ladder/pixels.py` is a separate, younger experiment with the same method. A watcher sees only 24 × 24 frames of a ball bouncing in a box, sometimes behind a screen, and learns to predict the next frame, either its pixels or its own encoding of it. It is then shown matched pairs of clips, one possible and one impossible (the ball teleports, reverses in mid-air, falls upward, vanishes, or goes behind the screen and never comes out), and scored on how often the impossible one surprises it more. It shares no code with the rungs yet.

## Layout

    ladder/core.py       what every rung shares: the Rung interface, training flights
    ladder/rung0.py      point craft            ladder/rung1.py   rotation and torque
    ladder/rung2.py      contacts               ladder/reality.py the two stand-ins for reality
    ladder/learners.py   every contender behind one interface: init_state / predict / observe / unroll
    ladder/bank.py       the memory bank        ladder/evolve.py  evolving the local rule
    ladder/train.py      one training loop      ladder/tests.py   the tests, sleep, the viewer trace
    ladder/report.py     summary tables         ladder/run.py     the command line
    ladder/pixels.py     the watching track: frames in, surprise out
    ladder/week.py       a week of days and nights on rung 0: a new kind of world each day, sleep each night
    tests/test_ladder.py checks for every piece
    viewer/index.html    the single-file viewer, with three sample traces beside it
    sample_run/          output of one quick-preset run on rung 0, with its models, and the summaries of the other small runs (small-*.md)
    PLAN.md              what to run, in what order, and what each run decides

## Read this before believing a number

- The quick and pieces presets are plumbing runs: one seed, about a thousand training steps per learner. They are not results.
- Everything has been run on CPU only. The `cuda` path is the same code and has not been exercised. Run the test file on the GPU first.
- The frozen baselines are trained on the same family as everything else. `--family wide` trains on a wider one and is the first rebuttal to try against any Extrapolate win.
- Sizes differ. On rung 0 ours has about 6k weights, the mlp 10k, the gru 41k, the transformer 105k. That favours the baselines.
- The fine-tuning baseline gets the best of five step sizes, chosen on a separate draw of the Adapt test, and a per-stream gradient clip.
- `kalman` is a strong practical filter, not the exact Bayes-optimal one for worlds that switch.
- The bank's thresholds are hand-set, and were revised once after the first quick run showed the original version almost never fired. They now suit the Kalman filter better than the fast-weight learners, whose banks fire about twice as often as the worlds actually change. The table under Remember in every summary shows what each bank did.
- On rung 0 the control `fast-rls-untrained` (slow features never trained) does about as well as the trained `fast-rls`, because rung 0 is linear in what is sensed. A rung 0 win for fast weights is a win for fitting at run time, not for the learned slow tier. Rung 1 is the first rung where training the slow tier matters.
- Drive hides most differences in prediction quality behind feedback. Read the median and the share lost, not the mean: one lost craft dominates a mean.
- On rung 2 the readings have spikes of hundreds of m/s² at impacts. Training uses a Huber loss there, the fast-weight writers clip the error they write with for the same reason, and mean errors are dominated by the ticks in contact.
- On rung 2 the Saving column of Remember is confounded: later visits spend more time in contact than first visits, so every learner shows a negative saving. Compare the Revisit column across learners. The banks also count impacts as surprises on that rung.
- The MuJoCo stand-in maps our stiffness, damping and friction onto MuJoCo's contact settings only approximately. That is deliberate: it is supposed to differ.
