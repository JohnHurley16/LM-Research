# Run plan

Everything in this repo was built and tested overnight on a 2-core CPU with no GPU. Nothing below is a result yet. Work down the steps in order. Each one says what it answers, how to read it, and when to stop.

## Where things stand

| Piece | Tested by | Largest run so far |
|---|---|---|
| Rung 0, point craft | formula check, reproduces the saved run to 1e-4 | quick preset, 1 seed |
| Rung 1, rotation and torque | formula check | 400 training steps, 1 seed |
| Rung 2, contacts | contact check (falls, comes to rest on the floor, stays inside the walls) | 400 training steps, 1 seed |
| Reality stand-ins `shim`, `shim-mild` | runs on every rung | with the runs above |
| Reality stand-in `mujoco` | one tick agrees with our free flight (mean gap 0.15 m/s²) | 32 streams, rungs 1 and 2 |
| Fast weights: `fast-hebb`, `fast-rls` | run-time learner equals the training unroll | quick preset |
| Fast weights: `fast-diag` | same | pieces preset, 800 steps |
| Memory bank | recognises worlds it has seen (`kalman+bank`) | quick preset |
| Sleep, Drive, Poke, Transfer | part of every run | quick preset |
| Looped core, halting | halting check | pieces preset, 1,500 steps |
| Sparse and ternary blocks | sparsity and ternary checks | pieces preset, 500 steps |
| Evolved plasticity | twelve generations already beat the untuned rule | 12 generations |
| Flight pool, `--family wide` | each has a check | a few steps |
| Watching track (`ladder/pixels.py`) | two checks, one guarding against a collapsed encoding | 400 training steps |
| Viewer | replays rung 0, 1 and 2 traces | – |
| `cuda` | same code, **never run** | – |
| `full` preset | defined, **never run, never timed** | – |

`python tests/test_ladder.py` passes 21 of 21 on CPU. `--slow` adds one more: a two-step run of every rung end to end.

## Tomorrow, in order

### 0. Prove the machine

    pip install -r requirements.txt mujoco
    LADDER_DEVICE=cuda python tests/test_ladder.py
    LADDER_DEVICE=cuda python tests/test_ladder.py --slow
    python -m ladder.run --rung 2 --preset tiny --device cuda --reality shim,mujoco

The first line of tests takes under a minute on CPU. `--slow` adds a two-step run of every rung, about nine minutes on the CPU here. The last command pushes the hardest rung through the command line with both stand-ins.

Answers: does the GPU path work at all. It has never been exercised. A test that fails on `cuda` and passes on `cpu` is a device bug of mine, most likely a tensor or random generator made on the wrong device. I found and fixed one such bug by reading the code (the reference learners were never moved to the device), so expect that there may be another. Stop and fix it before spending GPU hours.

### 1. Time the full preset

    python -m ladder.run --rung 0 --preset full --device cuda --train-steps 500 --out runs/timing

The log prints elapsed seconds per learner. Multiply the training times by 40 for the real 20,000 steps. The testing time is already the real thing: it uses the full 2,048 streams.

My guess, not a measurement: three to five hours per seed. The four fast-weight learners and the looped core unroll 128 ticks in a Python loop, and that loop, not the GPU, sets the pace. On the CPU here at batch 96 a step cost 0.11 s for the GRU, 0.18 s for the transformer and `fast-hebb`, 0.30 s for `fast-rls`.

If one seed costs more than you want to spend, cut `--train-steps` to 5000 before cutting seeds. Five seeds are what turns a number into a result. The training curves in `metrics.json` (`train`) show whether a learner had stopped improving.

### 2. The main result: rung 0, five seeds

Side by side on one GPU, one process per seed (the models are tiny; each process needs one CPU core and, by my estimate, about 2 GB of GPU memory):

    mkdir -p runs/rung0-full
    for s in 0 1 2 3 4; do
      python -m ladder.run --rung 0 --preset full --device cuda --seed $s --out runs/rung0-full/seed$s > runs/rung0-full/seed$s.out 2>&1 &
    done; wait
    python -m ladder.report runs/rung0-full

With several GPUs, put `CUDA_VISIBLE_DEVICES=$s` in front of the `python` inside the loop. One after another instead: `python -m ladder.run --rung 0 --preset full --device cuda --seeds 5`.

Read `runs/rung0-full/summary.md` in this order.

1. **Are the tests testing anything?** Truth must score 0.00. The MLP must be bad everywhere. `Kalman + bank` must show a saving in Remember. If any of these fails, the test is broken at this size and nothing else in the table means anything.
2. **Claim 1, memory beats a context window.** Remember, column *Revisit, first second*: `Fast weights, RLS + bank` against the three frozen models: the GRU, the transformer and the looped core. Extrapolate, the three unseen kinds: `Fast weights, RLS` against the same three.
3. **Claim 2, a local rule is good enough.** The same cells for `Fast weights, Hebbian` and `Fast weights, diagonal rule` against `Fast weights, RLS`.
4. **Does the slow tier matter?** `Fast weights, RLS` against `Fast weights, RLS, untrained features`, the same learner with its slow features left as they were born. Expect a tie on this rung, and read the note below.

A win means a lower mean with a gap larger than the two standard deviations added together.

**What kills it:** no fast-weight learner wins on Remember or on Extrapolate against all three frozen models. Then the fast tier is not earning its keep on the simplest world that can ask the question, and climbing the ladder is not justified.

**What rung 0 cannot show.** Rung 0 is linear in what the craft senses, and least squares over random features is online linear regression. Last night an untrained `fast-rls` settled at 0.35 m/s² in Adapt against 0.32 for the trained one, and did better than the trained one on two of the three unseen kinds. So a rung 0 win for `fast-rls` is a win for fitting at run time. It says nothing yet about learned slow features, and so nothing about three timescales working together. Rung 0 can kill the idea. Only rung 1, where the same control is 2.8 times worse than the trained learner after 400 steps, can start to confirm it.

The quick run says what to expect and where it is most likely to die. `fast-rls` led Extrapolate clearly and settled lower in Adapt. The bank saved 0.20 m/s² on revisits, which still left it behind the GRU. The Hebbian rule only matched the GRU. But the frozen models were under-trained in that run (the GRU never got under 0.5 m/s² in Adapt) and the full preset gives them 13 to 25 times more training steps on batches five times larger. The likeliest death is a frozen model catching up: the GRU with more training, or the looped core, which already beat the GRU at the same number of steps and is why it is now in the full preset.

### 3. The first rebuttal: a wider training family

    python -m ladder.run --rung 0 --preset full --device cuda --seeds 3 --family wide

Here crosswind and tether are in the training family. Only *Thick water* is still unseen.

Answers: was an Extrapolate win about the architecture or about what the frozen models happened to be trained on. If the frozen models now match `fast-rls` on crosswind and tether but still trail on thick water, the claim stands in its strong form: they interpolate, the fast weights extrapolate. If they match on thick water too, the step 2 win was about coverage.

### 4. The pieces, at full size

    python -m ladder.run --rung 0 --preset full --device cuda --seeds 3 --train-steps 20000 \
      --learners looped-3-halt,fast-rls-sparse,fast-rls-ternary --out runs/rung0-pieces-full

Keep `--train-steps` in that command: a learner named with `--learners` that is not in the preset would otherwise get 1,000 steps. The other pieces (`looped-3`, `fast-diag`, `fast-hebb-nogate`) are in the full preset, so step 2 has already trained them. Seeds 0 to 2 here use the same training pool and the same test worlds as seeds 0 to 2 of step 2, so compare seed by seed.

| Compare | Question |
|---|---|
| `looped-3` with `gru` (step 2) | Does settling, three passes of the same weights per tick, buy anything? (67k weights against 41k, so a small win is not a win.) |
| `looped-3-halt` with `looped-3` | Does it keep the accuracy when it may stop early? The line under the Adapt table says how many passes per tick it used. |
| `fast-rls-sparse` with `fast-rls` | What does it cost to wake 2 of 32 blocks per input? |
| `fast-rls-ternary` with `fast-rls-sparse` | What does rounding the weights to {-1, 0, +1} cost on top? |
| `fast-hebb-nogate` with `fast-hebb` (step 2) | What does the surprise gate buy? |
| `fast-diag` with `fast-hebb` and `fast-rls` (step 2) | How much of the gap between the local rule and least squares does a per-line variance close? |

None of these can kill the main idea. They say which brain-like pieces are free, which cost accuracy, and which to drop.

### 5. Evolve the local rule

    python -m ladder.evolve --rung 0 --init runs/rung0-full/seed0/models/fast-hebb.pt --gens 200 --device cuda \
      --out runs/rung0-evolved/models/fast-hebb.pt
    python -m ladder.run --rung 0 --preset full --device cuda --learners fast-hebb --reuse --out runs/rung0-evolved

Compare the Hebbian rows of `runs/rung0-evolved/summary.md` with `runs/rung0-full/seed0/summary.md`. Same seed, so the same test worlds.

Answers: can a search that never takes a gradient tune the plasticity numbers beyond where backprop through the unroll left them. Expect little. It matters as the route for when the inner rule cannot be differentiated (spikes, hardware), and it is cheap.

### 6. Rung 1: does it survive physics that are not linear in what is sensed

    python -m ladder.run --rung 1 --preset full --device cuda --seeds 5 --reality shim-mild,shim,mujoco

(Or the side-by-side loop from step 2 with `--rung 1` and `runs/rung1-full`.)

Thrust now acts through the heading. A fast readout over fixed features is exactly the part that could break here, because the features must carry products of thrust and heading that they never had to on rung 0. Same reading order and the same kill rule as step 2, for this rung, and this time item 4 counts: the trained `fast-rls` must beat its untrained twin clearly, or the slow tier is not learning anything worth having. Then the Transfer tables: a learner whose share of lost craft in MuJoCo is far above its share at home has learned our simulator, not the physics.

### 7. Rung 2: contacts

    python -m ladder.run --rung 2 --preset full --device cuda --seeds 5 --reality shim-mild,shim,mujoco

Forces that switch on with position. Errors here are dominated by the ticks in contact, and impact readings reach hundreds of m/s², so read the Drive table and the viewer alongside the error tables. The Kalman filter only knows free flight on this rung, so it is no longer the ceiling.

Two parts of this rung are not ready, and both are worth fixing before spending five seeds on it: the Saving column of Remember is confounded by contact, and the banks take impacts for changes of world. The notes on last night's rung 2 run below say why.

### 8. The watching track

    python -m ladder.pixels --steps 3000 --device cuda --out runs/pixels

Two watchers learn to predict 24 × 24 frames of a bouncing ball, then see matched possible and impossible clips. The table is the share of pairs where the impossible clip surprised more. 0.5 is chance. Below 0.5 means the watcher holds the opposite expectation: a low score on `hidden` means it is surprised when the ball comes back out from behind the screen, so it has no object permanence yet.

Check the last line of the output first. It says how many dimensions each encoding really uses. Close to 1 means the latent watcher has collapsed and its scores mean nothing; that happened last night until a decorrelation term was added.

Answers: does predicting in a learned encoding pick up more physics than predicting pixels, on the same clips at the same size. This is the youngest piece and it is not joined to the ladder.

### 9. Look at it

Open `viewer/index.html`, **Recorded run**, **Load a run file**, and pick any `trace.json` a run wrote. Three sample traces from tonight are built in.

### 10. A week of days and nights

Added on 10 December, after Step 2 and the test of the combined learners, and before rung 1. By then three things had been measured apart: the looped core side by side with RLS copes with an unseen kind of world at once (0.21 on crosswind, where the core alone has 0.82); a night of sleep moves an unseen kind into the core (0.18 the next morning); and that one night costs the core 12% in the first second at home. Nobody had asked what happens day after day.

    python -m ladder.week --models runs/rung0-full/seed0/models --preset full --device cuda --seed 0 --out runs/rung0-week/seed0     # per seed
    bash pod/week.sh                                                                                                                  # five seeds on a pod

- **The week.** Six kinds of world the models never trained on, one a day: crosswind, tether, thick water, and three added for this (`ladder/rung0.py`): a crooked thruster (the thrust acts through a rotation), an eddy (a current circling the origin) and thrust fade (full thrust falls short). Each night the looped core sleeps on the day's log, 1,000 steps. Each morning everything is asked again: a switch at home, and all six kinds, met or not, of the core alone and of the pair. Nothing is trained before the first night: the models are Step 2's.
- **Ways of sleeping.** With home and the earlier days rehearsed (half of each batch the day's log, a quarter home, a quarter earlier days); with home rehearsed and earlier days not; with nothing rehearsed.
- **The control: a week at home.** The same six nights, slept the same way, after six days in worlds of the kind the models were trained on. Nothing new is met, so what this week costs at home is the cost of sleeping itself, and what the other weeks cost beyond it is the price of the new kinds. Added after the CPU trial and before the GPU run (`notes/2026-12-10-week-test.md`).
- **What it reads.** Whether the week adds up. At the end of the week, with earlier days rehearsed: is the core better than it started on the kinds it met, has it kept the ones it met first, and what has it paid at home, beyond what the week at home paid? And the pair: is it, every morning and on every kind, at least as good as RLS alone, and does it keep the core's score at home?
- **Kill rule.** With earlier days rehearsed, the idea of a core that learns by sleeping fails if the core ends the week worse at home (settled) than RLS fast weights are as trained, or if it is better than it started on fewer than four of the six kinds. Better means a win by the usual rule: a lower mean, by more than the two standard deviations added.
- **What would be a result.** The core ends the week better than it started on all six kinds, within a quarter of its as-trained error at home, and with each kind within a quarter of where it stood the morning after its own night. The week without rehearsal should fail where this one holds; if it does not, rehearsal is not what does the work.

### 11. What this size can hold, and whether more sleep gets there

Added on the night of 10 December, after Step 10 was killed by its own rule: with home and earlier days rehearsed the looped core ended the week better than it started on all six kinds, and at 0.248 settled at home, twice its 0.121 and behind RLS (0.233). The control week showed that sleeping costs nothing by itself. That leaves two explanations, and they call for opposite fixes: the core is too small to hold home and six kinds, or it can hold them and a night at a time is a poor way to put them there. Written before the run.

    python -m ladder.run --rung 0 --preset full --family all --learners looped-3 --sleep-steps 0 --seed 0 --out runs/rung0-all/seed0
    python -m ladder.week --models runs/rung0-all/seed0/models --preset full --seed 0 --arms '' --out runs/rung0-all-week/seed0
    python -m ladder.week --models runs/rung0-full/seed0/models --preset full --seed 0 --arms long --out runs/rung0-long/seed0
    bash pod/ceiling.sh                                                                # both, five seeds, on a pod

- **The ceiling.** One looped core of the same size, trained as Step 2 trained (20,000 steps), on a family that holds everything from the start: half home, a twelfth each of the six kinds (`--family all`). Then the week's morning questions, on the same worlds as Step 10 asked them. Nothing can do better at this size by sleeping than this does by being told everything at once.
- **More sleep.** Step 2's core through the rehearsed week again, then six nights more with nothing new: half of every batch home flights, half the logs of the whole week. Read every morning. The first six nights repeat Step 10's from the same seeds, which checks that run.
- **There is room** if the core trained on everything is within a quarter of the specialist at home (settled, 0.151 or less) and beats RLS on at least four of the six kinds. **There is not** if it is no better than RLS at home (0.233), or beats RLS on fewer than three kinds. A win is the usual one: a lower mean, by more than the two standard deviations added.
- **More sleep gets there** if after the six extra nights the core meets the marks Step 10 set for a result: at home within a quarter of its as-trained error (0.151 or less), and every kind within a quarter of where it stood the morning after its own night (crosswind 0.177, tether 0.224, thick water 0.301, crooked thruster 0.310, eddy 0.293, thrust fade 0.335). **It does not** if the core is still not ahead of RLS at home.
- **What follows.** Room, and more sleep gets there: a week of new kinds needs nights of rest, and the next thing to build is a sleep that rehearses enough. Room, and more sleep does not get there: the way of sleeping is the fault, and that is where the work goes. No room: size or architecture, and the week cannot be fixed by sleeping differently.

### 12. A bank of experts: nothing is overwritten

Added on 11 December, after Step 11. A single core pays a third at home for six more kinds of world, whether it is told about them all at once or learns them night by night: the price comes with putting everything into one set of weights. The other way has a long history as a theory of the cerebellum (MOSAIC: many models side by side, each speaking where its own predictions have been good): keep what is known, add a module for what is new, and let prediction error decide who speaks. Every piece of it is already here: the arbiter of Step 2's pair, sleep, and RLS. Written before the run.

    python -m ladder.week --models runs/rung0-full/seed0/models --preset full --seed 0 --arms bank-pure,bank --out runs/rung0-bank/seed0
    python -m ladder.run --rung 0 --preset full --family all --learners looped-3-x3 --train-steps 20000 --sleep-steps 0 --seed 0 --out runs/rung0-all-x3/seed0
    bash pod/weekjob.sh rung0-bank --arms bank-pure,bank                               # on a pod, as a job in a session (pod/session.sh)

- **The bank.** The core as trained is never changed. Each night a fresh copy of it sleeps on the day's log alone, 1,000 steps, and joins the bank as an expert. By day the core as trained, the experts and RLS follow the flight side by side, and the one with the lowest error over the last second speaks, with no margin. Those two numbers were set on the CPU trial's small models. A second bank has its experts rehearse home while they sleep (half of every batch).
- **What it reads.** Every morning, home and all six kinds, of the bank without RLS and of the bank with it.
- **A result** if on the last morning the bank with RLS is within a quarter of the specialist at home (settled, 0.151 or less), holds every kind within a quarter of where it stood the morning after that kind's night, and beats the core trained on everything, paired with RLS (Step 11: 0.165 at home), at home and on at least four of the six kinds. A win is the usual one.
- **Killed** if at home, settled, the bank with RLS is not better than the core trained on everything with RLS, or if it beats it on fewer than three kinds.
- **Its weak point, read as well.** In the first second in a kind a bank has to find its expert, and a single core that knows the kind does not. Step 11's core trained on everything, with RLS, has 0.775, 0.799, 0.827, 0.931, 0.755 and 0.729 in the six kinds' first seconds.
- **The size control.** A bank of six experts is seven cores. Single cores with 3.6 and 7.9 times the weights (`looped-3-x2`, `looped-3-x3`), trained on everything from the start as Step 11's was, three seeds each. If a single core of the bank's size does as well as the bank at home and on the kinds, what the bank gains is size, and what it keeps is that it never had to be told everything at once. It is more than size if the bank without RLS beats the `x3` core at home and on at least four kinds.

### 13. A bank that knows what it knows

Added on 11 December, while Step 12 was running. Step 12's bank adds an expert every night. In a world that repeats, that is growth without end: a kind met a second time gets a second expert. A learner should tell a day it knows from a new one, and by itself. Written before the run.

    python -m ladder.week --models runs/rung0-full/seed0/models --preset full --seed 0 --arms bank-gated,bank-pure,bank-refine \
        --order wind,tether,thick,twist,eddy,fade,twist,fade,wind,eddy,tether,thick --experts runs/rung0-bank/seed0/experts --out runs/rung0-fortnight/seed0
    EXPERTS=runs/rung0-bank bash pod/weekjob.sh rung0-fortnight --arms bank-gated,bank-pure,bank-refine --order wind,...,thick      # on a pod, as a job in a session

- **Two weeks.** The six kinds, then the same six again in another order. A kind met again is a new day: other worlds of the kind, another flight. The bank is not told which days are new. The first six nights are Step 12's own sleepers, kept.
- **The gate.** Every night a sleeper sleeps on the day's log from the core as trained, as in Step 12. Before it may join, the bank asks whether the day was new to it, on a probe: 256 streams of the same day that were held back from sleep. A member's error against the readings is mostly the sensors' noise, but the noise is the same for every member on the same flights, so the difference between two members is free of it. Two differences are taken, stream by stream: what the sleeper gained over the core as trained (what the night was worth), and what it gained over the bank's best member on the probe (what the bank lacked). Their ratio, rho, is near 1 if the bank knew nothing of the day and near 0 if it knew it. The sleeper joins if rho is above 0.1 and the lack is plain: the sleeper is the better of the two on more of the probe's streams than chance would give, by four standard deviations. The 0.1 was set on the CPU trial's small models, where new days had rho from 0.22 to 1.00 and days met before from -0.05 to 0.05.
- **What was seen beforehand.** Step 12's sleepers were on the pod's disk while this was written, so the gate was asked about the first week before the run: rho from 0.15 (tether, eddy) to 1.00 on three seeds, every day rightly new. That makes the first week a check of the gate's numbers, not a test of them; the test is the second week, which nothing has seen. One change came of it: "plain" was first a t-test on the mean, and in one seed a single wild stream in thick water brought a clear gain down to t = 3.6. Counting streams is not moved by one stream.
- **What it reads.** Each night: whether the sleeper joined, whether that was right, and which member knew the day. Each morning: home and the six kinds, as before. Beside it, the bank that adds an expert every night (thirteen members after two weeks), and a bank whose experts practise: on a day the bank knew, the member that knew it best sleeps on the day's log, and its slept self takes its place if it is plainly better on the day's probe and not plainly worse on the probe of the day that made it.
- **A result** if over five seeds the gate is right on at least 57 of the 60 nights, the member that knew a day met before is the expert of its kind on at least 27 of the 30, and on the last morning the gated bank with RLS, seven members, is no more than 5% behind the thirteen-member bank at home and on every kind.
- **Killed** if the gate is wrong on more than 12 of the 60 nights, or the gated bank is more than 10% behind the thirteen-member bank at home or on two or more kinds.
- **Practice, read as well.** Whether an expert that has slept on a second day of its kind is better at its kind (a win is the usual one), and what that costs elsewhere.

## What the results decide

| Outcome | Next |
|---|---|
| Claim 1 fails on rung 0 | Stop. Write it up. A fast tier that cannot beat a GRU on a point mass will not beat one on a vehicle. |
| Claim 1 holds, claim 2 fails | The architecture is right and the writer is too weak. Work on the rule (steps 4 and 5) before climbing. |
| Trained `fast-rls` does not beat its untrained twin on rung 1 | The slow tier is dead weight. Fix what the slow weights are trained for before anything else. |
| Both hold on rung 0, claim 1 fails on rung 1 | Fixed features cannot carry the nonlinearity. Let the fast weights write one layer deeper, then repeat step 6. |
| Both hold through rung 2, Transfer fails | It learned the simulator. Randomise the things the stand-ins change (lag, delay, bias) inside training, then repeat. |
| Everything holds | Join the watching track to the ladder (learn from frames, not state), and pick the first real vehicle. |

## What tonight's small runs showed

Plumbing runs: one seed, a few hundred to 1,500 training steps, 96 streams. They show the code runs and learns. They are not results.

**Rung 0, quick preset** (`sample_run/summary.md`). Errors in m/s².

| | Kalman | Fast RLS | Fast Hebbian | GRU | Transformer | MLP |
|---|---:|---:|---:|---:|---:|---:|
| Adapt, settled | 0.10 | 0.32 | 0.70 | 0.69 | 0.61 | 2.99 |
| Extrapolate: crosswind | 0.09 | 0.29 | 0.62 | 0.68 | 0.86 | 4.62 |
| Extrapolate: tether | 0.49 | 0.32 | 0.74 | 0.75 | 0.78 | 3.95 |
| Extrapolate: thick water | 0.52 | 0.49 | 0.72 | 0.73 | 0.67 | 3.12 |
| Remember: revisit, first second | 1.03 | 1.34 | 1.51 | 1.16 | 1.43 | 3.37 |
| the same with the bank | 0.89 | 1.21 | 1.43 | – | – | – |
| Transfer, `shim-mild`, settled | 1.46 | 0.83 | 1.16 | 1.31 | 1.18 | 2.93 |
| Transfer, `shim`, settled | 1.97 | 1.07 | 1.73 | 1.80 | 1.87 | 3.33 |

- The bank works as a mechanism (it saved 0.20 to 0.22 on revisits) and still left `fast-rls` behind the GRU on Remember.
- The bank over-fires for the fast-weight learners. In Remember there are 8 switches among 3 worlds. The Kalman bank counted 8.1 surprises and stored 3.1 worlds. The `fast-rls` bank counted 14.0 surprises and filled all six slots, so it splits each world in two and recalls the wrong half some of the time (4.3 recalls of a possible 6). Its thresholds were tuned on the Kalman filter's steadier error. This is the first thing to fix if Remember comes out close.
- Sleep helped the transformer (crosswind 0.83 to 0.64, tether 0.79 to 0.71) and moved nothing else by more than 0.04.
- Drive does not separate the contenders on this rung. Every learner with any memory lands a median 0.06 to 0.13 m from the waypoint, the MLP 0.34 m, the model-free pilot 1.47 m.
- Poke helped: picking the jitter it was least sure about cut the error of `fast-rls` on other commands from 2.70 to 2.24 in the first second and from 0.84 to 0.71 settled.
- In both shims the Kalman filter, which assumes our simulator's physics exactly, fell behind the GRU, the transformer and both fast-weight learners, and its craft were lost 7 to 9% of the time against 1%.

**The control that changes how to read rung 0.** `fast-rls` with trained and with untrained slow features, 96 streams.

| | Adapt, settled | Unseen kinds |
|---|---:|---:|
| Rung 0, untrained | 0.35 | 0.23 / 0.24 / 0.59 |
| Rung 0, trained 500 steps | 0.32 | 0.29 / 0.32 / 0.49 |
| Rung 1, untrained | 1.31 | 1.19 / 1.34 / 1.33 |
| Rung 1, trained 400 steps | 0.46 | 0.41 / 0.47 / 0.42 |

**Rung 1, 400 training steps** (`sample_run/small-rung1.md`). Every learner is badly under-trained here; the GRU has not yet learned to adapt.

| | Kalman | Fast RLS | Fast Hebbian | GRU | Transformer | RLS, untrained |
|---|---:|---:|---:|---:|---:|---:|
| Adapt, settled | 0.14 | 0.46 | 0.91 | 1.07 | 1.32 | 1.32 |
| Extrapolate: crosswind | 0.14 | 0.41 | 0.79 | 1.02 | 1.49 | 1.19 |
| Extrapolate: skewed thrust | 1.60 | 0.47 | 1.01 | 1.41 | 1.82 | 1.34 |
| Extrapolate: thrust twists | 1.10 | 0.42 | 0.84 | 1.15 | 1.52 | 1.33 |
| Remember: revisit, first second | 1.19 | 1.64 | 2.05 | 1.49 | 2.33 | 2.40 |
| the same with the bank | 0.96 | 1.51 | 1.95 | – | – | – |
| Drive: share of craft lost | 0.01 | 0.00 | 0.00 | 0.01 | 0.38 | 0.42 |
| Transfer, `mujoco`, settled | 0.23 | 0.42 | 0.76 | 1.00 | 1.30 | 1.27 |
| Transfer, `shim-mild`, settled | 1.53 | 1.06 | 1.40 | 1.68 | 1.65 | 1.52 |

- Outside the form it knows, the Kalman filter is beaten by `fast-rls` (skewed thrust 1.60 against 0.47). Inside it, nothing comes close to the filter.
- Drive separates the contenders on this rung. The transformer's craft were lost 38% of the time and the untrained control's 42%.
- Remember again goes to the GRU by a hair over `fast-rls` with its bank (1.49 against 1.51).
- MuJoCo is not a hard test on this rung. With no contact, its free flight is close to ours and every learner scores within 0.15 of its error at home. Rung 2 is where the two engines differ.

**Rung 2, 400 training steps** (`sample_run/small-rung2.md`). Nobody has learned contact at this size. Every error is dominated by the ticks in contact.

| | Kalman | Fast RLS | Fast Hebbian | GRU | Transformer | RLS, untrained |
|---|---:|---:|---:|---:|---:|---:|
| Adapt, settled | 2.51 | 2.54 | 2.85 | 2.54 | 3.05 | 3.11 |
| Extrapolate: ice | 1.49 | 1.82 | 2.14 | 2.08 | 2.65 | 2.44 |
| Extrapolate: bouncy walls | 4.07 | 4.13 | 4.33 | 3.75 | 4.38 | 4.88 |
| Extrapolate: crosswind | 2.83 | 2.69 | 3.00 | 2.84 | 3.49 | 3.35 |
| Remember: revisit, first second | 4.02 | 3.89 | 4.19 | 3.45 | 4.27 | 4.49 |
| Drive: share of craft lost | 0.03 | 0.04 | 0.02 | 0.03 | 0.15 | 0.38 |
| Transfer, `mujoco`, settled | 2.20 | 2.43 | 2.73 | 2.55 | 3.12 | 3.06 |

- The first version of this run had the fast-weight learners behind the GRU on every line. One impact reading of hundreds of m/s² was rewriting the fast weights. The writer now clips the error it writes with on rungs that have such spikes. In a side-by-side test on the same pool, the same start and the same training, that took `fast-rls` from 3.04 to 2.46 settled and from 4% of craft lost to 1%. The table is from a full re-run after the fix.
- The Saving column of Remember is broken on this rung. Every learner shows a negative saving, `Kalman + bank` included, because later visits spend more time in contact than first visits. Compare the Revisit column across learners and ignore the saving until each visit starts from a reset pose.
- The banks count impacts as surprises: 27 to 28 per stream for 8 switches. They need an onset rule that ignores a single-tick spike.
- MuJoCo shows no transfer gap yet. That says little while nobody has learned contact.

**Pieces, rung 0** (`sample_run/small-pieces.md`). Quick-preset sizes: 500 to 1,500 training steps each.

| | Weights | Adapt, settled | Remember: revisit | Crosswind / tether / thick water |
|---|---:|---:|---:|---:|
| GRU | 41k | 0.69 | 1.16 | 0.68 / 0.75 / 0.73 |
| Looped core, 3 passes | 67k | 0.42 | 1.14 | 0.63 / 0.58 / 0.49 |
| Looped core, halting (2.83 passes) | 67k | 0.43 | 1.11 | 0.59 / 0.56 / 0.51 |
| Fast weights, Hebbian | 6k | 0.70 | 1.51 | 0.62 / 0.74 / 0.72 |
| Fast weights, diagonal rule | 6k | 0.61 | 1.56 | 0.54 / 0.72 / 0.66 |
| Fast weights, RLS | 6k | 0.32 | 1.34 | 0.29 / 0.32 / 0.49 |
| the same, sparse blocks | 16k | 0.41 | 1.48 | 0.36 / 0.37 / 0.55 |
| the same, ternary blocks | 16k | 0.43 | 1.55 | 0.39 / 0.40 / 0.58 |

- The looped core did better than I expected. With the same training it settles far lower than the GRU and has the best revisit score of anything learned. It has 1.65 times the weights and three times the compute per tick, so it is not yet a fair fight, but it is a frozen model closing on `fast-rls`, which is exactly how the main idea would die.
- Halting kept the accuracy and saved almost nothing (2.83 of 3 passes).
- The diagonal rule closes about a quarter of the settled gap between the Hebbian rule and least squares (0.70, 0.61, 0.32).
- Sparse blocks cost about 0.09 m/s² settled. Rounding their weights to three values cost another 0.02.

**Watching track, 400 training steps** (`sample_run/small-pixels.json`). Share of pairs where the impossible clip surprised more, over the four frames from the event.

| | Latent watcher | Pixel watcher |
|---|---:|---:|
| Teleport | 1.00 | 1.00 |
| Reverse in mid-air | 0.93 | 0.72 |
| Gravity flips | 0.55 | 0.65 |
| Vanish in plain view | 1.00 | 0.07 |
| Never comes out from behind the screen | 0.00 | 0.00 |

- Neither watcher has object permanence behind the screen yet. Both are surprised every time the ball comes back out. Whether that changes with training is tomorrow's question for this track.
- The pixel watcher is less surprised by a ball that vanishes than by one that carries on. A ball drawn slightly in the wrong place costs it more pixels than no ball at all. The latent watcher does not have that problem. That is the argument for predicting in a learned encoding, and it showed up at once.
- Both encodings are alive (about 10 dimensions in use). The latent one collapsed to a single dimension until a decorrelation term was added.

## Known gaps

- **After Steps 12 and 13 (December 11).** A bank of experts learns a kind a night and forgets nothing, tells by itself which days are new, and gets better with practice; both rules set before the runs were met. The size control went against it: one core with the weights of the bank's seven, trained on everything at once, is better at home, on four of six kinds and in every first second. Open after that: whether a bank can be folded back into one core without being shown everything at once; the first second in a kind, where the bank loses 10 to 30% finding its expert; a gate that does not have to sleep a sleeper every night to ask its question; days that mix kinds; and experts that change only a part of the core (on the small CPU models a new head alone got a third to two thirds of the way). The 3.6-times core of Step 12 was stopped early and has not been run.

- `cuda` has never been run, and the full preset has never been timed (steps 0 and 1).
- The unroll of the fast-weight learners and the looped core is a Python loop over the ticks of a flight. It is the likely time sink on a GPU and the first thing to compile or vectorise if step 1 comes back slow.
- The bank's thresholds are set by hand and fit the Kalman filter better than the fast-weight learners. On rung 2 every bank takes impacts for changes of world.
- On rung 2 the Saving column of Remember is confounded by contact. Each visit needs to start from a reset pose.
- The MuJoCo stand-in runs on the CPU, one model per stream, capped at 32 streams.
- The viewer's live mode is still the rung 0 stand-in written in JavaScript. Recorded runs show every rung.
- Not built: spiking units, any neuromodulator beyond the surprise gate, frames as the ladder's input.
