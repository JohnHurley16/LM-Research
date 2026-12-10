# Putting the looped core and the fast weights in one learner

December 10, 2026, after the rung 0 results. Built and tried on a 2-core CPU. Nothing here is a result yet: the trial models are small and there is one seed.

## Why

Rung 0 left three pieces standing, each in a different learner: the looped core is best inside its training family, RLS fast weights are best on kinds the frozen models never trained on, and sleep works. The question for this step: does a learner that has both the core and the fast weights keep the core's scores at home and get RLS's scores away from home?

## What was built (`ladder/learners.py`)

Nothing new is trained. Both combinations are made out of models a run has already trained.

- **`Arbiter`**. Several learners follow the same flight side by side, each with its own state, each seeing every reading. A running mean of each one's squared error against the readings is kept (20 ticks). The first learner speaks at the start, and another takes over only when its record is better by 10%. `A|B` builds one, for example `looped-3|fast-rls`.
- **`Corrected`**. A trained model, unchanged, plus a fast readout over `[x, 1]` that learns the error the model leaves, by recursive least squares with a memory of 100 ticks. Alone it is not safe: where the core is already right it can only fit noise. `X+rls` puts the core and its corrected copy under an arbiter, so the correction is used only while it has been the better of the two.

`ladder/run.py` adds both for the recurrent models it has trained (`gru`, `looped-*`): `X+rls`, and `X|fast-rls` when `fast-rls` was trained too. They go through every test. In the sleep test each member sleeps by itself and the team is put together again from the slept members (log line `rested`).

Checks: `test_correction_learns_what_the_core_leaves` (from a core that predicts nothing, the readout learns the whole linear physics, tether included), `test_arbiter_lets_the_better_learner_speak` (the better learner takes over, each member flies exactly as it would alone, a core that is already right is left alone), `test_teams_run_on_every_rung`. The tiny end-to-end run passes on all three rungs with the teams in the roster.

## The CPU trial

One seed, batch 96: `looped-3` 5,000 steps, `gru` 5,000, `fast-rls` 2,500. Tested on 256 streams, sleep 200 steps. Error in m/s², lower is better.

| Learner | Adapt, first second | Adapt, settled | Revisit | Crosswind | Tether | Thick water |
|---|---:|---:|---:|---:|---:|---:|
| Looped core | 0.74 | 0.26 | 0.88 | 0.76 | 0.63 | 0.43 |
| Fast weights, RLS | 1.04 | 0.28 | 1.25 | 0.24 | 0.28 | 0.48 |
| Looped core + fast correction, when it helps | 0.75 | 0.27 | 0.89 | 0.64 | 0.52 | 0.43 |
| Looped core or RLS, the better one lately | 0.83 | 0.26 | 0.91 | 0.24 | 0.28 | 0.43 |

After sleep (before → after): looped core 0.74 → 0.39, 0.60 → 0.38, 0.42 → 0.40; RLS 0.23 → 0.24, 0.27 → 0.27, 0.47 → 0.45; the arbiter over the two slept members 0.23 → 0.24, 0.28 → 0.28, 0.42 → 0.40.

Reading, with the caveat above:

- The arbiter takes the better member's score in every settled column. It pays for that in the first second after a change, when the speaker is the wrong one for about a second (0.83 against 0.74 here). At this size the two members are almost level at home (0.26 and 0.28), so RLS is often the speaker when a switch comes. At full size the core is twice as good at home (0.12 against 0.23) and should stay the speaker there.
- The correction is a partial fix: about a sixth off crosswind and tether, nothing lost at home.
- The arbiter picks; it does not add. No column is better than its better member.

## What did not work

- **A correction that is always on.** With a 7-number readout and readings this noisy (0.3 m/s²), the readout adds about as much error at home as the core had (the Kalman reference went from 0.10 to 0.20). A surprise gate that reopens it does not help: every switch at home is a surprise. Hence the arbiter.
- **Showing the core the readings with the correction taken out**, so that an unseen force would look like home to it. Worse everywhere (GRU: 0.35 to 0.52 settled, crosswind 0.54 to 0.64). The core reads its world off the raw readings, and the two adapters fight over the same error.
- **More memory for the correction** (400 ticks against 100): no difference.

## The full-size test

The trained models of Steps 2 and 3 are on the stopped pod's disk. With `--reuse --learners looped-3,gru,fast-rls` the pipeline loads them, tests the members and the teams, and sleeps the members: no training. The rows for `gru`, `looped-3` and `fast-rls` must come out as in `results/rung0-full-rows.txt`, which checks the run. About an hour of pod time.

What would count: `looped-3|fast-rls` at the core's 0.12 settled and 0.67 on a revisit, and near RLS's 0.21 on crosswind and tether. That is the kill rule's win without the loss at home. It would still be a team that picks, and Step 3's point stands: a frozen model trained on the wider family needs no help on those two kinds.

## The pod that could not be started again

The test above could not start. Written down because the same will happen on the next rung.

- A stopped pod keeps its disk on one machine and can only resume on that machine. The pod stopped at 13:00 UTC; at 14:20 the machine's GPU was rented to someone else, and it still was at 15:16. Free RTX 5090s elsewhere in the data center do not help.
- RunPod's API cannot move a pod. Migration (a new pod on another machine, with `/workspace` copied over) and starting with CPUs only are offered in the console, when Start is pressed on a pod whose GPU is taken.
- A moved pod starts with the same command as the old one. The old command cloned the repository when it did not find `pod/run_step.sh`, removing the folder first, and then ran the step. On a disk whose files had not arrived yet that would have removed the folder with the trained models as it was being copied, and started the whole of rung 0 again with its $14.90 limit. It was replaced before the move.
- The pod's command now fetches `pod/boot.sh` to the container's own disk and runs it. `boot.sh` touches nothing on `/workspace` until the 24 models the test loads are there, the disk has not changed for a minute, the GPU works and every model loads. Then it brings the code up to date and starts `pod/teams.sh` once (`logs/teams-launched`), with what is left of 95 minutes on its clock. Any other start of the pod waits, and the command stops the pod after 30 minutes with nothing running (`touch /tmp/keep` holds it).
- Tried on a pretend disk with stand-ins for the runs and for the stop: everything in place; files arriving over ten seconds after the start; no models; a model that does not load; no GPU; code that cannot be fetched; too little time left; a second start. The stop timer: idle, held, a run in progress, files arriving, and its own text in its own process line.

For the next rung: put the runs on a network volume, which any machine in the data center can attach, or copy the models off the pod before it stops. They are a few megabytes.

## The full-size result

Run on December 10 from 19:35 to 20:04 UTC on the moved pod (RTX 5090): five seeds on Step 2's models and three on Step 3's, 28 minutes each, $0.88 in all. Rows: `results/rung0-teams-rows.txt` and `results/rung0-teams-wide-rows.txt`.

The check: the members, the references and the control are in both this run and last night's. Outside sleep that is 140 rows, and every one is the same to the last digit. The sleep rows differ by 0.005 at most, because the replay flights are drawn afresh.

Step 2's models, five seeds (error in m/s², lower is better):

| Learner | First second | Settled | Revisit | Crosswind | Tether | Thick water |
|---|---:|---:|---:|---:|---:|---:|
| Looped core | 0.577 | 0.121 | 0.674 | 0.816 | 0.692 | 0.416 |
| Fast weights, RLS | 0.927 | 0.233 | 1.123 | 0.206 | 0.214 | 0.501 |
| Looped core + fast correction | 0.579 | 0.121 | 0.682 | 0.764 | 0.612 | 0.425 |
| Looped core or RLS | 0.585 | 0.121 | 0.677 | 0.206 | 0.215 | 0.425 |
| GRU | 0.671 | 0.197 | 0.798 | 0.865 | 0.711 | 0.385 |
| GRU + fast correction | 0.676 | 0.197 | 0.804 | 0.741 | 0.608 | 0.396 |
| GRU or RLS | 0.724 | 0.199 | 0.818 | 0.206 | 0.215 | 0.390 |

The same models after a night of sleep (crosswind, tether, thick water, first second after a switch at home):

| Learner | Crosswind | Tether | Thick water | First second |
|---|---:|---:|---:|---:|
| Looped core | 0.177 | 0.233 | 0.300 | 0.644 |
| Fast weights, RLS | 0.215 | 0.222 | 0.270 | 0.946 |
| Looped core or RLS | 0.180 | 0.220 | 0.265 | 0.665 |
| GRU or RLS | 0.222 | 0.230 | 0.268 | 0.782 |

Step 3's models (crosswind and tether in the training family), three seeds:

| Learner | First second | Settled | Revisit | Crosswind | Tether | Thick water | Thick water, slept |
|---|---:|---:|---:|---:|---:|---:|---:|
| Looped core | 0.612 | 0.137 | 0.715 | 0.154 | 0.191 | 0.384 | 0.300 |
| Fast weights, RLS | 0.940 | 0.230 | 1.141 | 0.196 | 0.204 | 0.508 | 0.272 |
| Looped core or RLS | 0.623 | 0.138 | 0.718 | 0.157 | 0.188 | 0.388 | 0.264 |
| GRU | 0.691 | 0.202 | 0.828 | 0.214 | 0.228 | 0.394 | 0.313 |
| GRU or RLS | 0.745 | 0.202 | 0.845 | 0.199 | 0.208 | 0.399 | 0.267 |

Reading, by the plan's rule (a win is a lower mean with a gap larger than the two standard deviations added):

- **The pair takes its better member's score.** On Step 2's models `looped-3|fast-rls` ties the looped core at home, on a revisit and on thick water, ties RLS on crosswind and tether, and beats the other member each time. That is the kill rule's win without the losses at home and on a revisit. Among all the learned models it is best or level with the best in every column but two: thick water, where the GRU has 0.385, and the first second.
- **The price is in the first second after a change**: 0.585 against 0.577 for the looped core, 1.4% and a loss by the rule. With the GRU as the core it is 8% (0.724 against 0.671). The GRU is less far ahead of RLS at home (0.197 against 0.233), so RLS is more often the speaker when a switch comes. The CPU trial said the same: the closer the members are at home, the higher the price.
- **It picks; it does not add.** One small exception: after sleep on thick water the pair beats both of its slept members in the wide run (0.264 against 0.272 and 0.300, a win by the rule) and is level with the better one in the main run (0.265 against 0.270). Where the members are close and good on different worlds, picking flight by flight is worth about 3%.
- **The fast correction is a small fix.** It takes 6% off crosswind and 12% off tether for the looped core, 14% off both for the GRU, with nothing lost at home and a hair lost on a revisit (0.682 against 0.674). It stays far from RLS's 0.21.
- **Step 3 stands.** Trained on the wider family, the looped core alone beats RLS on crosswind and tether, and there the pair is 1 to 2% worse than the core alone in most columns: it sometimes lets RLS speak when it should not. Those are losses by the rule, and small.
- Flying the craft is the same for all of them: a median miss of 0.067 to 0.068 m.

What this shows and what it does not. The pair is a gate between two learners, not a new way of learning. Its worth depends on coverage: where the frozen model was trained on the kind of world, it needs no partner; where it was not, the partner rescues it, and nobody knows in advance which kinds a craft will meet. The gate costs 1% for that insurance. Not tested: a kind of world where neither member is good (thick water before sleep, where the pair has the core's 0.42), and a team of three.
