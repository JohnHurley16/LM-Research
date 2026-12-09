# rung2, quick preset, seed 0

The quick preset's sizes with every learner trained for 400 steps. It shows the pipeline working. It is not a result.

Prediction scores are the gap between predicted and true acceleration (m/s² on rung 0, the same scaled units later). Lower is better, 0 is perfect.

## Adapt
A switch between two worlds from the training family.

| Learner | First second after switch | Settled (3 to 6 s) | Ticks to get under 0.5 |
|---|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0 |
| Kalman (knows the form) | 3.19 | 2.51 | – |
| Kalman + bank | 3.20 | 2.50 | – |
| No memory (MLP) | 5.54 | 5.11 | – |
| GRU, frozen | 2.88 | 2.54 | – |
| Transformer, frozen | 3.62 | 3.05 | – |
| MLP fine-tuned online | 4.29 | 3.31 | – |
| Fast weights, Hebbian | 3.26 | 2.85 | – |
| Fast weights, Hebbian + bank | 3.24 | 2.79 | – |
| Fast weights, RLS | 3.06 | 2.54 | – |
| Fast weights, RLS + bank | 3.07 | 2.53 | – |
| Fast weights, RLS, untrained features | 3.83 | 3.11 | – |

## Remember
Three worlds in rotation. Each stay (5 s) is longer than the transformer's context (3.2 s).

| Learner | First visit, first second | Revisit, first second | Saving |
|---|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0.00 |
| Kalman (knows the form) | 2.44 | 4.02 | -1.58 |
| Kalman + bank | 2.47 | 3.82 | -1.35 |
| No memory (MLP) | 4.44 | 6.09 | -1.66 |
| GRU, frozen | 2.27 | 3.45 | -1.18 |
| Transformer, frozen | 3.15 | 4.27 | -1.12 |
| MLP fine-tuned online | 4.24 | 5.37 | -1.13 |
| Fast weights, Hebbian | 2.94 | 4.19 | -1.25 |
| Fast weights, Hebbian + bank | 2.94 | 4.03 | -1.09 |
| Fast weights, RLS | 2.75 | 3.89 | -1.15 |
| Fast weights, RLS + bank | 2.75 | 3.79 | -1.03 |
| Fast weights, RLS, untrained features | 3.13 | 4.49 | -1.36 |

What the banks did in that test, per stream (8 switches, 3 worlds, 6 revisits):

| Learner | Surprises | Worlds stored | Recalls |
|---|---:|---:|---:|
| Kalman + bank | 27.4 | 3.9 | 7.6 |
| Fast weights, Hebbian + bank | 27.2 | 6.0 | 3.9 |
| Fast weights, RLS + bank | 28.0 | 6.0 | 3.1 |

## Extrapolate
Home, then a kind of world never trained on (seconds 5 to 10 of the stay), then home again.

| Learner | Ice | Bouncy walls | Crosswind | Back home, first second |
|---|---:|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0.00 | 0.00 |
| Kalman (knows the form) | 1.49 | 4.07 | 2.83 | 3.65 |
| Kalman + bank | 1.49 | 3.97 | 2.81 | 3.53 |
| No memory (MLP) | 4.48 | 6.61 | 6.14 | 5.77 |
| GRU, frozen | 2.08 | 3.75 | 2.84 | 3.20 |
| Transformer, frozen | 2.65 | 4.38 | 3.49 | 4.04 |
| MLP fine-tuned online | 2.57 | 4.86 | 3.57 | 4.97 |
| Fast weights, Hebbian | 2.14 | 4.33 | 3.00 | 3.81 |
| Fast weights, Hebbian + bank | 2.12 | 4.27 | 2.98 | 3.62 |
| Fast weights, RLS | 1.82 | 4.13 | 2.69 | 3.67 |
| Fast weights, RLS + bank | 1.82 | 4.06 | 2.67 | 3.56 |
| Fast weights, RLS, untrained features | 2.44 | 4.88 | 3.35 | 4.28 |

## Sleep
One day of the unseen kinds is consolidated into the slow weights, with replay of older flights. Each cell is before → after on the same set of new unseen worlds. The last column checks what sleep cost on the training family.

| Learner | Ice | Bouncy walls | Crosswind | Adapt, first second |
|---|---:|---:|---:|---:|
| GRU, frozen | 2.00 → 2.01 | 3.53 → 3.46 | 2.69 → 2.66 | 2.88 → 2.89 |
| Transformer, frozen | 2.59 → 2.58 | 4.05 → 3.92 | 3.38 → 3.27 | 3.62 → 3.54 |
| Fast weights, Hebbian | 2.05 → 2.01 | 4.15 → 4.10 | 2.86 → 2.81 | 3.26 → 3.19 |
| Fast weights, RLS | 1.74 → 1.72 | 3.89 → 3.86 | 2.56 → 2.56 | 3.06 → 3.05 |

## Drive
The learner's own predictions fly the craft. Miss is the distance from each waypoint on arrival, in metres. Lost is the share of settled arrivals that missed by more than 3 m.

| Pilot | Settled, median | Settled, mean | Lost | First waypoint after a switch | Unseen kind, settled |
|---|---:|---:|---:|---:|---:|
| Truth (knows the numbers) | 0.12 | 0.41 | 0.04 | 0.43 | 0.29 |
| Kalman (knows the form) | 0.11 | 0.36 | 0.03 | 0.44 | 0.28 |
| Kalman + bank | 0.11 | 0.34 | 0.03 | 0.44 | 0.28 |
| No memory (MLP) | 0.44 | 0.74 | 0.04 | 0.80 | 0.52 |
| GRU, frozen | 0.18 | 0.43 | 0.03 | 0.53 | 0.37 |
| Transformer, frozen | 0.53 | 1.45 | 0.15 | 1.28 | 1.85 |
| MLP fine-tuned online | 0.20 | 0.58 | 0.05 | 0.56 | 0.37 |
| Fast weights, Hebbian | 0.15 | 0.34 | 0.02 | 0.35 | 0.33 |
| Fast weights, Hebbian + bank | 0.15 | 0.33 | 0.02 | 0.37 | 0.32 |
| Fast weights, RLS | 0.22 | 0.54 | 0.04 | 0.48 | 0.42 |
| Fast weights, RLS + bank | 0.22 | 0.48 | 0.03 | 0.46 | 0.42 |
| Fast weights, RLS, untrained features | 1.37 | 3.03 | 0.38 | 3.10 | 2.29 |
| Model-free pilot | 1.34 | 1.58 | 0.07 | 1.56 | 1.47 |

## Poke
Adapt with a jittered command: a random jitter against the jitter the learner is least sure about. Scored on a battery of other commands, so it measures what was learned about the world, not about the command taken.

| Learner | Random, first second | Chosen, first second | Random, settled | Chosen, settled |
|---|---:|---:|---:|---:|
| Kalman (knows the form) | 5.09 | 4.21 | 4.42 | 4.36 |
| Fast weights, RLS | 5.99 | 5.65 | 5.56 | 4.94 |

## Transfer: shim-mild
Trained in our world, then dropped into a stand-in for reality with no further training.

| Learner | Cold start, first second | Settled | After a switch, first second | Settled again | Drive miss, median (m) | Drive lost |
|---|---:|---:|---:|---:|---:|---:|
| Kalman (knows the form) | 2.10 | 4.08 | 3.53 | 3.31 | 0.10 | 0.03 |
| Kalman + bank | 2.10 | 4.00 | 3.57 | 3.23 | 0.12 | 0.03 |
| No memory (MLP) | 4.90 | 5.52 | 5.33 | 4.74 | 0.43 | 0.04 |
| MLP fine-tuned online | 2.93 | 3.93 | 4.54 | 3.32 | 0.18 | 0.04 |
| GRU, frozen | 2.16 | 3.23 | 3.09 | 2.68 | 0.18 | 0.03 |
| Transformer, frozen | 2.05 | 3.41 | 3.57 | 2.78 | 0.22 | 0.05 |
| Fast weights, Hebbian | 1.93 | 3.42 | 3.55 | 2.97 | 0.16 | 0.03 |
| Fast weights, Hebbian + bank | 1.93 | 3.42 | 3.51 | 2.91 | 0.16 | 0.02 |
| Fast weights, RLS | 1.82 | 3.06 | 3.23 | 2.61 | 0.17 | 0.03 |
| Fast weights, RLS + bank | 1.82 | 3.06 | 3.21 | 2.57 | 0.17 | 0.03 |
| Fast weights, RLS, untrained features | 3.46 | 3.69 | 3.77 | 3.08 | 1.68 | 0.40 |

## Transfer: mujoco
Trained in our world, then dropped into a stand-in for reality with no further training.

| Learner | Cold start, first second | Settled | After a switch, first second | Settled again | Drive miss, median (m) | Drive lost |
|---|---:|---:|---:|---:|---:|---:|
| Kalman (knows the form) | 0.72 | 2.20 | 3.21 | 3.91 | 0.10 | 0.03 |
| Kalman + bank | 0.72 | 2.19 | 3.12 | 3.80 | 0.10 | 0.04 |
| No memory (MLP) | 4.86 | 5.08 | 5.11 | 5.76 | 0.43 | 0.05 |
| MLP fine-tuned online | 2.83 | 3.26 | 4.23 | 4.20 | 0.16 | 0.03 |
| GRU, frozen | 1.87 | 2.55 | 2.83 | 3.24 | 0.18 | 0.08 |
| Transformer, frozen | 2.10 | 3.12 | 3.47 | 3.72 | 0.62 | 0.20 |
| Fast weights, Hebbian | 1.63 | 2.73 | 3.20 | 3.65 | 0.16 | 0.03 |
| Fast weights, Hebbian + bank | 1.63 | 2.73 | 3.17 | 3.60 | 0.15 | 0.02 |
| Fast weights, RLS | 1.47 | 2.43 | 2.98 | 3.46 | 0.21 | 0.03 |
| Fast weights, RLS + bank | 1.47 | 2.43 | 2.97 | 3.44 | 0.21 | 0.03 |
| Fast weights, RLS, untrained features | 3.80 | 3.06 | 3.57 | 4.04 | 1.73 | 0.43 |
