# rung1, quick preset sizes, 400 training steps, seed 0

The quick preset's sizes with every learner trained for 400 steps. It shows the pipeline working. It is not a result.

Prediction scores are the gap between predicted and true acceleration (m/s² on rung 0, the same scaled units later). Lower is better, 0 is perfect.

## Adapt
A switch between two worlds from the training family.

| Learner | First second after switch | Settled (3 to 6 s) | Ticks to get under 0.5 |
|---|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0 |
| Kalman (knows the form) | 1.05 | 0.14 | 10 |
| Kalman + bank | 1.05 | 0.14 | 10 |
| No memory (MLP) | 3.78 | 3.30 | – |
| GRU, frozen | 1.39 | 1.07 | – |
| Transformer, frozen | 2.20 | 1.32 | – |
| MLP fine-tuned online | 2.73 | 1.42 | – |
| Fast weights, Hebbian | 1.65 | 0.91 | – |
| Fast weights, Hebbian + bank | 1.65 | 0.92 | – |
| Fast weights, RLS | 1.37 | 0.46 | 56 |
| Fast weights, RLS + bank | 1.38 | 0.47 | 56 |
| Fast weights, RLS, untrained features | 2.19 | 1.32 | – |

## Remember
Three worlds in rotation. Each stay (5 s) is longer than the transformer's context (3.2 s).

| Learner | First visit, first second | Revisit, first second | Saving |
|---|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0.00 |
| Kalman (knows the form) | 1.13 | 1.19 | -0.06 |
| Kalman + bank | 1.13 | 0.96 | 0.17 |
| No memory (MLP) | 2.79 | 3.80 | -1.01 |
| GRU, frozen | 1.38 | 1.49 | -0.11 |
| Transformer, frozen | 2.28 | 2.33 | -0.05 |
| MLP fine-tuned online | 2.99 | 3.13 | -0.13 |
| Fast weights, Hebbian | 2.06 | 2.05 | 0.01 |
| Fast weights, Hebbian + bank | 2.05 | 1.95 | 0.10 |
| Fast weights, RLS | 1.65 | 1.64 | 0.01 |
| Fast weights, RLS + bank | 1.66 | 1.51 | 0.15 |
| Fast weights, RLS, untrained features | 2.26 | 2.40 | -0.14 |

What the banks did in that test, per stream (8 switches, 3 worlds, 6 revisits):

| Learner | Surprises | Worlds stored | Recalls |
|---|---:|---:|---:|
| Kalman + bank | 8.0 | 3.0 | 6.0 |
| Fast weights, Hebbian + bank | 16.4 | 6.0 | 4.9 |
| Fast weights, RLS + bank | 12.3 | 6.0 | 3.4 |

## Extrapolate
Home, then a kind of world never trained on (seconds 5 to 10 of the stay), then home again.

| Learner | Crosswind | Skewed thrust | Thrust twists | Back home, first second |
|---|---:|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0.00 | 0.00 |
| Kalman (knows the form) | 0.14 | 1.60 | 1.10 | 1.33 |
| Kalman + bank | 0.14 | 1.57 | 1.10 | 0.97 |
| No memory (MLP) | 4.61 | 4.86 | 3.82 | 3.74 |
| GRU, frozen | 1.02 | 1.41 | 1.15 | 1.44 |
| Transformer, frozen | 1.49 | 1.82 | 1.52 | 2.15 |
| MLP fine-tuned online | 1.37 | 1.61 | 1.44 | 2.86 |
| Fast weights, Hebbian | 0.79 | 1.01 | 0.84 | 1.69 |
| Fast weights, Hebbian + bank | 0.81 | 1.03 | 0.87 | 1.50 |
| Fast weights, RLS | 0.41 | 0.47 | 0.42 | 1.48 |
| Fast weights, RLS + bank | 0.41 | 0.47 | 0.43 | 1.27 |
| Fast weights, RLS, untrained features | 1.19 | 1.34 | 1.33 | 2.34 |

## Sleep
One day of the unseen kinds is consolidated into the slow weights, with replay of older flights. Each cell is before → after on the same set of new unseen worlds. The last column checks what sleep cost on the training family.

| Learner | Crosswind | Skewed thrust | Thrust twists | Adapt, first second |
|---|---:|---:|---:|---:|
| GRU, frozen | 1.04 → 1.00 | 1.45 → 1.39 | 1.11 → 1.07 | 1.39 → 1.36 |
| Transformer, frozen | 1.49 → 1.28 | 1.80 → 1.58 | 1.47 → 1.32 | 2.20 → 2.04 |
| Fast weights, Hebbian | 0.81 → 0.78 | 1.03 → 0.98 | 0.85 → 0.81 | 1.65 → 1.62 |
| Fast weights, RLS | 0.41 → 0.41 | 0.47 → 0.45 | 0.42 → 0.42 | 1.37 → 1.37 |

## Drive
The learner's own predictions fly the craft. Miss is the distance from each waypoint on arrival, in metres. Lost is the share of settled arrivals that missed by more than 3 m.

| Pilot | Settled, median | Settled, mean | Lost | First waypoint after a switch | Unseen kind, settled |
|---|---:|---:|---:|---:|---:|
| Truth (knows the numbers) | 0.10 | 0.21 | 0.01 | 0.22 | 0.25 |
| Kalman (knows the form) | 0.10 | 0.67 | 0.01 | 0.53 | 0.24 |
| Kalman + bank | 0.10 | 0.67 | 0.01 | 0.53 | 0.24 |
| No memory (MLP) | 0.43 | 0.72 | 0.02 | 0.77 | 1.38 |
| GRU, frozen | 0.17 | 0.28 | 0.01 | 0.30 | 0.34 |
| Transformer, frozen | 0.65 | 8.34 | 0.38 | 7.93 | 9.46 |
| MLP fine-tuned online | 0.14 | 0.61 | 0.02 | 0.57 | 7.40 |
| Fast weights, Hebbian | 0.13 | 0.26 | 0.00 | 0.36 | 0.33 |
| Fast weights, Hebbian + bank | 0.13 | 0.26 | 0.00 | 0.36 | 0.35 |
| Fast weights, RLS | 0.13 | 0.21 | 0.00 | 0.31 | 0.28 |
| Fast weights, RLS + bank | 0.13 | 0.21 | 0.00 | 0.31 | 0.28 |
| Fast weights, RLS, untrained features | 1.79 | 13.74 | 0.42 | 14.18 | 21.36 |
| Model-free pilot | 1.39 | 1.47 | 0.05 | 1.66 | 1.56 |

## Poke
Adapt with a jittered command: a random jitter against the jitter the learner is least sure about. Scored on a battery of other commands, so it measures what was learned about the world, not about the command taken.

| Learner | Random, first second | Chosen, first second | Random, settled | Chosen, settled |
|---|---:|---:|---:|---:|
| Kalman (knows the form) | 1.33 | 1.24 | 0.16 | 0.15 |
| Fast weights, RLS | 2.81 | 2.33 | 1.00 | 0.90 |

## Transfer: shim-mild
Trained in our world, then dropped into a stand-in for reality with no further training.

| Learner | Cold start, first second | Settled | After a switch, first second | Settled again | Drive miss, median (m) | Drive lost |
|---|---:|---:|---:|---:|---:|---:|
| Kalman (knows the form) | 1.77 | 1.53 | 2.17 | 1.67 | 0.09 | 0.10 |
| Kalman + bank | 1.77 | 1.44 | 2.41 | 1.48 | 0.09 | 0.08 |
| No memory (MLP) | 4.41 | 3.24 | 3.56 | 3.34 | 0.50 | 0.02 |
| MLP fine-tuned online | 2.72 | 1.71 | 2.81 | 1.70 | 0.18 | 0.02 |
| GRU, frozen | 2.03 | 1.68 | 1.94 | 1.64 | 0.19 | 0.01 |
| Transformer, frozen | 1.90 | 1.65 | 2.29 | 1.60 | 0.18 | 0.01 |
| Fast weights, Hebbian | 1.93 | 1.40 | 1.98 | 1.37 | 0.14 | 0.01 |
| Fast weights, Hebbian + bank | 1.93 | 1.42 | 1.98 | 1.40 | 0.14 | 0.01 |
| Fast weights, RLS | 1.72 | 1.06 | 1.66 | 1.06 | 0.09 | 0.01 |
| Fast weights, RLS + bank | 1.72 | 1.08 | 1.66 | 1.07 | 0.10 | 0.01 |
| Fast weights, RLS, untrained features | 3.48 | 1.52 | 2.19 | 1.62 | 2.37 | 0.46 |

## Transfer: mujoco
Trained in our world, then dropped into a stand-in for reality with no further training.

| Learner | Cold start, first second | Settled | After a switch, first second | Settled again | Drive miss, median (m) | Drive lost |
|---|---:|---:|---:|---:|---:|---:|
| Kalman (knows the form) | 0.67 | 0.23 | 0.97 | 0.24 | 0.12 | 0.01 |
| Kalman + bank | 0.67 | 0.23 | 0.97 | 0.24 | 0.12 | 0.01 |
| No memory (MLP) | 4.11 | 3.12 | 3.35 | 3.14 | 0.45 | 0.02 |
| MLP fine-tuned online | 2.37 | 1.24 | 2.68 | 1.34 | 0.15 | 0.02 |
| GRU, frozen | 1.62 | 1.00 | 1.36 | 0.99 | 0.18 | 0.00 |
| Transformer, frozen | 1.67 | 1.30 | 2.11 | 1.20 | 0.35 | 0.27 |
| Fast weights, Hebbian | 1.42 | 0.76 | 1.67 | 0.86 | 0.13 | 0.02 |
| Fast weights, Hebbian + bank | 1.42 | 0.76 | 1.67 | 0.88 | 0.14 | 0.02 |
| Fast weights, RLS | 1.10 | 0.42 | 1.40 | 0.43 | 0.12 | 0.00 |
| Fast weights, RLS + bank | 1.10 | 0.43 | 1.40 | 0.44 | 0.12 | 0.00 |
| Fast weights, RLS, untrained features | 3.81 | 1.27 | 2.17 | 1.17 | 2.91 | 0.48 |
