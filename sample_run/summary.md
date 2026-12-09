# rung0, quick preset, seed 0

Quick preset: small batches, about a thousand training steps per learner, one seed. It shows the pipeline working. It is not a result.

Prediction scores are the gap between predicted and true acceleration (m/s² on rung 0, the same scaled units later). Lower is better, 0 is perfect.

## Adapt
A switch between two worlds from the training family.

| Learner | First second after switch | Settled (3 to 6 s) | Ticks to get under 0.5 |
|---|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0 |
| Kalman (knows the form) | 0.91 | 0.10 | 4 |
| Kalman + bank | 0.91 | 0.10 | 4 |
| No memory (MLP) | 3.13 | 2.99 | – |
| GRU, frozen | 1.01 | 0.69 | – |
| Transformer, frozen | 1.16 | 0.61 | 71 |
| MLP fine-tuned online | 2.14 | 1.05 | – |
| Fast weights, Hebbian | 1.16 | 0.70 | – |
| Fast weights, Hebbian + bank | 1.16 | 0.71 | – |
| Fast weights, RLS | 1.07 | 0.32 | 27 |
| Fast weights, RLS + bank | 1.07 | 0.33 | 30 |

## Remember
Three worlds in rotation. Each stay (5 s) is longer than the transformer's context (3.2 s).

| Learner | First visit, first second | Revisit, first second | Saving |
|---|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0.00 |
| Kalman (knows the form) | 1.11 | 1.03 | 0.08 |
| Kalman + bank | 1.11 | 0.89 | 0.22 |
| No memory (MLP) | 3.14 | 3.37 | -0.23 |
| GRU, frozen | 1.15 | 1.16 | -0.00 |
| Transformer, frozen | 1.52 | 1.43 | 0.08 |
| MLP fine-tuned online | 2.83 | 2.72 | 0.10 |
| Fast weights, Hebbian | 1.54 | 1.51 | 0.04 |
| Fast weights, Hebbian + bank | 1.56 | 1.43 | 0.12 |
| Fast weights, RLS | 1.40 | 1.34 | 0.06 |
| Fast weights, RLS + bank | 1.41 | 1.21 | 0.20 |

What the banks did in that test, per stream (8 switches, 3 worlds, 6 revisits):

| Learner | Surprises | Worlds stored | Recalls |
|---|---:|---:|---:|
| Kalman + bank | 8.1 | 3.1 | 6.0 |
| Fast weights, Hebbian + bank | 17.7 | 6.0 | 5.2 |
| Fast weights, RLS + bank | 14.0 | 6.0 | 4.3 |

## Extrapolate
Home, then a kind of world never trained on (seconds 5 to 10 of the stay), then home again.

| Learner | Crosswind | Tether | Thick water | Back home, first second |
|---|---:|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0.00 | 0.00 |
| Kalman (knows the form) | 0.09 | 0.49 | 0.52 | 1.11 |
| Kalman + bank | 0.09 | 0.49 | 0.52 | 0.85 |
| No memory (MLP) | 4.62 | 3.95 | 3.12 | 3.24 |
| GRU, frozen | 0.68 | 0.75 | 0.73 | 1.05 |
| Transformer, frozen | 0.86 | 0.78 | 0.67 | 1.22 |
| MLP fine-tuned online | 0.96 | 1.07 | 1.10 | 2.38 |
| Fast weights, Hebbian | 0.62 | 0.74 | 0.72 | 1.21 |
| Fast weights, Hebbian + bank | 0.63 | 0.77 | 0.75 | 1.10 |
| Fast weights, RLS | 0.29 | 0.32 | 0.49 | 1.13 |
| Fast weights, RLS + bank | 0.29 | 0.33 | 0.49 | 0.93 |

## Sleep
One day of the unseen kinds is consolidated into the slow weights, with replay of older flights. Each cell is before → after on the same set of new unseen worlds. The last column checks what sleep cost on the training family.

| Learner | Crosswind | Tether | Thick water | Adapt, first second |
|---|---:|---:|---:|---:|
| GRU, frozen | 0.64 → 0.62 | 0.77 → 0.75 | 0.71 → 0.70 | 1.01 → 1.01 |
| Transformer, frozen | 0.83 → 0.64 | 0.79 → 0.71 | 0.67 → 0.65 | 1.16 → 1.18 |
| Fast weights, Hebbian | 0.59 → 0.58 | 0.71 → 0.67 | 0.71 → 0.67 | 1.16 → 1.16 |
| Fast weights, RLS | 0.29 → 0.29 | 0.32 → 0.31 | 0.48 → 0.47 | 1.07 → 1.07 |

## Drive
The learner's own predictions fly the craft. Miss is the distance from each waypoint on arrival, in metres. Lost is the share of settled arrivals that missed by more than 3 m.

| Pilot | Settled, median | Settled, mean | Lost | First waypoint after a switch | Unseen kind, settled |
|---|---:|---:|---:|---:|---:|
| Truth (knows the numbers) | 0.06 | 0.11 | 0.00 | 0.12 | 0.18 |
| Kalman (knows the form) | 0.06 | 0.11 | 0.00 | 0.13 | 0.18 |
| Kalman + bank | 0.06 | 0.11 | 0.00 | 0.13 | 0.18 |
| No memory (MLP) | 0.34 | 0.35 | 0.00 | 0.34 | 0.94 |
| GRU, frozen | 0.07 | 0.11 | 0.00 | 0.12 | 0.19 |
| Transformer, frozen | 0.13 | 0.18 | 0.00 | 0.19 | 0.35 |
| MLP fine-tuned online | 0.10 | 0.13 | 0.00 | 0.15 | 0.25 |
| Fast weights, Hebbian | 0.08 | 0.12 | 0.00 | 0.12 | 0.19 |
| Fast weights, Hebbian + bank | 0.08 | 0.12 | 0.00 | 0.12 | 0.19 |
| Fast weights, RLS | 0.07 | 0.11 | 0.00 | 0.12 | 0.20 |
| Fast weights, RLS + bank | 0.07 | 0.11 | 0.00 | 0.12 | 0.20 |
| Model-free pilot | 1.47 | 1.56 | 0.03 | 1.65 | 1.63 |

## Poke
Adapt with a jittered command: a random jitter against the jitter the learner is least sure about. Scored on a battery of other commands, so it measures what was learned about the world, not about the command taken.

| Learner | Random, first second | Chosen, first second | Random, settled | Chosen, settled |
|---|---:|---:|---:|---:|
| Kalman (knows the form) | 1.41 | 1.29 | 0.11 | 0.10 |
| Fast weights, RLS | 2.70 | 2.24 | 0.84 | 0.71 |

## Transfer: shim-mild
Trained in our world, then dropped into a stand-in for reality with no further training.

| Learner | Cold start, first second | Settled | After a switch, first second | Settled again | Drive miss, median (m) | Drive lost |
|---|---:|---:|---:|---:|---:|---:|
| Kalman (knows the form) | 1.20 | 1.46 | 1.88 | 1.37 | 0.06 | 0.07 |
| Kalman + bank | 1.20 | 1.24 | 1.89 | 1.24 | 0.06 | 0.07 |
| No memory (MLP) | 3.92 | 2.93 | 3.09 | 2.81 | 0.30 | 0.01 |
| MLP fine-tuned online | 2.19 | 1.44 | 2.26 | 1.31 | 0.08 | 0.01 |
| GRU, frozen | 1.39 | 1.31 | 1.60 | 1.33 | 0.08 | 0.01 |
| Transformer, frozen | 1.24 | 1.18 | 1.63 | 1.17 | 0.13 | 0.01 |
| Fast weights, Hebbian | 1.39 | 1.16 | 1.53 | 1.10 | 0.08 | 0.01 |
| Fast weights, Hebbian + bank | 1.39 | 1.18 | 1.55 | 1.14 | 0.08 | 0.01 |
| Fast weights, RLS | 1.23 | 0.83 | 1.24 | 0.80 | 0.06 | 0.01 |
| Fast weights, RLS + bank | 1.23 | 0.84 | 1.25 | 0.81 | 0.06 | 0.01 |

## Transfer: shim
Trained in our world, then dropped into a stand-in for reality with no further training.

| Learner | Cold start, first second | Settled | After a switch, first second | Settled again | Drive miss, median (m) | Drive lost |
|---|---:|---:|---:|---:|---:|---:|
| Kalman (knows the form) | 1.45 | 1.97 | 2.48 | 1.56 | 0.13 | 0.09 |
| Kalman + bank | 1.45 | 1.87 | 2.45 | 1.53 | 0.13 | 0.08 |
| No memory (MLP) | 4.26 | 3.33 | 3.60 | 3.19 | 0.32 | 0.01 |
| MLP fine-tuned online | 2.61 | 2.02 | 2.75 | 1.86 | 0.10 | 0.01 |
| GRU, frozen | 1.81 | 1.80 | 2.04 | 1.80 | 0.11 | 0.01 |
| Transformer, frozen | 1.74 | 1.87 | 2.26 | 1.85 | 0.15 | 0.01 |
| Fast weights, Hebbian | 1.84 | 1.73 | 1.99 | 1.57 | 0.10 | 0.01 |
| Fast weights, Hebbian + bank | 1.84 | 1.73 | 2.02 | 1.62 | 0.10 | 0.01 |
| Fast weights, RLS | 1.60 | 1.07 | 1.40 | 1.00 | 0.09 | 0.01 |
| Fast weights, RLS + bank | 1.60 | 1.08 | 1.42 | 1.01 | 0.09 | 0.01 |
