# rung0, pieces preset, seed 0

Pieces preset: the looped core, the diagonal local rule and the sparse low-bit blocks beside their plain counterparts, at quick-preset size.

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
| Looped core, 3 loops | 0.91 | 0.42 | 16 |
| Looped core, halting | 0.89 | 0.43 | 12 |
| MLP fine-tuned online | 2.14 | 1.05 | – |
| Fast weights, Hebbian | 1.16 | 0.70 | – |
| Fast weights, Hebbian + bank | 1.16 | 0.71 | – |
| Fast weights, diagonal rule | 1.17 | 0.61 | – |
| Fast weights, diagonal rule + bank | 1.17 | 0.62 | – |
| Fast weights, RLS | 1.07 | 0.32 | 27 |
| Fast weights, RLS + bank | 1.07 | 0.33 | 30 |
| Fast weights, RLS, untrained features | 1.40 | 0.35 | 54 |
| Fast weights, RLS, sparse blocks | 1.19 | 0.41 | 30 |
| Fast weights, RLS, sparse blocks + bank | 1.19 | 0.41 | 30 |
| Fast weights, RLS, ternary blocks | 1.26 | 0.43 | 34 |
| Fast weights, RLS, ternary blocks + bank | 1.26 | 0.45 | 34 |

Passes per tick used by the looped cores: Looped core, 3 loops 3.00, Looped core, halting 2.83.

## Remember
Three worlds in rotation. Each stay (5 s) is longer than the transformer's context (3.2 s).

| Learner | First visit, first second | Revisit, first second | Saving |
|---|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0.00 |
| Kalman (knows the form) | 1.11 | 1.03 | 0.08 |
| Kalman + bank | 1.11 | 0.89 | 0.22 |
| No memory (MLP) | 3.14 | 3.37 | -0.23 |
| GRU, frozen | 1.15 | 1.16 | -0.00 |
| Looped core, 3 loops | 1.16 | 1.14 | 0.02 |
| Looped core, halting | 1.15 | 1.11 | 0.04 |
| MLP fine-tuned online | 2.83 | 2.72 | 0.10 |
| Fast weights, Hebbian | 1.54 | 1.51 | 0.04 |
| Fast weights, Hebbian + bank | 1.56 | 1.43 | 0.12 |
| Fast weights, diagonal rule | 1.59 | 1.56 | 0.02 |
| Fast weights, diagonal rule + bank | 1.57 | 1.43 | 0.15 |
| Fast weights, RLS | 1.40 | 1.34 | 0.06 |
| Fast weights, RLS + bank | 1.41 | 1.21 | 0.20 |
| Fast weights, RLS, untrained features | 1.82 | 1.76 | 0.06 |
| Fast weights, RLS, sparse blocks | 1.54 | 1.48 | 0.07 |
| Fast weights, RLS, sparse blocks + bank | 1.54 | 1.35 | 0.18 |
| Fast weights, RLS, ternary blocks | 1.62 | 1.55 | 0.08 |
| Fast weights, RLS, ternary blocks + bank | 1.62 | 1.45 | 0.18 |

What the banks did in that test, per stream (8 switches, 3 worlds, 6 revisits):

| Learner | Surprises | Worlds stored | Recalls |
|---|---:|---:|---:|
| Kalman + bank | 8.1 | 3.1 | 6.0 |
| Fast weights, Hebbian + bank | 17.7 | 6.0 | 5.2 |
| Fast weights, diagonal rule + bank | 17.1 | 6.0 | 6.0 |
| Fast weights, RLS + bank | 14.0 | 6.0 | 4.3 |
| Fast weights, RLS, sparse blocks + bank | 15.8 | 6.0 | 5.0 |
| Fast weights, RLS, ternary blocks + bank | 16.8 | 6.0 | 5.5 |

## Extrapolate
Home, then a kind of world never trained on (seconds 5 to 10 of the stay), then home again.

| Learner | Crosswind | Tether | Thick water | Back home, first second |
|---|---:|---:|---:|---:|
| Truth (knows the numbers) | 0.00 | 0.00 | 0.00 | 0.00 |
| Kalman (knows the form) | 0.09 | 0.49 | 0.52 | 1.11 |
| Kalman + bank | 0.09 | 0.49 | 0.52 | 0.85 |
| No memory (MLP) | 4.62 | 3.95 | 3.12 | 3.24 |
| GRU, frozen | 0.68 | 0.75 | 0.73 | 1.05 |
| Looped core, 3 loops | 0.63 | 0.58 | 0.49 | 0.93 |
| Looped core, halting | 0.59 | 0.56 | 0.51 | 0.93 |
| MLP fine-tuned online | 0.96 | 1.07 | 1.10 | 2.38 |
| Fast weights, Hebbian | 0.62 | 0.74 | 0.72 | 1.21 |
| Fast weights, Hebbian + bank | 0.63 | 0.77 | 0.75 | 1.10 |
| Fast weights, diagonal rule | 0.54 | 0.72 | 0.66 | 1.28 |
| Fast weights, diagonal rule + bank | 0.55 | 0.74 | 0.67 | 1.08 |
| Fast weights, RLS | 0.29 | 0.32 | 0.49 | 1.13 |
| Fast weights, RLS + bank | 0.29 | 0.33 | 0.49 | 0.93 |
| Fast weights, RLS, untrained features | 0.23 | 0.24 | 0.59 | 1.55 |
| Fast weights, RLS, sparse blocks | 0.36 | 0.37 | 0.55 | 1.29 |
| Fast weights, RLS, sparse blocks + bank | 0.37 | 0.39 | 0.56 | 1.04 |
| Fast weights, RLS, ternary blocks | 0.39 | 0.40 | 0.58 | 1.34 |
| Fast weights, RLS, ternary blocks + bank | 0.41 | 0.42 | 0.59 | 1.14 |

## Drive
The learner's own predictions fly the craft. Miss is the distance from each waypoint on arrival, in metres. Lost is the share of settled arrivals that missed by more than 3 m.

| Pilot | Settled, median | Settled, mean | Lost | First waypoint after a switch | Unseen kind, settled |
|---|---:|---:|---:|---:|---:|
| Truth (knows the numbers) | 0.06 | 0.11 | 0.00 | 0.12 | 0.18 |
| Kalman (knows the form) | 0.06 | 0.11 | 0.00 | 0.13 | 0.18 |
| Kalman + bank | 0.06 | 0.11 | 0.00 | 0.13 | 0.18 |
| No memory (MLP) | 0.34 | 0.35 | 0.00 | 0.34 | 0.94 |
| GRU, frozen | 0.07 | 0.11 | 0.00 | 0.12 | 0.19 |
| Looped core, 3 loops | 0.07 | 0.12 | 0.00 | 0.13 | 0.22 |
| Looped core, halting | 0.07 | 0.11 | 0.00 | 0.13 | 0.21 |
| MLP fine-tuned online | 0.10 | 0.13 | 0.00 | 0.15 | 0.25 |
| Fast weights, Hebbian | 0.08 | 0.12 | 0.00 | 0.12 | 0.19 |
| Fast weights, Hebbian + bank | 0.08 | 0.12 | 0.00 | 0.12 | 0.19 |
| Fast weights, diagonal rule | 0.08 | 0.12 | 0.00 | 0.13 | 0.19 |
| Fast weights, diagonal rule + bank | 0.08 | 0.12 | 0.00 | 0.13 | 0.19 |
| Fast weights, RLS | 0.07 | 0.11 | 0.00 | 0.12 | 0.20 |
| Fast weights, RLS + bank | 0.07 | 0.11 | 0.00 | 0.12 | 0.20 |
| Fast weights, RLS, untrained features | 0.06 | 0.10 | 0.00 | 0.12 | 0.18 |
| Fast weights, RLS, sparse blocks | 0.07 | 0.12 | 0.00 | 0.13 | 0.22 |
| Fast weights, RLS, sparse blocks + bank | 0.07 | 0.12 | 0.00 | 0.13 | 0.22 |
| Fast weights, RLS, ternary blocks | 0.08 | 0.13 | 0.00 | 0.14 | 0.21 |
| Fast weights, RLS, ternary blocks + bank | 0.08 | 0.13 | 0.00 | 0.14 | 0.22 |
| Model-free pilot | 1.47 | 1.56 | 0.03 | 1.65 | 1.63 |

## Poke
Adapt with a jittered command: a random jitter against the jitter the learner is least sure about. Scored on a battery of other commands, so it measures what was learned about the world, not about the command taken.

| Learner | Random, first second | Chosen, first second | Random, settled | Chosen, settled |
|---|---:|---:|---:|---:|
| Kalman (knows the form) | 1.41 | 1.29 | 0.11 | 0.10 |
| Fast weights, RLS | 2.70 | 2.24 | 0.84 | 0.71 |
