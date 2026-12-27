# So101Reach-v0: SAC and TD3

Written by `so101-rl-report` on 2026-12-23 21:22 from 7 runs (--tag sweep:probe-algo): env `So101Reach-v0`, envs 1, device cpu; so101-rl 805a788.

## What differs

- `algo`: sac, td3
- `seed`: 0, 1, 2
- `steps`: 300000, 60000

## Seed groups

Runs that differ only in their seed. With at least 3 seeds: the interquartile mean (IQM) over the seeds and a 95 % bootstrap interval (rliable's recommendations for few runs). With fewer the numbers are "not conclusive": a single seed says little about a setting.

| Group | Seeds | Benchmark success, IQM [95 % CI] | Steps to 90 % eval success, IQM [95 % CI] | Median final distance | Wall time (mean) | Env steps/s |
|---|---|---|---|---|---|---|
| `algo=sac, steps=300000` | 0 | 91 %, not conclusive (1 seed) | 240k | 0.78 cm | 46.2 min | 108 |
| `algo=sac, steps=60000` | 0, 1, 2 | 21 % [14, 26] | 0 of 3 seeds reached it | 3.58 cm | 10.9 min | 92 |
| `algo=td3, steps=60000` | 0, 1, 2 | 8 % [2, 11] | 0 of 3 seeds reached it | 5.25 cm | 10.3 min | 97 |

### Which group is better

The probability that a run of X has a higher benchmark success than a run of Y (0.5: no difference), with a 95 % bootstrap interval. Only an interval that excludes 0.5 is a difference.

| X | Y | P(X > Y) [95 % CI] | Reading |
|---|---|---|---|
| `algo=sac, steps=60000` | `algo=td3, steps=60000` | 1.00 [1.00, 1.00] | algo=sac, steps=60000 is better |

## Runs

Benchmark: 100 held-out episodes per run (`so101-rl-eval`, the best model unless marked final). Steps to 90 %: the first training evaluation (10 episodes) at 90 % or more.

| Run | Group | Seed | Benchmark success [95 % Wilson] | Median final distance | Steps to 90 % | Wall time | Env steps/s | Status |
|---|---|---|---|---|---|---|---|---|
| reach-sac-s0-300k | `algo=sac, steps=300000` | 0 | 91 % [84, 95] | 0.78 cm | 240k | 46.2 min | 108 | validated |
| probe-algo-sac-s0 | `algo=sac, steps=60000` | 0 | 23 % [16, 32] | 3.58 cm | not reached | 10.9 min | 92 | trained |
| probe-algo-sac-s1 | `algo=sac, steps=60000` | 1 | 14 % [9, 22] | 4.85 cm | not reached | 10.8 min | 92 | trained |
| probe-algo-sac-s2 | `algo=sac, steps=60000` | 2 | 26 % [18, 35] | 3.12 cm | not reached | 11.0 min | 91 | trained |
| probe-algo-td3-s0 | `algo=td3, steps=60000` | 0 | 11 % [6, 19] | 5.25 cm | not reached | 10.3 min | 97 | trained |
| probe-algo-td3-s1 | `algo=td3, steps=60000` | 1 | 10 % [6, 17] | 5.23 cm | not reached | 10.5 min | 96 | trained |
| probe-algo-td3-s2 | `algo=td3, steps=60000` | 2 | 2 % [1, 7] | 6.97 cm | not reached | 10.2 min | 98 | trained |

## Plots

![Eval success vs env steps](eval_success.png)

![Eval success vs wall time](success_vs_time.png)

![Final distance per benchmark episode](final_distance.png)

## Goal maps

![Goal map of reach-sac-s0-300k](goal_maps/reach-sac-s0-300k.png)

![Goal map of probe-algo-sac-s0](goal_maps/probe-algo-sac-s0.png)

![Goal map of probe-algo-sac-s1](goal_maps/probe-algo-sac-s1.png)

![Goal map of probe-algo-sac-s2](goal_maps/probe-algo-sac-s2.png)

![Goal map of probe-algo-td3-s0](goal_maps/probe-algo-td3-s0.png)

![Goal map of probe-algo-td3-s1](goal_maps/probe-algo-td3-s1.png)

![Goal map of probe-algo-td3-s2](goal_maps/probe-algo-td3-s2.png)

## Conclusion

_To fill in: what the experiment showed, and what to try next._
