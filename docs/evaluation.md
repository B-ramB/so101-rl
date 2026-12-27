# Evaluation: `so101-rl-eval`

Gives every trained policy the same exam: a fixed, held-out set of episodes, with a 95 % interval on the success rate,
stored in the run folder. Use it to rank runs and to decide whether a policy is good enough for the real arm.

```bash
uv run so101-rl-eval runs/<name>                      # best model, 100 episodes
uv run so101-rl-eval runs/a runs/b runs/c --final     # final models, one row per run
uv run so101-rl-train --benchmark 100                 # the default: benchmark at the end of training
```

```
run                model  N      success [95 % interval]   validated  distance cm mean/median/p90  steps to success  smoothness  safety steps
reach-sac-s0-300k  best   100    94.0 % [87.5, 97.2]       yes        0.90 / 0.75 / 1.59           15.2              0.082       held 0, joint_limit 405, contact 0
```

## Why a benchmark

During training, `EvalCallback` runs 10 episodes per evaluation (see [training.md](training.md)). That is enough to see
whether a run learns, not to judge it:

- 10 episodes move in steps of 10 %, and 10/10 only says the true success rate is somewhere in 72–100 %.
- `best/best_model.zip` is picked on the same 10 episodes it is then scored on, so "best" is optimistic. On the 300k
  SAC run the final model actually scores higher on the benchmark than the "best" one (below).

The benchmark runs 100 fresh episodes, on seeds no other part of so101-rl uses, in the env the run trained on.

## Protocol

| | |
|---|---|
| Episodes | 100 by default (`--episodes N`) |
| Seeds | 20 000 … 20 000 + N − 1 (`--seed0`); a seed fixes the goal and the start pose, so every run gets the same episodes |
| Model | `best/best_model.zip` by default (the final `model.zip` when there is none); `--final` for `model.zip` |
| Env | the run's env id and env kwargs, and the safety limits **it trained with** (from config.json, not today's safety.json), plus the task's eval-only env kwargs |
| Actions | deterministic (`predict(obs, deterministic=True)`), on the CPU: the same model gives the same numbers |

Seeds never overlap between uses:

| Use | Seeds |
|---|---|
| Training envs and the algorithm | `--seed` (default 0) |
| EvalCallback | seed + 10 000 |
| Rerun rollouts after each evaluation | 1000, 1001, 1002 |
| Benchmark | 20 000 … 20 000 + N − 1 |

## What is measured

What a benchmark measures comes from the task's `EvalSpec` (below). Every task gets the generic metrics; reach adds its
own. The env reports the raw values in `info`; the spec turns them into numbers per episode.

| Metric | Unit | How | Summary |
|---|---|---|---|
| `success` | | `info[success]` of the last step (reach: `is_success`, the tip within `success_m` = 2 cm) | rate, 95 % interval |
| `reward` | | sum of the episode's rewards | mean, median |
| `length` | steps | steps in the episode (reach: always 120) | mean |
| `smoothness` | | mean ‖aₜ − aₜ₋₁‖ of the actions: 0 for a constant action | mean, max |
| `<key>_steps` | steps | steps with the safety flag `info[key]` set, per key in the spec's `safety` | mean, max; and in `safety`: episodes with any, total steps |
| **reach** | | | |
| `final_distance` | m | tip to goal after the last step (`info["distance"]`) | mean, median, p90, max |
| `steps_to_success` | steps | first step with the tip within `success_m` (0: it started there); empty if never | mean, median, max over the episodes that got there |
| `time_in_zone` | fraction | the share of steps with the tip within `success_m` | mean |
| `max_joint_speed` | rad/s | the fastest any arm joint moved in one step (`info["joint_speed"]`, max \|Δq\| / Δt on the sim clock) | mean, max |
| `held_steps` | steps | the step was held at the workspace boundary (`info["held"]`) | |
| `joint_limit_steps` | steps | a target was clamped at a soft joint limit: the policy pushed against it (`info["joint_limit"]`) | |
| `contact_steps` | steps | the arm touched the table (`info["contact"]`) | |
| `goal_x`, `goal_y`, `goal_z` | m | the episode's goal | per episode only |

`steps_to_success` can count more episodes than `success`: an episode that got within 2 cm and drifted out again has a
step to success but no success at the end.

## The interval and "validated"

The success rate comes with its 95 % [Wilson interval](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval):
where the true rate probably is, given what N episodes showed. Unlike the textbook p ± 1.96·√(p(1−p)/N) it stays inside
0–100 % and is not zero-width at 0 % or 100 %. Two runs differ only when their intervals hardly overlap.

A policy is **validated** (reach) when its success rate is at least 90 % **and** the lower bound of its interval is
at least 85 %. At N = 100 the lower bound decides: **92/100 is the least that validates.**

| Successes / 100 | 95 % interval | Validated |
|---|---|---|
| 100 | 96.3 – 100 % | yes |
| 95 | 88.8 – 97.8 % | yes |
| 92 | 85.0 – 95.9 % | yes |
| 91 | 83.8 – 95.2 % | no |
| 90 | 82.6 – 94.5 % | no |

The "≥ 90 %" rule matters at larger N: 890/1 000 has a lower bound of 87 % but is not validated.

## Files

```
runs/<name>/
├── eval/benchmark_<which>.csv   one row per episode: episode, seed, success, every metric above
├── eval/benchmark_<which>.json  the summary (below)
└── config.json                  the same summary under "benchmark": {"<which>": ...}
```

`<which>` is `best` or `final`. The summary holds the model file and its sha256, the env id, the spec (with any
overrides), N and the seeds, `success` (`rate`, `successes`, `ci95`), `metrics` (the statistics per metric, with
units), `safety` (per key: episodes with any, total steps), `validated` and the thresholds, env steps, wall time,
date, git commits and package versions.

A run is **not benchmarked again** while its stored summary still matches: the same model file (by hash), episodes,
first seed, spec and code commits; the row then says `(cached)`. `--force` reruns. Uncommitted code (a `-dirty`
commit) always reruns, since it may have changed.

## `so101-rl-eval`

| Flag | Default | |
|---|---|---|
| `runs` | | one or more run folders; one row each |
| `--best` / `--final` | best (final when there is none) | which model |
| `--episodes` | the task's (100) | N |
| `--seed0` | the task's (20 000) | the first seed |
| `--spec-kwargs` | `{}` | override fields of the task's `EvalSpec` as JSON for this call (below) |
| `--json` | off | print the summaries as a JSON list instead of the table |
| `--force` | off | run even when a matching benchmark is stored |
| `--grid` | off | the goal map instead of the benchmark ([below](#goal-map-so101-rl-eval---grid)) |
| `--view` / `--save <rrd>` | off | with `--grid`: the maps in the Rerun viewer / in a file |

Ctrl+C stops between runs: finished runs keep their files, the run in progress writes nothing. The exit code is 1 when
a run could not be benchmarked (e.g. no config.json).

`so101-rl-train --benchmark N` (default 100, `0` = off) benchmarks the best model at the end of training, also after
Ctrl+C, which is when it is most useful. A second Ctrl+C skips only the benchmark and prints the command to run it later.

From Python:

```python
from so101_rl.evaluate import benchmark

result = benchmark("runs/<name>", "best", episodes=100)
result.summary["success"]        # {"rate": 0.94, "successes": 94, "ci95": [0.875, 0.972], ...}
result.rows[0]["final_distance"] # per episode
```

`so101_rl.evaluate.run_episodes(env, policy, resets)` takes any observation → action function, so a scripted policy or
another RL library's model is benchmarked the same way; `load_policy` is the only Stable-Baselines3 step.

## Per task: `EvalSpec`

Each task defines an `EvalSpec` (`so101_rl/evalspec.py`) next to its env and registers it in `so101_rl/envs/__init__.py`;
reach's is `EVAL_SPEC` at the end of `so101_rl/envs/reach.py`:

| Field | Meaning | Reach |
|---|---|---|
| `name`, `version` | identify the spec in every result; bump `version` when a change alters the numbers | `reach`, 1 |
| `episodes`, `seed0` | defaults for N and the first seed | 100, 20 000 |
| `success` | the `info` key of the last step that decides success | `is_success` |
| `env_kwargs` | eval-only env kwargs over the run's own | none |
| `metrics` | the task's metrics: `Metric(fn, unit, stats)`, `fn` a function of the `Episode` | above |
| `safety` | boolean `info` keys counted per episode | `held`, `joint_limit`, `contact` |
| `validated` | `Thresholds(min_success, min_lower)`, or None | 0.90, 0.85 |

A new task (e.g. Lift, #8) reports its raw values in `info`, defines its spec and registers it:

```python
# so101_rl/envs/lift.py
EVAL_SPEC = EvalSpec(
    name="lift",
    success="is_lifted",
    safety=("held", "contact"),
    metrics={"final_height": Metric(lambda ep: ep.last("box_height"), "m", ("mean", "median"))},
    validated=Thresholds(min_success=0.8, min_lower=0.7),
)

# so101_rl/envs/__init__.py
register_eval_spec("So101Lift-v0", "so101_rl.envs.lift:EVAL_SPEC")
```

The benchmark code needs no change. An env without a spec gets a generic one (reward, length, smoothness, and
`is_success` if the env reports it), never validated, with a warning.

`--spec-kwargs` overrides `episodes`, `seed0`, `success`, `env_kwargs` (merged), `safety` or `validated` (merged) for one
call, e.g. a stricter reach:

```bash
uv run so101-rl-eval runs/<name> --spec-kwargs '{"env_kwargs": {"success_m": 0.01}}'
```

The override is written into the summary and is part of the cache key, so results with different settings never mix.
The run's own files keep one benchmark per model: an override replaces the stored one.

## Goal map: `so101-rl-eval --grid`

The benchmark says *how good* a policy is; it does not say *where* it fails. Random goals mix easy and hard regions,
so a policy that misses every goal low and far out can still score 90 %. The goal map runs one episode per goal of a
regular grid over the training goals instead, and shows where the misses are: what to train on next, and which goals
are worth trying on the real arm.

```bash
uv run so101-rl-eval runs/<name> --grid                     # best model (final when there is none)
uv run so101-rl-eval runs/a runs/b --grid --view            # the maps side by side in Rerun
uv run so101-rl-eval runs/<name> --grid --save map.rrd      # the same as a file
uv run so101-rl-eval runs/<name> --grid --spec-kwargs '{"grid": {"radius": [0.2, 0.4, 9]}}'   # a finer radius
```

| | |
|---|---|
| Goals | a grid around the base's z axis: 5 radii × 4 heights × 5 angles = 100 goals (reach) |
| Start pose | the same for every goal: each episode resets with seed 20 000 and `options={"goal": goal}`; the env draws the start pose from the seed before it takes the goal |
| Policy, env | as the benchmark: the best model by default (`--final`), the run's env kwargs and the safety limits it trained with, deterministic actions |
| Reachable | a grid goal is tested only when it is inside the goal region and within `success_m` of one of 50 000 goals drawn as in training (`sample_goal`, seed 30 000): goals like the ones it trained on. The others are grey in the map and not counted as failures |

Reach's grid is the 1st–99th percentile of 50 000 training goals in each direction, rounded inwards:

| Axis | Training goals, 1st–99th percentile | Grid |
|---|---|---|
| radius (from the base's z axis) | 0.128–0.445 m | 0.14, 0.215, 0.29, 0.365, 0.44 m |
| height (above the table) | 0.054–0.503 m | 0.06, 0.20, 0.34, 0.48 m |
| angle (atan2(y, x)) | −64.7° to 64.6° | −64°, −32°, 0°, 32°, 64° |

Training goals are the tip positions of random joint poses, so they are not uniform in space: close and low (radius
under 0.2 m, height under 0.2 m) they are rare, and some grid goals there are left out although the arm reaches them.
"Reachable" means "like the training goals", not "inside the arm's workspace".

Files, next to the benchmark's, cached the same way (same model, grid, spec and committed code; `--force` reruns):

```
runs/<name>/eval/
├── goal_map_<which>.csv    one row per grid goal: cell, radius, height, angle, goal_x/y/z, reachable, every metric
├── goal_map_<which>.json   the grid, counts, success over the tested goals (Wilson interval), distances, seeds, commits
└── goal_map_<which>.png    success and median final distance over radius × height, each cell over its 5 angles
```

The PNG has two panels: in each cell the tested goals reached (e.g. `4/5`) and their median final distance in cm, on a
fixed 0–5 cm scale so maps of different runs compare directly. Grey cells have no tested goal. In Rerun (`--view`,
`--save`) every grid goal is a point beside the arm at home: green reached, amber missed by less than 5 cm, red missed
by more, grey not tested, each labelled with its final distance.

A task sets its grid in its `EvalSpec` (`grid=GoalGrid(radius=(lo, hi, n), height=..., angle=..., start_seed=...)`,
angles in radians) and, optionally, `grid_filter(env, goals) -> mask`. `--spec-kwargs '{"grid": {...}}'` changes it
for one call, merged into the task's grid; a task without a grid gets a clear error from `--grid`.

### The map of the 300k SAC run

`reach-sac-s0-300k`, retrained on Linux (CPU, 2026-12-23) with the command of
[training.md](training.md#results-so101reach-v0): its best model scores 91 % [83.8, 95.2] on the benchmark (the final
one 92 % [85.0, 95.9], validated). On the map:

![Goal map of reach-sac-s0-300k](images/goal_map_reach-sac-s0-300k.png)

- **52 of the 64 tested goals reached (81 % [70.0, 88.9])**, less than the benchmark's 91 %: the grid gives the edges of
  the training goals as much weight as the middle, where random goals crowd.
- **The middle is solid:** radius 29–36.5 cm at heights 20–34 cm, 20 of 20.
- **It fails at the edges**, and every miss is a near miss (2.3–3.7 cm): close and high (radius 14–21.5 cm at 48 cm
  height: 5 of 10 reached), low (6 cm: 14 of 20), mostly at the extreme angles (8 of the 12 misses at ±64°) and far out
  (radius 44 cm, 6 cm high: 3 of 5). 4 of the 12 misses had been within 2 cm and drifted out again.
- What to try next: more training goals at the edges (a goal sampler that is uniform in space instead of in joint
  space), or a longer run. For the real arm (#6), goals in the solid middle are the fair first test.

## Results: So101Reach-v0

The runs of [training.md](training.md#results-so101reach-v0), benchmarked on an Apple M5 Pro (2026-12-13):

| Run | Model | Success [95 % interval] | Validated | Final distance cm (mean / median / p90) | Joint-limit steps | EvalCallback said |
|---|---|---|---|---|---|---|
| full, 300k | best (270k) | 94 % [87.5, 97.2] | yes | 0.90 / 0.75 / 1.59 | 405 in 7 episodes | 100 % |
| full, 300k | final | 97 % [91.5, 99.0] | yes | 0.85 / 0.75 / 1.35 | 203 in 4 episodes | 100 % |
| probe, 60k | best | 29 % [21.0, 38.5] | no | 3.27 / 3.03 / 5.45 | 724 in 12 episodes | 50 % |

- The 300k run is validated with either model; the 90 %+ it reached in training is inside both intervals. The final
  model scored a little higher than the "best" one, which was picked on 10 episodes: the intervals overlap, so the two
  are not shown to differ, but "best" is not better.
- Where it fails: every miss is a near miss, 2.0–4.3 cm, and most are far out at the edge of reach (goal radius
  ≥ 0.39 m: 4 of the best model's 6 misses, all 3 of the final model's). Both models miss the same low, far goal
  (radius 0.44 m, height 0.08 m). 4 of the best model's misses had been within 2 cm and drifted out again before the
  end; the final model holds better. Pushing a joint against its soft limit is not what makes it miss: 2 of the 6.
- No run touched the table; only the probe was held at the workspace boundary.
- **Speed:** 100 episodes (12 000 env steps) take about 2.5 s on the CPU.

Where in the goal space a policy fails: the [goal map](#goal-map-so101-rl-eval---grid).
