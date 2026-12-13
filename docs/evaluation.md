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

Where in the goal space a policy fails (a map over radius × height × angle) is a separate issue, split off #18.
