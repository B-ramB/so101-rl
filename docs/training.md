# Training: `so101-rl-train`

Trains a policy with [Stable-Baselines3](https://stable-baselines3.readthedocs.io) on an so101-rl env and saves
everything needed to run it again in `runs/<name>/` (git-ignored).

```bash
uv run so101-rl-train                                    # SAC on So101Reach-v0, 300k steps
uv run so101-rl-train --steps 60000 --name probe         # a short probe
uv run so101-rl-train --view                             # watch it learn in Rerun
uv run tensorboard --logdir runs                         # the curves in TensorBoard, http://localhost:6006
```

Ctrl+C stops training and still saves `model.zip`; `config.json` then has `"interrupted": true`. An existing run
folder is never overwritten: pick another `--name`.

At the end (also after Ctrl+C) the best model is benchmarked on 100 held-out episodes, with a 95 % interval on its
success rate: see [evaluation.md](evaluation.md). `--benchmark 0` skips that.

## Options

| Flag | Default | |
|---|---|---|
| `--env` | `So101Reach-v0` | env id; a bare id is looked up in `so101_rl.envs` (the `module:id` form registers it in subprocess workers too) |
| `--algo` | `sac` | `sac`, `td3` or `ppo` |
| `--steps` | 300 000 | env steps, summed over the parallel envs |
| `--n-envs` | 1 (SAC, TD3), 8 (PPO) | parallel envs; more than 1 run in subprocesses (`SubprocVecEnv`) |
| `--env-kwargs` | `{}` | env parameters as JSON, e.g. `'{"action_cost": 0.05}'` (see [reach.md](reach.md#parameters)). `workspace` and `goal_region` take a dict of bounds: `'{"workspace": {"z_min": 0.05}}'` |
| `--algo-kwargs` | `{}` | SB3 algorithm parameters as JSON, e.g. `'{"learning_rate": 0.001, "batch_size": 512}'`. `"action_noise": 0.1` adds Gaussian action noise with that sigma (SAC, TD3) |
| `--name` | `<env>-<algo>-s<seed>-<date>-<time>` | the run folder |
| `--tag` | none | a tag for the registry, repeat for more ([runs.md](runs.md#tags-and-notes)) |
| `--notes` | none | why this run exists |
| `--seed` | 0 | seeds the algorithm and the envs; the eval env uses seed + 10 000 |
| `--device` | `auto` | torch device: `auto` (CUDA if available, else CPU), `cpu`, `cuda`, `mps` |
| `--eval-every` | 10 000 | env steps between evaluations (10 deterministic episodes each) |
| `--eval-episodes` | 10 | deterministic episodes per evaluation |
| `--runs-dir` | `runs/` | where run folders go |
| `--view` | off | open the Rerun viewer and watch the run live ([visualization.md](visualization.md)) |
| `--no-rerun` | off | don't write `rerun.rrd` |
| `--benchmark` | 100 | benchmark the best model on N held-out episodes at the end, also after Ctrl+C; `0` = off ([evaluation.md](evaluation.md)) |

TD3 gets action noise with sigma 0.1 by default: SB3's TD3 has none, and then barely explores.

The soft limits and the workspace come from `so101_config/safety.json`, loaded once before any env is made and passed
to every env, so all of them (and `config.json`) use the same limits. `render_mode` and `limits` cannot be set through
`--env-kwargs`.

## A run folder

```
runs/<name>/
├── model.zip                  the policy at the end (also after Ctrl+C)
├── best/best_model.zip        the best policy by mean eval reward
├── config.json                what was trained, with what, why (tags, notes), its status and the result (below)
├── progress.csv               every logged metric
├── tb/                        TensorBoard events
├── eval/evaluations.npz       every evaluation: rewards, lengths, successes
├── eval/benchmark_<which>.*   the held-out benchmark of the best or final model: per episode (.csv), summary (.json)
├── monitor/<rank>.monitor.csv every training episode: reward, length, is_success, final distance
├── validation/               so101-rl-play --goal runs: {sim,real}_<date>.json and their Rerun recordings, .rrd (runs.md)
├── train.log, sweep.yaml      runs of a sweep: the training output and the sweep file (runs.md)
└── rerun.rrd                  the Rerun recording: curves and fixed-seed rollouts (`uv run rerun runs/<name>/rerun.rrd`)
```

To list all runs with their status, benchmark and real-arm result, see [runs.md](runs.md). To review runs in Rerun (one run, or several compared side by side), see [visualization.md](visualization.md).

`config.json` holds the env id and env kwargs, the algo and algo kwargs, seed, `n_envs`, steps, the eval settings,
the device, the **safety limits used**, package versions, the git commits of so101-rl and so101-core (`-dirty` with
uncommitted changes), and after training a `result` block: steps done, interrupted, wall time, number of
evaluations, best and last mean eval reward and success rate. After a benchmark it also has a `benchmark` block:
the summary per model ([evaluation.md](evaluation.md#files)).

To watch a run's policy in the MuJoCo viewer, through `SafeFollower` as on the real arm: `uv run so101-rl-play
runs/<name>` ([play.md](play.md)).

Load a policy in a Gymnasium env:

```python
import gymnasium as gym
from stable_baselines3 import SAC

model = SAC.load("runs/<name>/best/best_model.zip")
env = gym.make("so101_rl.envs:So101Reach-v0", render_mode="human")
obs, _ = env.reset()
for _ in range(300):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    if truncated:
        obs, _ = env.reset()
```

From Python, `so101_rl.training.train(RunConfig(...))` does the same as the command. It also takes extra SB3
callbacks, extra logger outputs and a callback run after each evaluation, for tools that hook into a run.

## Results: So101Reach-v0

Default settings: SAC (and TD3) with SB3's defaults, 1 env, the env's default reward (see [reach.md](reach.md)), the
package default `safety.json`. The full run, and the 60k probe for SAC and TD3 with 3 seeds each (a sweep,
[runs.md](runs.md#sweeps-so101-rl-sweep)), then one report over all of them:

```bash
uv run so101-rl-train --steps 300000 --name reach-sac-s0-300k --device cpu   # full run
uv run so101-rl-sweep probe-algo.yaml --jobs 3   # name: probe-algo, base: {steps: 60000, device: cpu},
                                                 # grid: {algo: [sac, td3], seed: [0, 1, 2]}
uv run so101-rl-report runs/reach-sac-s0-300k --tag sweep:probe-algo --name reach-results \
    --title "So101Reach-v0: SAC and TD3" --keep
```

Trained on Linux on the CPU (2026-12-23), four runs at a time, so the wall times and steps/s below are slower than for
a run alone.

<!-- so101-rl-report:reach-results -->
_Generated by `so101-rl-report --keep` from [So101Reach-v0: SAC and TD3](results/reach-results/report.md) (2026-12-23); edit the report, not this block._

| Group | Seeds | Benchmark success, IQM [95 % CI] | Steps to 90 % eval success, IQM [95 % CI] | Median final distance | Wall time (mean) | Env steps/s |
|---|---|---|---|---|---|---|
| `algo=sac, steps=300000` | 0 | 91 %, not conclusive (1 seed) | 240k | 0.78 cm | 46.2 min | 108 |
| `algo=sac, steps=60000` | 0, 1, 2 | 21 % [14, 26] | 0 of 3 seeds reached it | 3.58 cm | 10.9 min | 92 |
| `algo=td3, steps=60000` | 0, 1, 2 | 8 % [2, 11] | 0 of 3 seeds reached it | 5.25 cm | 10.3 min | 97 |

![Eval success vs env steps](results/reach-results/eval_success.png)
<!-- /so101-rl-report:reach-results -->

- **SAC reaches the #4 target, ≥ 90 % eval success (tip within 2 cm) in ≤ 300k steps**, with the default reward: no
  tuning was needed. The full run's first evaluation at 90 % came at 240k steps. Each evaluation is only 10 episodes,
  so single evaluations move in steps of 10 % and dip now and then: judge the trend, not one point.
- On the held-out benchmark (100 episodes, [evaluation.md](evaluation.md)) its best model scores **91 % [83.8, 95.2]**
  (one success short of validated) and its final model **92 % [85.0, 95.9]**, validated. Its
  [goal map](evaluation.md#the-map-of-the-300k-sac-run) shows where it misses: at the edges of the training goals.
- At the 60k probe budget every SAC seed scores higher than every TD3 seed (IQM 21 % vs 8 %, P(SAC > TD3) = 1.00 in the
  report), but neither is near 90 %: the probe checks that a change still learns (the nightly check of
  [reports.md](reports.md#the-nightly-regression-check)); it does not rank settings for the full run.
- **One run is not a result.** The same full-run command on an Apple M5 Pro (2026-11-23) first reached 90 % at 130k
  steps and scored 94 % [87.5, 97.2] (best) and 97 % [91.5, 99.0] (final); its probe scored 29 %. Same seed, other
  machine: training on the CPU repeats exactly on one machine, not across machines, and the runs diverge from there.
  Compare settings over 3 or more seeds ([reports.md](reports.md)).

**CPU or GPU:** for these small networks the CPU is faster. An 8 000-step SAC run took 29.5 s on the CPU (271 steps/s)
and 65.3 s on MPS (122 steps/s). `--device auto` uses CUDA when there is one and the CPU otherwise (never MPS), which
is the right choice on a Mac. On the M5 Pro the full run trained at about 260 steps/s alone, the gradient updates
being the bottleneck (the env alone does about 2 900 steps/s).

**Parallel envs:** with `--n-envs 4`, SAC collected about 860 steps/s, but it does one gradient step per 4 env steps
instead of one per step, so it learns less per env step. Whether that is faster to a given success rate is not
measured yet.
