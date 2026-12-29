# so101-rl

Reinforcement learning for the SO-101 follower arm, built on [so101-core](https://github.com/B-ramB/so101-core)
(setup, units, the MuJoCo sim and the `SafeFollower` safety layer), [Stable-Baselines3](https://stable-baselines3.readthedocs.io)
and [Gymnasium](https://gymnasium.farama.org).

| Command | What it does |
|---|---|
| `uv run so101-fetch-urdfs` | Download or update the SO-101 URDFs and meshes into `so101_config/urdf` |
| `uv run so101-rl-train` | Train a policy (SAC, TD3 or PPO) on an env into `runs/<name>/` ([docs/training.md](docs/training.md)) |
| `uv run so101-rl-train --view` | The same, watching the curves and the arm learn live in Rerun ([docs/visualization.md](docs/visualization.md)) |
| `uv run rerun runs/<name>/rerun.rrd` | Review a run: curves, and the policy reaching the same goals after every evaluation |
| `uv run so101-rl-compare runs/<a> runs/<b> ...` | Compare runs in Rerun: curves overlaid, a table of what differs, the policies side by side |
| `uv run so101-rl-play runs/<name>` | Watch a trained policy reach random goals in the MuJoCo viewer, through `SafeFollower` as on the real arm ([docs/play.md](docs/play.md)) |
| `uv run so101-rl-play runs/<name> --real --goal X Y Z ...` | Run the policy on the real follower, to goals you choose ([docs/real-arm.md](docs/real-arm.md)) |
| `uv run so101-rl-tracking runs/<name>` | Compare how the real arm followed its commands with how the sim follows the same ones: sag and lag ([docs/real-arm.md](docs/real-arm.md#does-the-sim-follow-like-the-arm)) |
| `uv run so101-rl-eval runs/<name> ...` | Benchmark trained policies on 100 held-out episodes: success with a 95 % interval, distance, smoothness, safety ([docs/evaluation.md](docs/evaluation.md)) |
| `uv run so101-rl-eval runs/<name> --grid` | Map where in the goal space a policy fails: one episode per goal of a grid over radius × height × angle ([docs/evaluation.md](docs/evaluation.md#goal-map-so101-rl-eval---grid)) |
| `uv run so101-rl-runs` | All runs in one table: status (trained → validated → real-tested), benchmark, real-arm result, tags; edit tags and notes ([docs/runs.md](docs/runs.md)) |
| `uv run so101-rl-sweep sweep.yaml` | Train a grid of settings × seeds, each benchmarked, resumable after Ctrl+C ([docs/runs.md](docs/runs.md#sweeps-so101-rl-sweep)) |
| `uv run so101-rl-report --tag sweep:<name>` | A report of an experiment: what differs, statistics over seeds, plots, goal maps, a conclusion to write ([docs/reports.md](docs/reports.md)) |

## Install

so101-core is installed from a local checkout next to this repository (`../so101-core`), so clone both side by side:

```bash
git clone https://github.com/B-ramB/so101-core
git clone https://github.com/B-ramB/so101-rl
cd so101-rl
uv sync                     # first install is slow: lerobot pulls in torch
uv run so101-fetch-urdfs    # URDFs + meshes into so101_config/urdf (git-ignored)
```

lerobot is pinned to `>=0.6.1,<0.7` (`[tool.uv] constraint-dependencies`), the release so101-core is locked to and
`SafeFollower` was checked against. That also keeps torch at 2.11.

Training output goes to `runs/` (git-ignored): one folder per run with the model, the best model, the config and
the curves, including a Rerun recording, and after training a benchmark of the best model. `so101-rl-runs` lists them
all with their status, and `so101-rl-report` writes the record of an experiment into `reports/` (git-ignored). See
[docs/training.md](docs/training.md), [docs/evaluation.md](docs/evaluation.md), [docs/runs.md](docs/runs.md),
[docs/reports.md](docs/reports.md) and [docs/visualization.md](docs/visualization.md).

## Envs

| Env | Task |
|---|---|
| `So101Reach-v0` | Move the gripper tip to a goal point with the five arm joints ([docs/reach.md](docs/reach.md)) |

```python
import gymnasium as gym

env = gym.make("so101_rl.envs:So101Reach-v0")   # render_mode="human" opens the MuJoCo viewer
```

The observation and action come from joint positions only, so a trained policy runs on the real arm too. The env keeps
the arm inside the workspace from `so101_config/safety.json` (above the table), with the same rule as so101-core's
`SafeFollower`.

## Development

```bash
uv run ruff check                               # lint (line length 120)
uv run pytest                                   # tests, without hardware
uv run pytest -m "not slow and not hardware"    # what CI runs: also skips training tests
```

| Marker     | Meaning                                         | Runs by default |
|------------|-------------------------------------------------|-----------------|
| (none)     | Pure logic, no downloads or hardware            | yes             |
| `sim`      | Needs the URDFs in `so101_config/urdf` (skipped otherwise) | yes  |
| `slow`     | Trains a policy                                 | yes (not in CI) |
| `hardware` | Needs the real arms connected                   | no              |

`hardware` is deselected through `addopts = "-m 'not hardware'"`. A `-m` on the command line replaces that default, so
include `not hardware` when you pass your own (`-m "not slow"` alone would select the hardware tests).

`tests/conftest.py` points `SO101_HOME` at a temp dir before anything imports `so101`, and symlinks this repo's
`so101_config/urdf` into it: sim tests use the real URDFs but never write to `so101_config/`.

CI (`.github/workflows/ci.yml`) checks out this repo and so101-core side by side, then runs `uv sync --locked`,
`uv run so101-fetch-urdfs`, `uv run ruff check` and the pytest selection above. Every night
(`.github/workflows/nightly.yml`) it also trains the 60k SAC probe and fails when its benchmark falls below
`tests/baselines/reach_probe.json` ([docs/reports.md](docs/reports.md#the-nightly-regression-check)).

## so101-core documentation

- [Overview](https://github.com/B-ramB/so101-core/blob/main/docs/index.md)
- [Units and joints](https://github.com/B-ramB/so101-core/blob/main/docs/units-and-joints.md): model radians and the joint mapping
- [Simulation](https://github.com/B-ramB/so101-core/blob/main/docs/simulation.md): the MuJoCo model and `MujocoFollower`
- [Safety](https://github.com/B-ramB/so101-core/blob/main/docs/safety.md): `SafeFollower` and what it does not protect against
- [Use in your project](https://github.com/B-ramB/so101-core/blob/main/docs/use-in-your-project.md): the `so101_config/` folder
