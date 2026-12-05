# Playing a trained policy: `so101-rl-play`

Runs a trained reach policy in the MuJoCo sim through so101-core's `SafeFollower`, with the same loop that will drive
the real arm (#6). The goals come one after another without a reset, as on the real arm.

```bash
uv run so101-rl-play runs/<name>                        # best model, 10 random goals, MuJoCo viewer
uv run so101-rl-play runs/<name> --episodes 0           # new goals until Ctrl+C
uv run so101-rl-play runs/<name> --no-viewer -n 100     # no viewer, as fast as possible: just the distances
```

```
Playing reach-sac-s0-20261204-171313 (best model): 10 random goals, 4 s each, in the MuJoCo viewer. Ctrl+C to stop.
goal 1/10 [0.106, -0.079, 0.394] m: 0.7 cm, reached
goal 2/10 [0.128, 0.221, 0.297] m: 0.3 cm, reached
...
Moving the arm to its rest pose (Ctrl+C to skip)...

10 goals: 10 reached (within 2 cm), final distance mean 0.7 cm, max 1.9 cm.
```

**On macOS** the MuJoCo viewer only runs under `mjpython`. The command restarts itself under it, so
`uv run so101-rl-play` is enough. `--no-viewer` doesn't need it.

## Options

| Flag | Default | |
|---|---|---|
| `run` | | the run folder, e.g. `runs/reach-sac-s0` |
| `--final` | off | play `model.zip` (the end of training) instead of `best/best_model.zip` (best eval reward). Without a best model the final one plays |
| `-n`, `--episodes` | 10 | goals to reach; 0 for no end |
| `--seconds` | the run's `episode_s` (4 s) | time per goal |
| `--seed` | none | seed for the goals: the same seed gives the same goals. Without it they differ every time |
| `--no-viewer` | off | no MuJoCo viewer and no real-time pacing: the sim runs as fast as it can |

## What runs

| | |
|---|---|
| The arm | `SafeFollower(MujocoFollower(scene="scene_reach.xml"))` at the run's `control_hz`, with the task workspace from the run's `env_kwargs` |
| The limits | the **current** `so101_config/safety.json`, as on the real arm. When its joint limits, max step or workspace differ from the ones the run trained with (`config.json`), a warning lists the differences. The rest pose doesn't count: it only matters when disconnecting |
| Observation and action | `ReachIO` (see [reach.md](reach.md#the-contract-reachio)), rebuilt from the run's `env_kwargs` (`action_scale`, `workspace`) |
| The goals | random, as the env samples them (inside the run's `goal_region`, the whole arm inside the workspace), shown by the red marker |
| Between goals | nothing is reset: the arm moves on from where it is. `SafeFollower` has no reset, and resetting the sim under it would leave its last target stale |
| At the end | `SafeFollower` moves the arm to `rest_pose` from `safety.json`, then disconnects |

The policy was trained on episodes that start near home (±0.3 rad). Here each goal starts where the last one ended,
so this also tests the policy away from those starts. The 2026-12-04 SAC run (300k steps, 100 % eval success) reached
20 of 20 chained goals, mean final distance 0.7 cm.

**Ctrl+C** stops after the current step, and the arm still moves to its rest pose. A second Ctrl+C skips the rest
move. `uv run` delivers one Ctrl+C twice (once from the terminal and once forwarded by uv), so a second SIGINT within
0.5 s counts as the same press. On the real arm, skipping the rest move turns the torque off wherever the arm stopped.

## From Python

`so101_rl.policy` has the pieces; `run_policy` takes any `so101.robot.Follower`:

```python
from so101.safety import SafeFollower, SafetyLimits
from so101.sim.follower import MujocoFollower

from so101_rl.envs.reach import SCENE
from so101_rl.policy import limit_differences, load_run, make_reach_io, random_goals, reach_settings, run_limits, run_policy
from so101_rl.sim import install_scene

model, config = load_run("runs/<name>", best=True)
settings = reach_settings(config)                       # the run's env kwargs over ReachEnv's defaults
limits = SafetyLimits.load()                            # the current safety.json
print(limit_differences(run_limits(config), limits))    # [] when the run trained with the same limits
io = make_reach_io(settings, limits)

robot = SafeFollower(MujocoFollower(scene=install_scene(SCENE)), limits, workspace=settings["workspace"])
goals = random_goals(io, settings["goal_region"], seed=0, n=10)
distances = run_policy(robot, model, io, goals, settings["control_hz"], settings["episode_s"], realtime=False)
```

`run_policy` connects the follower, resets `io` to the first observation, runs each goal for `seconds_per_goal`
(`model.predict(obs, deterministic=True)` → `follower.send_action(io.act(action))`), paces the loop in real time
unless `realtime=False`, and disconnects at the end, after Ctrl+C, or after an error (which it then raises). It returns
the final tip-to-goal distance (m) of each finished goal. `on_goal(i, goal)` and `on_result(i, goal, distance)` are
called around each goal: the command uses them to move the marker and to print.
