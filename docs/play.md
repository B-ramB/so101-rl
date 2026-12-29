# Playing a trained policy: `so101-rl-play`

Runs a trained reach policy in the MuJoCo sim through so101-core's `SafeFollower`, with the same loop that drives the
real arm (`--real`, see [real-arm.md](real-arm.md)). The goals come one after another without a reset, as on the real
arm.

```bash
uv run so101-rl-play runs/<name>                        # best model, 10 random goals, MuJoCo viewer
uv run so101-rl-play runs/<name> --episodes 0           # new goals until Ctrl+C
uv run so101-rl-play runs/<name> --no-viewer -n 100     # no viewer, as fast as possible: just the distances
uv run so101-rl-play runs/<name> --rerun                # also plot every joint and the policy in Rerun
uv run so101-rl-play runs/<name> --sim --goal 0.25 0 0.15 --goal 0.2 0.1 0.12   # goals you choose
uv run so101-rl-play runs/<name> --real --goal 0.25 0 0.15 --goal 0.2 0.1 0.12  # on the real arm (real-arm.md)
```

```
Playing reach-sac-s0-20261204-171313 (best model): 10 random goals, 4 s each, in the MuJoCo viewer. Ctrl+C to stop.
goal 1/10 [0.106, -0.079, 0.394] m: tip [x, y, z] m, 0.7 cm, reached
goal 2/10 [0.128, 0.221, 0.297] m: tip [x, y, z] m, 0.3 cm, reached
...
Moving the arm slowly to its rest pose (Ctrl+C to skip)...

10 goals: 10 reached (within 2 cm), final distance mean 0.7 cm, max 1.9 cm.
```

**On macOS** the MuJoCo viewer only runs under `mjpython`. The command restarts itself under it, so
`uv run so101-rl-play` is enough. `--no-viewer` doesn't need it.

## Options

| Flag | Default | |
|---|---|---|
| `run` | | the run folder, e.g. `runs/reach-sac-s0` |
| `--sim` / `--real` | `--sim` | the MuJoCo sim, or the real follower ([real-arm.md](real-arm.md)); `--real` needs `--goal` and asks before the arm moves |
| `--goal X Y Z` | none | a goal for the tip in m, base frame; repeat for more. Replaces the random goals and `-n`. Checked before anything moves ([which goals are accepted](real-arm.md#which-goals-are-accepted)) |
| `--min-height` | 0.05 | the lowest `--goal` z in m; can only raise the run's goal region |
| `--measure` | off | `--real`: ask for a ruler measurement after each goal, for the validation record |
| `--no-record` | off | don't write the validation record of a `--goal` run and its Rerun recording (`validation/{sim,real}_<date>.json` and `.rrd`, [runs.md](runs.md#validation-records)) |
| `--final` | off | play `model.zip` (the end of training) instead of `best/best_model.zip` (best eval reward). Without a best model the final one plays |
| `-n`, `--episodes` | 10 | goals to reach; 0 for no end |
| `--seconds` | the run's `episode_s` (4 s) | time per goal |
| `--seed` | none | seed for the goals: the same seed gives the same goals. Without it they differ every time |
| `--no-viewer` | off | no MuJoCo viewer and no real-time pacing: the sim runs as fast as it can (not with `--real`) |
| `--rerun` | off | open Rerun and plot each step live, in real time (see [Watching in Rerun](#watching-in-rerun)) |
| `--save FILE.rrd` | with `--goal`: next to the validation record | write the same Rerun recording to a file; works with `--no-viewer` |
| `--no-save` | off | don't write the Rerun recording of a `--goal` run; the validation record is still written. With `--rerun` you still see it live |

## What runs

| | |
|---|---|
| The arm | `SafeFollower(MujocoFollower(scene="scene_reach.xml"))` at the run's `control_hz`, with the task workspace from the run's `env_kwargs` |
| The limits | the **current** `so101_config/safety.json`, as on the real arm. When its joint limits, max step or workspace differ from the ones the run trained with (`config.json`), a warning lists the differences. The rest pose doesn't count: it only matters when disconnecting |
| Observation and action | `ReachIO` (see [reach.md](reach.md#the-contract-reachio)), rebuilt from the run's `env_kwargs` (`action_scale`, `workspace`) |
| The goals | random, as the env samples them (inside the run's `goal_region`, the whole arm inside the workspace), or the `--goal`s; shown by the red marker |
| Between goals | nothing is reset: the arm moves on from where it is. `SafeFollower` has no reset, and resetting the sim under it would leave its last target stale |
| At the end | the arm moves slowly to `rest_pose` from `safety.json` (0.03 rad per step, all joints arriving together; the start pose when there is no rest pose), then `SafeFollower` disconnects |

The policy was trained on episodes that start near home (±0.3 rad). Here each goal starts where the last one ended,
so this also tests the policy away from those starts. The 2026-12-04 SAC run (300k steps, 100 % eval success) reached
20 of 20 chained goals, mean final distance 0.7 cm.

**Ctrl+C** stops after the current step, and the arm still moves to its rest pose. A second Ctrl+C skips the rest
move, and the torque goes off where the arm is. `uv run` delivers one Ctrl+C twice (once from the terminal and once forwarded by uv), so a second SIGINT within
0.5 s counts as the same press. On the real arm, skipping the rest move turns the torque off wherever the arm stopped.

## Watching in Rerun

`--rerun` opens Rerun next to the MuJoCo viewer; `--save run.rrd` writes the same recording to a file, also without a
viewer (`uv run rerun run.rrd` opens it later). A `--goal` run writes one by default, next to its validation
record ([runs.md](runs.md#validation-records)). Both use so101-core's Rerun visualizer, the one `so101-teleop` uses,
so the arm and the joint plots look the same as there:

- **The arm**: the follower model, at the measured joints.
- **Per joint, tabs Position / Velocity / Effort**: `policy` (what the policy asked SafeFollower for: `io.act`'s
  output), `sent` (what SafeFollower sent on to the arm) and `measured`; their velocities; and the sim's own
  `reported` velocity and effort. How to read them:
  [so101-core visualization.md](https://github.com/B-ramB/so101-core/blob/main/docs/visualization.md#joint-plots-what-goes-in-and-what-comes-out).

`so101-rl-play` adds what only the policy knows (`so101_rl/viz/play.py`):

| Where | Entity | |
|---|---|---|
| 3D view | `task/goal` | the goal: a sphere of the success radius (2 cm) |
| | `task/tip`, `task/trail` | the gripper tip as the policy sees it (FK of the measured joints), green within the success radius, and its path to this goal |
| Policy tab | `task/distance` | tip to goal, m |
| | `policy/action/<joint>` | the policy's output in [-1, 1], before `ReachIO` scales it by `action_scale` into a target change |
| | `task/log` | each goal and its final distance |

Time is the sim's clock, so a `--no-viewer` recording has the same timeline as a live one. A control step is 34 ms
(17 physics steps of 2 ms at 30 Hz), not 1/30 s.

What to look for:

- **`policy/action` near ±1**: the policy asks for the largest change `ReachIO` allows. A trained policy saturates on
  the way to a goal and settles near 0 at it; an untrained one jumps around the whole time.
- **`policy` vs `sent`**: where SafeFollower changed the policy's target: a joint limit, the 0.17 rad `max_step`, or
  the workspace hold. With the run's `action_scale` (0.05 rad) `max_step` never cuts.
- **`sent` vs `measured`** and the **effort** at ±2.94 N·m: the sim's servos are stiff and saturate, so the joints
  overshoot within a step when the target jumps. Under a jumpy policy the reported velocity can point the other way
  from the measured (average) one: that is the arm ringing, not a logging error.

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
unless `realtime=False` (it waits between sending a command and reading the arm, so the arm has moved on the command
for a control step, as in training), and disconnects at the end, after Ctrl+C, or after an error (which it then raises). It returns
the final tip-to-goal distance (m) of each finished goal. `return_step=RETURN_STEP` (0.03 rad) first moves the arm
slowly to its rest pose (`move_slowly`), as the command does; without it, `SafeFollower.disconnect` moves there at
`max_step` per command. `on_goal(i, goal)` and `on_result(i, goal, distance)` are
called around each goal: the command uses them to move the marker and to print. `on_step(step)` is called after each
step with a `PolicyStep`: the policy's `action`, the `requested` targets (`io.act`'s output), what SafeFollower `sent`,
the `measured` observation, the policy's `obs` vector and the tip-to-goal `distance`. The command passes it to the
Rerun visualizer.
