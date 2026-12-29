# The real arm: `so101-rl-play --real`

The first sim-to-real test: a reach policy trained in the sim drives the real follower to goals you choose. If the tip
lands on them, the sim and the real arm agree in model radians. Every sim-trained policy (so101-rl, so101-isaac)
depends on that agreement.

```bash
uv run so101-rl-play runs/<name> --sim  --goal 0.25 0 0.15 --goal 0.2 0.1 0.12 --goal 0.22 -0.1 0.2   # rehearse
uv run so101-rl-play runs/<name> --real --goal 0.25 0 0.15 --goal 0.2 0.1 0.12 --goal 0.22 -0.1 0.2   # the arm
```

```
reach-sac-s0-20261204-171313 (best model) will move the REAL follower to 3 goal(s), 4 s each (m):
  1. [0.250, 0.000, 0.150]
  2. [0.200, 0.100, 0.120]
  3. [0.220, -0.100, 0.200]
Safety limits and workspace: so101_config/safety.json
Keep a hand near the arm. Ctrl+C stops it; the arm then moves slowly to its rest pose.
Move the real arm? [y/N] y
Playing reach-sac-s0-20261204-171313 (best model): 3 goals, 4 s each, on the real arm. Ctrl+C to stop.
goal 1/3 [0.250, 0.000, 0.150] m: tip [x, y, z] m, d cm, reached   (the tip from FK of the measured joints)
...
Moving the arm slowly to its rest pose (Ctrl+C to skip)...
```

## Checklist

Do these once, in order, before the first `--real` run.

1. **Arm config and calibration in this project.** so101-rl reads its own `so101_config/`, not so101-core's. Copy
   the calibration and the joint mapping from core, then set up the USB connections:

   ```bash
   cp -r ../so101-core/so101_config/calibration so101_config/
   cp ../so101-core/so101_config/visualization.json so101_config/   # the joint offsets: degrees <-> model radians
   uv run so101-setup                                              # answer *yes*: the calibration files exist
   ```

   Or point both projects at one folder: `export SO101_HOME=$HOME/Git/so101/src/so101-core/so101_config`.
2. **Limits for your table.** Set `joint_limits`, the `workspace` and the `rest_pose` in `so101_config/safety.json`
   ([so101-core docs/safety.md, "Choosing your own limits"](https://github.com/B-ramB/so101-core/blob/main/docs/safety.md#choosing-your-own-limits)).
   `so101-rl-play` warns when they differ from the limits the run trained with. A `workspace` the policy never saw
   can make `SafeFollower` hold it where it would have moved in the sim.
3. **The same goals in the sim first.** Run the command with `--sim` instead of `--real`, with the same `--goal`
   flags. It plays the same goals with the same loop, so you see the path before the arm takes it.
4. **On the arm.** Keep a hand near it. **Ctrl+C** stops after the current step. The arm then moves slowly to its rest
   pose, and a second Ctrl+C skips that move and turns the torque off where the arm is. The arm drops when the torque
   goes off (so101-core docs/safety.md).
5. **Measure.** Add `--measure`: after each goal it asks for the tip-to-goal distance you measure (Enter skips). At
   3–4 goals, measure the tip against the goal with a ruler, in the base frame: base_link at the
   origin, x forward, y left, z up, the table at z = 0 (as in [reach.md](reach.md)). If the error is consistently off in one
   direction, fix the joint offsets in `visualization.json` (`uv run so101-view-urdf`, `uv run so101-teleop --sim`),
   not the policy.

## What runs

| | |
|---|---|
| The arm | `SafeFollower(RealFollower)`, built as `so101-teleop` builds it: `so101_config/arm_config.json`, the calibration, the joint mapping in `visualization.json`; no camera |
| The limits | the current `so101_config/safety.json`, with the task workspace from the run's `env_kwargs` |
| The loop | `run_policy`, the same as in the sim ([play.md](play.md#from-python)), paced in real time at the run's `control_hz` (30 Hz) |
| Per goal | `--seconds` (default the run's `episode_s`, 4 s); the arm moves on from where it is |
| Printed per goal | the goal, the tip from forward kinematics of the measured joints, and their distance |
| At the end | the arm moves to `rest_pose` at 0.03 rad per step (about 0.9 rad/s at 30 Hz), all joints arriving together, then the torque goes off. Without a `rest_pose` it moves back to the pose it started in |

### Which goals are accepted

Before anything moves, every goal is checked; one bad goal stops the run with the reasons.

| Check | Bound |
|---|---|
| In front of the base | x ≥ 0.05 m |
| Above the table | z ≥ `--min-height` (default 0.05 m). It can only raise the run's goal region: goals lower than training are refused |
| Away from the base column, within reach | 0.12 m ≤ r ≤ 0.45 m (r: horizontal distance from the base's z axis) |
| Inside the workspace | the `workspace` from `safety.json`, narrowed by the run's own |

These bounds are the run's `goal_region`, where its training goals came from. A goal inside them may still be out of
reach for the whole arm. The policy then stops as close as it gets, and `SafeFollower` keeps the arm inside the
workspace.

The goal map of `so101-rl-eval --grid` (#21) will show where in this region a policy is weakest. Pick a few goals
where the sim succeeds and one where it is weakest.

## The validation record

Every `--real` run writes `validation/real_<date>.json` into the run folder, and `--sim` with the same `--goal` flags
writes `validation/sim_<date>.json`. Each record holds, per goal, the tip, the distance, your ruler value, and the
steps where SafeFollower changed a command. Next to it is the Rerun recording of every step, under the same name
(`uv run rerun runs/<name>/validation/real_<date>.rrd`). The record also has the hashes of the calibration, `visualization.json` and
`safety.json` used. The run becomes `real-tested`, and `so101-rl-runs` shows its latest real success and error. See
[runs.md](runs.md#validation-records).

## Results

Two 300k SAC runs with the same settings, played on the same six goals (`best` model, 4 s per goal). The sixth goal is a
known weak spot of these policies. No goal was measured with a ruler yet.

| Date | Run | Goal (m) | Tip from FK (m) | Distance (cm) | Sim distance (cm) | Ruler (cm) | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-29 | `reach-sac-s0-300k` | 0.25, 0.10, 0.20 | 0.251, 0.099, 0.196 | 0.4 | 0.5 |  | reached |
| 2026-12-29 | `reach-sac-s0-300k` | 0.30, 0.00, 0.10 | 0.298, -0.003, 0.096 | 0.6 | 0.3 |  | reached |
| 2026-12-29 | `reach-sac-s0-300k` | 0.30, -0.20, 0.10 | 0.298, -0.202, 0.095 | 0.5 | 0.3 |  | reached |
| 2026-12-29 | `reach-sac-s0-300k` | 0.25, 0.10, 0.10 | 0.248, 0.101, 0.090 | 1.0 | 0.4 |  | reached |
| 2026-12-29 | `reach-sac-s0-300k` | 0.35, 0.10, 0.15 | 0.356, 0.101, 0.139 | 1.2 | 0.5 |  | reached |
| 2026-12-29 | `reach-sac-s0-300k` | 0.15, 0.10, 0.05 | 0.136, 0.124, 0.056 | 2.8 | 3.0 |  | missed |
| 2026-12-29 | `reach-sac-s0-20261228-180010` | 0.25, 0.10, 0.20 | 0.258, 0.090, 0.190 | 1.6 | 1.5 |  | reached |
| 2026-12-29 | `reach-sac-s0-20261228-180010` | 0.30, 0.00, 0.10 | 0.314, 0.000, 0.097 | 1.5 | 2.0 |  | reached |
| 2026-12-29 | `reach-sac-s0-20261228-180010` | 0.30, -0.20, 0.10 | 0.306, -0.200, 0.089 | 1.3 | 0.7 |  | reached |
| 2026-12-29 | `reach-sac-s0-20261228-180010` | 0.25, 0.10, 0.10 | 0.254, 0.104, 0.097 | 0.6 | 0.4 |  | reached |
| 2026-12-29 | `reach-sac-s0-20261228-180010` | 0.35, 0.10, 0.15 | 0.357, 0.107, 0.153 | 1.1 | 1.4 |  | reached |
| 2026-12-29 | `reach-sac-s0-20261228-180010` | 0.15, 0.10, 0.05 | 0.170, 0.112, 0.052 | 2.3 | 2.5 |  | missed |

- Both runs reached 5 of 6 goals. `SafeFollower` never held the arm.
- Per goal, the real tip ended on average 0.8 cm lower than in the sim (0.3 to 1.3 cm). Sideways and forward the averages
  differ by 0.2 cm or less.
- These distances come from the measured joint angles, so they do not show an error in the calibration or the joint
  offsets. Only the ruler does.

Target (#6): at least 3 goals reached within 2 cm.
