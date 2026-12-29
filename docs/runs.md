# Runs: `so101-rl-runs` and `so101-rl-sweep`

Every run folder in `runs/` describes itself in its `config.json`: what was trained and why, how far it got, how good
it is, and whether it was tried on the real arm. `so101-rl-runs` lists them all in one table, and `so101-rl-sweep`
trains a grid of runs with several seeds per setting.

```bash
uv run so101-rl-runs                                     # every run, newest first
uv run so101-rl-runs --tag baseline --sort success       # the best baselines first
uv run so101-rl-runs --status real-tested --markdown     # a table to paste into Notion or a doc
uv run so101-rl-sweep sweep.yaml --jobs 3                # train a grid, three runs at a time
```

```
run       date              env    algo  seed  steps  wall    status       eval best  benchmark [95 %]  real (error)  tags                 commits rl/core
e-real    2026-12-05 10:00  reach  sac   0     300k   64 min  real-tested  100 %      97 % [92, 100]    3/3 1.4 cm    baseline, candidate  3cae094/8055d0e
a-sac-s0  2026-12-03 09:00  reach  sac   0     60k    10 min  validated    60 %       94 % [89, 97]     -             baseline             3cae094/8055d0e*
c-ppo-s0  2026-12-01 10:00  reach  ppo   0     20k    -       interrupted  -          -                 -             -                    3cae094/8055d0e
g-empty   -                 -      -     -     -      -       incomplete   -          -                 -             -                    -

4 of 5 runs; 1 discarded hidden (--all).
```

(Illustrative rows, not measured results.)

## The life of a run

`config.json` has a `status`, derived from what is in the folder and stored whenever that changes:

| Status | When | Set by |
|---|---|---|
| `running` | training has started; config.json also records the process (`pid`, `host`) | `so101-rl-train` |
| `interrupted` | Ctrl+C stopped training (`result.interrupted`), or the training process is gone without a result (a crash, a kill) | `so101-rl-train`, or derived when read |
| `trained` | training finished | `so101-rl-train` |
| `validated` | a benchmark of the best or final model passed the task's thresholds ([evaluation.md](evaluation.md#the-interval-and-validated)) | `so101-rl-eval`, `so101-rl-train --benchmark` |
| `real-tested` | a `validation/real_<date>.json` exists | `so101-rl-play --real --goal ...` |
| `discarded` | you said so; it wins over everything else | `so101-rl-runs discard` |
| `incomplete` | the folder has no readable `config.json` (only in the registry, never stored) | |

A run that is still `running` in config.json but whose process no longer exists on this machine reads as
`interrupted`. A run from another machine (another `host`) is taken to be running. Old config.json files without a
status read as `trained` or `interrupted` from their `result`, and get the field on their first edit.

## Tags and notes

```bash
uv run so101-rl-train --tag baseline --tag 300k --notes "the reference for #7"
uv run so101-rl-runs tag runs/<name> candidate           # add tags later
uv run so101-rl-runs untag runs/<name> candidate
uv run so101-rl-runs note runs/<name> "jerky near the base"   # replaces the notes; "" clears them
uv run so101-rl-runs discard runs/<a> runs/<b>           # hide them from the list (--undo to bring them back)
```

Tags and notes are stored in `config.json` as `tags` (a list) and `notes`. Edits are written atomically (a temp file,
then a rename), so a crash never leaves half a file. A tag cannot contain a comma. Sweeps add `sweep:<name>`.

## The registry: `so101-rl-runs`

| Flag | |
|---|---|
| `--runs-dir DIR` | where the run folders are (default `runs/`) |
| `--env E` | only this env: `reach`, `So101Reach-v0` or `so101_rl.envs:So101Reach-v0` |
| `--algo A` | only `sac`, `td3` or `ppo` |
| `--tag T` | only runs with this tag; repeat to require several |
| `--status S` | only runs with this status (`--status discarded` lists the discarded ones) |
| `--all` | also list discarded runs |
| `--sort date\|success\|steps` | newest first (default), highest benchmark success first, most steps first; rows without the value go last |
| `--limit N` | at most N rows |
| `--markdown` | a markdown table (GitHub, Notion) |
| `--csv FILE` | every column unformatted to FILE (`-` for stdout) |

| Column | From config.json |
|---|---|
| date | `started` |
| steps | `result.steps_done` (the planned `steps` while running) |
| wall | `result.wall_time_s` |
| eval best | `result.best_success_rate`: the best of the 10-episode evaluations during training |
| benchmark [95 %] | `benchmark.best` (else `benchmark.final`, marked `final`): success rate and its Wilson interval |
| real (error) | the newest `validation/real_*.json`: goals reached / goals, and the mean ruler error if you measured, else the mean FK tip-to-goal distance |
| commits rl/core | `git`: the so101-rl and so101-core commits; `*` = uncommitted changes (`-dirty`) |

The CSV has more: the env id, both step counts, the benchmark's episodes and interval bounds, `validated`, the real
record's date, goals, reached, success, mean distance and mean ruler error, the notes, the full commits, and the
problem of an incomplete folder.

Every folder is listed, also interrupted and incomplete ones; a folder whose config.json cannot be read is a row,
never an error. The registry reads only JSON (no torch), so 100 runs list in well under a second.

## Sweeps: `so101-rl-sweep`

A fair comparison needs several seeds per setting. A sweep file is a base `RunConfig` plus a grid:

```yaml
name: action-cost                 # letters, digits, . _ -
base:                             # RunConfig fields every run shares (docs/training.md)
  steps: 60000
  env_kwargs: {success_m: 0.02}
grid:                             # every combination, in this order
  algo: [sac, td3]
  env_kwargs.action_cost: [0, 0.05]    # dotted keys go into env_kwargs / algo_kwargs
  seed: [0, 1, 2]
benchmark: 100                    # held-out benchmark episodes per run; 0 = none (default 100)
notes: does a small action cost make the policy smoother?   # optional, for every run
```

```bash
uv run so101-rl-sweep sweep.yaml --dry-run      # the 12 runs and what would happen to each
uv run so101-rl-sweep sweep.yaml --jobs 3       # 3 runs in parallel
uv run so101-rl-runs --tag sweep:action-cost --sort success
```

- **Names**: `<sweep>-<setting>-s<seed>`, e.g. `action-cost-sac-action_cost0.05-s1`. Strings appear as they are,
  other values after their key. Without other grid keys: `<sweep>-s<seed>`.
- **Each run** is an `so101-rl-train` process (`--no-rerun` unless `--rerun`), tagged `sweep:<name>`, with
  `--benchmark` set to the sweep's `benchmark`. Its output goes to `train.log` in its folder (while it starts, to
  `runs/.sweeps/<sweep>/`), and the sweep file is copied in as `sweep.yaml`.
- **`--jobs N`** runs N at a time, each in its own process. PPO's subprocess envs count extra.
- **Ctrl+C** stops every run, and skips their benchmarks. Run the same command again to resume:

| Folder | Resume does |
|---|---|
| missing | train |
| this sweep's run, trained or further, benchmarked | skip |
| this sweep's run, trained, without a benchmark | benchmark only (`so101-rl-eval`) |
| this sweep's run, interrupted | **delete the folder** and train it again |
| this sweep's run, still running (another sweep process, or another machine) | leave it |
| not tagged with this sweep, or without a readable config.json | leave it, never deleted |

At the end it prints the sweep's runs, best benchmark first, and the `so101-rl-runs --tag sweep:<name>` command.
`--report` then writes the sweep's report (`so101-rl-report --tag sweep:<name>`) into `reports/sweep-<name>/` next to
the runs dir: seed groups with their statistics, plots and goal maps ([reports.md](reports.md)).

## Validation records

`so101-rl-play` with `--goal` keeps what the policy did at those goals ([real-arm.md](real-arm.md)):

```bash
uv run so101-rl-play runs/<name> --sim  --goal 0.25 0 0.15 --goal 0.2 0.1 0.12   # validation/sim_<date>.json
uv run so101-rl-play runs/<name> --real --goal 0.25 0 0.15 --goal 0.2 0.1 0.12 --measure   # validation/real_<date>.json
```

The same `--goal` flags in the sim and on the arm give two records with the same goals, for a comparison goal by
goal. A real record makes the run `real-tested`, and the registry shows the newest one.

Each record comes with a Rerun recording of every step under the same name, `.rrd` instead of `.json`: the arm, the
joint plots and the Policy tab ([play.md](play.md#watching-in-rerun)). Open a sim and a real one together to compare them:

```bash
uv run rerun runs/<name>/validation/sim_<date>.rrd runs/<name>/validation/real_<date>.rrd
```

`--save FILE.rrd` writes the recording elsewhere, `--no-save` skips it, and `--no-record` skips both files. A run
stopped before its first goal finished has no record, only the recording of the steps it did.

```
runs/<name>/validation/real_20261222-153000.json
{
  "kind": "real", "run": "...", "date": "...", "model": "best/best_model.zip", "model_sha256": "...",
  "planned_goals": 3, "interrupted": false,
  "summary": {"goals": 3, "reached": 3, "success": 1.0, "mean_distance_m": ..., "max_distance_m": ...,
              "measured": 2, "mean_ruler_cm": ..., "changed_steps": 0, "held_steps": 0},
  "goals": [{"goal": [x, y, z], "tip": [x, y, z], "distance_m": ..., "reached": true, "ruler_cm": 1.5,
             "steps": 120, "safety": {"changed_steps": 0, "held_steps": 0}}, ...],
  "settings": {"control_hz": 30, "seconds_per_goal": 4.0, "success_m": 0.02},
  "safety": {"path": "so101_config/safety.json", "sha256": "...", "limits": {...}, "task_workspace": null},
  "hardware": {"arm_config": {...}, "calibration": {"path": ..., "sha256": ..., "follower_id": ...},
               "joint_mapping": {"path": "so101_config/visualization.json", "sha256": ...}},
  "rerun": "validation/real_20261222-153000.rrd",
  "git": {...}, "versions": {...}
}
```

| Field | |
|---|---|
| `tip` | the gripper tip from forward kinematics of the measured joints, as the policy sees it |
| `ruler_cm` | with `--measure`: after each goal you are asked for the tip-to-goal distance you measure; Enter skips |
| `safety.changed_steps` | steps where SafeFollower sent something else than the policy asked (a joint limit, the step limit, or the workspace hold) |
| `safety.held_steps` | of those, steps held at the workspace boundary |
| `safety` (top level) | the `safety.json` used: its hash and its limits, plus the run's task workspace |
| `hardware` | real arm only: hashes of `arm_config.json`, the follower's calibration file and `visualization.json` (the joint mapping), so a changed calibration shows |
| `rerun` | the Rerun recording of the same steps, relative to the run folder. null with `--no-save`; records from before 2026-12-29 don't have it |
