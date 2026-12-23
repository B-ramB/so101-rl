# Reports: `so101-rl-report`

`so101-rl-compare` is for exploring runs in Rerun; it leaves nothing to keep. A report is the record of an experiment:
what it compared, its numbers with honest statistics over seeds, the plots, and a conclusion you write. It is a folder
of markdown and PNGs, readable on GitHub and pasteable into Notion, and needs no other tool.

```bash
uv run so101-rl-report --tag sweep:probe-algo                  # every run with the tag -> reports/sweep-probe-algo/
uv run so101-rl-report runs/a-s0 runs/a-s1 runs/b-s0 --name a-vs-b --title "A vs B"
uv run so101-rl-sweep sweep.yaml --report                      # a sweep's report when it is done
uv run so101-rl-report --tag sweep:probe-algo --keep           # also copy it to docs/results/ to commit it
```

A report only reads the run folders: config.json (settings, result, the benchmark of [evaluation.md](evaluation.md)),
the benchmark CSV, progress.csv and the goal maps (`so101-rl-eval --grid`). It never trains or runs a policy, so it
takes a second. Benchmark the runs first (`so101-rl-train` does at the end of training).

## What is in a report

```
reports/<name>/
├── report.md             what differs, a table per seed group and per run, P(X > Y), plots, goal maps, conclusion
├── report.json           the same numbers, for scripts
├── eval_success.png      eval success vs env steps: per group the mean over its seeds, a band from lowest to highest
├── success_vs_time.png   eval success vs wall-clock minutes, one line per run
├── final_distance.png    the final distance of every benchmark episode, one box per run
└── goal_maps/<run>.png   the runs' goal maps, when they have one
```

| Column | From |
|---|---|
| Benchmark success [95 %] | the run's benchmark (best model, else final): 100 held-out episodes, Wilson interval |
| Median final distance | the benchmark's median tip-to-goal distance after the last step |
| Steps to 90 % | env steps at the first training evaluation (10 episodes) with 90 % success or more |
| Wall time, env steps/s | the run's training time; env steps / wall time |
| Status | the registry's (`so101-rl-runs`): trained, validated, real-tested |

The report ends with an empty **Conclusion**: the numbers say what happened, you say what it means.

## Seed groups and statistics

A **seed group** is the runs whose settings differ only in their seed (and the code commit). Its name is the settings
that set it apart, e.g. `algo=td3`. A sweep over `algo: [sac, td3]` × `seed: [0, 1, 2]` gives two groups of three.

With few seeds the mean and the standard deviation mislead: one bad seed moves the mean, and a standard deviation of
3 numbers is itself very uncertain. The report follows the recommendations for few runs of Agarwal et al.,
[Deep RL at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264) (NeurIPS 2021, the `rliable`
library):

| | |
|---|---|
| **IQM** | the interquartile mean: the mean after cutting a quarter of the seeds from each end (`int(n / 4)`). With 3 seeds nothing is cut (it is the mean); with 4–7 the best and the worst go |
| **95 % interval** | a percentile bootstrap: the seeds resampled with replacement 10 000 times (seeded, so a report is reproducible) |
| **P(X > Y)** | the probability of improvement: how likely a run of group X has a higher benchmark success than a run of group Y, over every pair (a tie counts half). 0.5 means no difference; only an interval that excludes 0.5 is one |
| **not conclusive** | a group with fewer than 3 seeds gets no interval and is not compared: one seed says little about a setting |

Steps to 90 % get an IQM only when every seed of the group got there; else the table says how many did.

With 3 seeds the bootstrap is coarse: it can only resample those 3 values, so the interval spans at most the lowest to
the highest seed, and two groups whose seeds do not overlap get P(X > Y) = 1.0 [1.0, 1.0]. That is what 3 seeds can
say. Take 5 or more seeds for a decision that matters.

## Keeping a report

`reports/` is git-ignored. `--keep` copies the report to `docs/results/<name>/`, to commit it, and fills every
**report block** for it in `docs/*.md`:

```markdown
<!-- so101-rl-report:<name> -->
(replaced by the seed-group table, the eval curve and a link to the full report)
<!-- /so101-rl-report:<name> -->
```

The "Results" section of [training.md](training.md#results-so101reach-v0) is such a block. Edit the report (and run
`--keep` again), not the block.

## The nightly regression check

`.github/workflows/nightly.yml` runs every night (03:17 UTC) and by hand (Actions → Nightly regression check → Run
workflow). It trains the 60k SAC probe on the CPU (seed 0), benchmarks it on 100 episodes, and checks it against
`tests/baselines/reach_probe.json`:

```bash
uv run so101-rl-report runs/nightly-probe --name nightly --baseline tests/baselines/reach_probe.json
```

It fails when the probe's benchmark success is below the baseline's **threshold**, or when the run was trained with
other settings than the baseline. The run folder and the report are uploaded as the workflow's artifact (30 days).

The threshold is not guessed. It was measured from 3 seeds of the probe: the worst seed minus a margin of 10 points
(about the benchmark's own 95 % half-width at 100 episodes, near 25 %). A run as bad as the worst seed measured passes;
a run that has stopped learning fails. The probe's seeds spread widely (14–26 %), so the threshold is low: it catches
a broken reward, env or training loop, not a decline of a few points. Compare seeds in a report for that.

| Baseline (2026-12-23, Linux, CPU) | |
|---|---|
| Runs | `probe-algo-sac-s0`, `-s1`, `-s2`: 60k SAC steps, seeds 0–2 |
| Benchmark success | 23 %, 14 %, 26 % (100 episodes each) |
| IQM | 21 % (3 seeds: the mean) |
| Threshold | **4 %**: the worst seed, 14 %, minus 10 points |

Checked once by hand, locally: the same probe with the reward's sign flipped (patched in, so it learns to move away)
scores 0 % [0, 3.7], its tip ending 62 cm from the goal on average, and fails the check; the SAC seed-0 probe passes.

A change that moves the probe on purpose (a new reward, other defaults) is accepted by measuring the baseline again
from 3 seeds and committing it with the change:

```bash
uv run so101-rl-sweep probe.yaml          # name: probe, base: {steps: 60000, device: cpu}, grid: {seed: [0, 1, 2]}
uv run so101-rl-report --tag sweep:probe --baseline tests/baselines/reach_probe.json --update-baseline
```

## `so101-rl-report`

| Flag | Default | |
|---|---|---|
| `runs` | | run folders |
| `--tag T` | | also every run with tag `T` (repeat: runs with all of them) |
| `--runs-dir` | `runs/` | where `--tag` looks |
| `--all` | off | include discarded runs |
| `--name` | the tag, else `report-<date>` | the folder name |
| `--title` | the name | the report's title |
| `--out` | `reports/<name>/` | the folder |
| `--keep` | off | copy to `docs/results/<name>/` and fill the docs' report blocks |
| `--baseline FILE` | | check the runs against a baseline; exit 1 if one is below |
| `--update-baseline` | off | with `--baseline`: write the baseline from these runs (one setting, several seeds) |

Later, not yet: an optional W&B or MLflow logger next to TensorBoard and Rerun, once runs move to several machines.
