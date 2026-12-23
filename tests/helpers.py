"""Run folders for tests (an untrained run, a finished run written by hand, the newest finished reach run in this repo's
runs/) and a Ctrl+C.

Imported by the test modules (pytest puts tests/ on sys.path); conftest.py has already pointed SO101_HOME at a temp
dir by then.
"""

import json
from pathlib import Path

import numpy as np
from so101.safety import SafetyLimits
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from so101_rl.envs.reach import ReachEnv
from so101_rl.training import env_id, limits_to_dict

RUNS = Path(__file__).resolve().parents[1] / "runs"
REACH_CONFIG = {"name": "reach", "env_id": env_id("So101Reach-v0"), "env_kwargs": {}}


def untrained_run(folder: Path, trained_limits: SafetyLimits) -> Path:
    """A run folder with an untrained SAC model.zip (no best model) trained, it says, with `trained_limits`."""
    folder.mkdir()
    env = ReachEnv()
    try:
        SAC("MlpPolicy", env, buffer_size=1_000, device="cpu").save(folder / "model.zip")
    finally:
        env.close()
    config = REACH_CONFIG | {"name": folder.name, "algo": "sac", "safety_limits": limits_to_dict(trained_limits)}
    (folder / "config.json").write_text(json.dumps(config))
    return folder


def fake_run(
    runs_dir: Path,
    name: str,
    *,
    algo: str = "sac",
    seed: int = 0,
    success: float | None = 0.5,
    curve: tuple[float, ...] = (0.0, 0.3, 0.6),
    steps: int = 30_000,
    tags: tuple[str, ...] = (),
    env_kwargs: dict | None = None,
    wall_time_s: float = 600.0,
    rng_seed: int = 0,
) -> Path:
    """A finished run folder: config.json (with a #18 benchmark of `success`), progress.csv with one evaluation per
    10k steps at the `curve`'s success, and eval/benchmark_best.csv with 100 final distances."""
    run = runs_dir / name
    (run / "eval").mkdir(parents=True)
    rng = np.random.default_rng(rng_seed)
    distances = rng.uniform(0.0, 0.06, 100)
    benchmark = None
    if success is not None:
        k = round(success * 100)
        benchmark = {
            "best": {
                "which": "best",
                "episodes": 100,
                "success": {"rate": success, "successes": k, "episodes": 100, "ci95": [success - 0.08, success + 0.08]},
                "metrics": {"final_distance": {"unit": "m", "median": float(np.median(distances)), "n": 100}},
                "validated": success >= 0.92,
            }
        }
        lines = ["episode,seed,success,final_distance"]
        lines += [f"{i},{20_000 + i},{'true' if i < k else 'false'},{float(d)!r}" for i, d in enumerate(distances)]
        (run / "eval" / "benchmark_best.csv").write_text("\n".join(lines) + "\n")
    config = {
        "format": 2,
        "name": name,
        "env_id": "so101_rl.envs:So101Reach-v0",
        "env_kwargs": env_kwargs or {},
        "algo": algo,
        "algo_kwargs": {},
        "seed": seed,
        "n_envs": 1,
        "steps": steps,
        "eval": {"every": 10_000, "episodes": 10, "seed": seed + 10_000},
        "device": "cpu",
        "started": f"2026-12-20T10:00:0{seed}",
        "git": {"so101-rl": "a" * 40, "so101-core": "b" * 40},
        "tags": list(tags),
        "notes": "",
        "status": "trained",
        "result": {"steps_done": steps, "interrupted": False, "wall_time_s": wall_time_s, "best_success_rate": 0.6},
        "benchmark": benchmark,
    }
    (run / "config.json").write_text(json.dumps(config))
    rows = ["time/total_timesteps,time/time_elapsed,eval/success_rate"]
    for i, value in enumerate(curve, start=1):
        rows.append(f"{i * 10_000 - 480},{wall_time_s * i / len(curve) - 5:.0f},")  # a rollout row before each eval
        rows.append(f"{i * 10_000},,{value}")
    (run / "progress.csv").write_text("\n".join(rows) + "\n")
    return run


def finished_reach_run() -> Path | None:
    """The newest run in runs/ that finished training on So101Reach-v0 with at least 90 % eval success (#4)."""
    finished = []
    for path in RUNS.glob("*/config.json"):
        config = json.loads(path.read_text())
        result = config.get("result") or {}
        if (
            config.get("env_id") == env_id("So101Reach-v0")
            and result.get("interrupted") is False
            and (result.get("best_success_rate") or 0.0) >= 0.9
            and (path.parent / "best" / "best_model.zip").is_file()
        ):
            finished.append((result.get("finished", ""), path.parent))
    return max(finished)[1] if finished else None


class InterruptAt(BaseCallback):
    """Raises KeyboardInterrupt (what Ctrl+C does) after `steps` env steps."""

    def __init__(self, steps: int):
        super().__init__()
        self.steps = steps

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.steps:
            raise KeyboardInterrupt
        return True
