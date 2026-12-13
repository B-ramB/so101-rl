"""Run folders for tests (an untrained run, the newest finished reach run in this repo's runs/) and a Ctrl+C.

Imported by the test modules (pytest puts tests/ on sys.path); conftest.py has already pointed SO101_HOME at a temp
dir by then.
"""

import json
from pathlib import Path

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
