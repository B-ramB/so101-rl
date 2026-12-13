"""Gymnasium environments for the SO-101 follower. Importing this module registers them.

    import gymnasium as gym
    env = gym.make("so101_rl.envs:So101Reach-v0")   # the module:id form imports this module first

The `module:id` form also works in subprocess workers (e.g. SB3's SubprocVecEnv), which do not inherit the registry.
The entry points are strings, so MuJoCo is only imported when an env is made.

Each env also registers how it is benchmarked: `EVAL_SPECS` maps the env id to its `EvalSpec` (`so101_rl.evalspec`),
as a `"module:attribute"` string for the same reason. `so101_rl.evaluate.eval_spec(env_id)` resolves it.
"""

from gymnasium.envs.registration import register

# env id -> "module:attribute" of its EvalSpec
EVAL_SPECS: dict[str, str] = {}


def register_eval_spec(env_id: str, entry_point: str) -> None:
    """Register the `EvalSpec` of `env_id` (a bare id, e.g. `So101Reach-v0`) as `"module:attribute"`."""
    if ":" not in entry_point:
        raise ValueError(f"entry_point must be 'module:attribute', got {entry_point!r}")
    EVAL_SPECS[env_id] = entry_point


register(id="So101Reach-v0", entry_point="so101_rl.envs.reach:ReachEnv")
register_eval_spec("So101Reach-v0", "so101_rl.envs.reach:EVAL_SPEC")
