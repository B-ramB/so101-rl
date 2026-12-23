"""So101Reach-v0: move the gripper tip to a goal point with the five arm joints.

The observation and the action are defined by `ReachIO` from joint positions only, so the same policy runs on
`MujocoFollower` here and on the real follower (through `SafeFollower`) later. The contract is in docs/reach.md;
changing it breaks policies trained before.

    import gymnasium as gym
    env = gym.make("so101_rl.envs:So101Reach-v0")

The env applies the same workspace rule as so101-core's `SafeFollower` (`so101.safety.leaves_workspace`): a step that
would take the arm out of the workspace from so101_config/safety.json (the table), narrowed by the env's own
`workspace`, is held. So `SafeFollower` never has to clip or hold this policy on the real arm.

How the task is benchmarked (`so101-rl-eval`) is `EVAL_SPEC` at the end of this module; see docs/evaluation.md.
"""

import math
import time
from collections.abc import Mapping, Sequence
from typing import ClassVar

import gymnasium as gym
import numpy as np
from so101.conventions import GRIPPER
from so101.kinematics import ArmPoints
from so101.safety import SafetyLimits, Workspace, leaves_workspace
from so101.sim.follower import MujocoFollower

from so101_rl.evalspec import Episode, EvalSpec, GoalGrid, Metric, Thresholds
from so101_rl.sim import ARM_JOINTS, SUFFIX, Kinematics, install_scene

SCENE = "scene_reach.xml"
GRIPPER_TARGET = 0.0  # rad, about 10 % open; the gripper does not move the tip

# Observation layout (19 x float32): radians and metres in the base frame.
OBS_SIZE = 19
Q = slice(0, 5)  # measured arm joints
TARGET = slice(5, 10)  # last joint targets sent
EE = slice(10, 13)  # gripper tip, FK of the measured joints
GOAL = slice(13, 16)
GOAL_DELTA = slice(16, 19)  # goal - ee
# Bounds of the observation space: every joint range is within ±pi, and the arm reaches less than 0.5 m.
OBS_HIGH = np.concatenate([np.full(10, np.pi), np.full(6, 1.0), np.full(3, 2.0)]).astype(np.float32)

# Where goals may be, for the tip: in front of the base (x), above the table (z), away from the base column and within
# reach (r, the horizontal distance from the base's z axis). The whole arm must also be inside the workspace.
REACH_GOAL_REGION = Workspace(x_min=0.05, z_min=0.05, r_min=0.12, r_max=0.45)
GOAL_POSE_FRACTION = 0.7  # goals are the FK of poses within this fraction of the soft limits
RESET_RAMP_STEPS = 10  # send_action calls from home to the start pose
RESET_HOLD_STEPS = 5  # then holding it, so the arm starts nearly at rest
MAX_SAMPLE_TRIES = 1000


def arm_positions(obs: Mapping[str, float]) -> np.ndarray:
    """The five arm joint positions (rad) from an observation keyed `"<joint>.pos"`."""
    return np.array([obs[f"{joint}{SUFFIX}"] for joint in ARM_JOINTS], dtype=np.float64)


def _soft_limits(limits: SafetyLimits) -> tuple[np.ndarray, np.ndarray]:
    lower = np.array([limits.joint_limits[joint][0] for joint in ARM_JOINTS])
    upper = np.array([limits.joint_limits[joint][1] for joint in ARM_JOINTS])
    return lower, upper


def _pose(arm: np.ndarray, gripper: float = GRIPPER_TARGET) -> dict[str, float]:
    """Arm positions (5) plus the gripper as {joint: rad}."""
    return {joint: float(value) for joint, value in zip(ARM_JOINTS, arm, strict=True)} | {GRIPPER: gripper}


class ReachIO:
    """The reach task's observation and action, from joint positions only: the same in the sim and on the real arm.

    limits: the soft joint limits and the workspace (`SafetyLimits.load()` reads so101_config/safety.json).
    action_scale: rad per step for an action of 1. It must not exceed `max_step`, so `SafeFollower` never clips.
    workspace: the task's own workspace; it narrows `limits.workspace`, never widens it. `self.limits` has the result.
    kinematics: the tip FK; defaults to `Kinematics()` on the bare arm. The env passes one on its scene model.
    gripper: the fixed gripper target (rad).

        io.reset(obs)                      # targets := the measured joints
        robot.send_action(io.act(action))  # action in [-1, 1]^5 -> {"<joint>.pos": rad}, gripper included
        io.observe(robot.get_observation(), goal)  # 19 x float32
    """

    def __init__(
        self,
        limits: SafetyLimits,
        action_scale: float = 0.05,
        workspace: Workspace | None = None,
        kinematics: Kinematics | None = None,
        gripper: float = GRIPPER_TARGET,
    ):
        self.limits = limits.with_workspace(workspace)
        max_step = min(self.limits.max_step[joint] for joint in ARM_JOINTS)
        if not 0.0 < action_scale <= max_step:
            raise ValueError(
                f"action_scale must be in (0, {max_step}] (the smallest arm max_step in safety.json), so SafeFollower "
                f"never clips this policy; got {action_scale}."
            )
        gripper_lower, gripper_upper = self.limits.joint_limits[GRIPPER]
        if not gripper_lower <= gripper <= gripper_upper:
            raise ValueError(f"gripper target {gripper} is outside its soft limits [{gripper_lower}, {gripper_upper}].")
        self.action_scale = float(action_scale)
        self.gripper = float(gripper)
        self.lower, self.upper = _soft_limits(self.limits)
        self.kinematics = kinematics if kinematics is not None else Kinematics()
        self.arm = ArmPoints()
        self.targets: np.ndarray | None = None  # the five arm joint targets (rad)
        self.held = False  # the last act() was held at the workspace boundary
        self.at_limit = False  # the last act() clamped a target at a soft joint limit
        self.ee: np.ndarray | None = None  # the tip position from the last observe()

    @property
    def workspace(self) -> Workspace:
        return self.limits.workspace

    def reset(self, obs: Mapping[str, float]) -> None:
        """Start from the measured joints: they become the targets (clamped into the soft limits)."""
        self.targets = np.clip(arm_positions(obs), self.lower, self.upper)
        self.held = False
        self.at_limit = False

    def observe(self, obs: Mapping[str, float], goal: Sequence[float]) -> np.ndarray:
        """`[q, target, ee, goal, goal - ee]` as a new 19 x float32 array."""
        self._check_reset()
        goal = np.asarray(goal, dtype=np.float64)
        self.ee = self.kinematics.ee_position(obs)
        return np.concatenate([arm_positions(obs), self.targets, self.ee, goal, goal - self.ee]).astype(np.float32)

    def act(self, action: Sequence[float]) -> dict[str, float]:
        """Action in [-1, 1]^5 (clipped) -> new targets as {"<joint>.pos": rad} for every joint, gripper included.

        Each target changes by `action * action_scale` and is clamped to the soft limits; `at_limit` is True when that
        clamp changed a target (the policy pushed a joint against its limit). When the move would take the arm out of
        the workspace, all targets stay where they are and `held` is True (`so101.safety.leaves_workspace`).
        """
        self._check_reset()
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(len(ARM_JOINTS)), -1.0, 1.0)
        wanted = self.targets + action * self.action_scale
        targets = np.clip(wanted, self.lower, self.upper)
        self.at_limit = bool(np.any(targets != wanted))
        self.held = leaves_workspace(self.pose(), _pose(targets, self.gripper), self.workspace, self.arm)
        if not self.held:
            self.targets = targets
        return {f"{joint}{SUFFIX}": value for joint, value in self.pose().items()}

    def pose(self) -> dict[str, float]:
        """The current targets as {joint: rad}, gripper included."""
        self._check_reset()
        return _pose(self.targets, self.gripper)

    def _check_reset(self) -> None:
        if self.targets is None:
            raise RuntimeError("ReachIO has no targets yet; call reset(observation) first.")


def sample_goal_pose(
    rng: np.random.Generator,
    kinematics: Kinematics,
    limits: SafetyLimits,
    goal_region: Workspace = REACH_GOAL_REGION,
    arm: ArmPoints | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """A random reachable goal: (arm pose (5, rad), goal = the tip position of that pose (3, m)).

    The pose is uniform within `GOAL_POSE_FRACTION` of the soft limits. It is accepted when the tip is inside
    `goal_region` and the whole arm (`ArmPoints`) inside `limits.workspace`, so the arm can hold it.
    """
    arm = arm if arm is not None else ArmPoints()
    lower, upper = _soft_limits(limits)
    for _ in range(MAX_SAMPLE_TRIES):
        pose = rng.uniform(GOAL_POSE_FRACTION * lower, GOAL_POSE_FRACTION * upper)
        q = _pose(pose)
        goal = kinematics.ee_position(q)
        if goal_region.contains(goal) and limits.workspace.arm_excess(arm.positions(q)) == 0.0:
            return pose, goal
    raise RuntimeError(f"No goal found in {MAX_SAMPLE_TRIES} tries: do goal_region and the workspace overlap?")


def sample_goal(
    rng: np.random.Generator,
    kinematics: Kinematics,
    limits: SafetyLimits,
    goal_region: Workspace = REACH_GOAL_REGION,
    arm: ArmPoints | None = None,
) -> np.ndarray:
    """A random reachable goal position (3, m), see `sample_goal_pose`."""
    return sample_goal_pose(rng, kinematics, limits, goal_region, arm)[1]


def sample_start(
    rng: np.random.Generator, limits: SafetyLimits, init_noise: float, arm: ArmPoints | None = None
) -> np.ndarray:
    """A random start pose (5, rad): home (every joint 0) ± `init_noise`, inside the soft limits and the workspace."""
    arm = arm if arm is not None else ArmPoints()
    lower, upper = _soft_limits(limits)
    for _ in range(MAX_SAMPLE_TRIES):
        pose = np.clip(rng.uniform(-init_noise, init_noise, len(ARM_JOINTS)), lower, upper)
        if limits.workspace.arm_excess(arm.positions(_pose(pose))) == 0.0:
            return pose
    raise RuntimeError(f"No start pose inside the workspace in {MAX_SAMPLE_TRIES} tries.")


class ReachEnv(gym.Env):
    """So101Reach-v0 on `MujocoFollower(scene="scene_reach.xml")`. See docs/reach.md for the contract.

    control_hz, episode_s: control rate and episode length; episodes are truncated, never terminated, so the policy
        learns to reach and hold.
    action_scale: rad per step for an action of 1 (`ReachIO`).
    success_m: the tip is within this distance of the goal (`info["is_success"]`).
    success_bonus, action_cost, workspace_cost, contact_cost: reward terms, see `step`. 0 turns a term off.
    init_noise: the start pose is home ± this (rad) per arm joint.
    limits: `SafetyLimits`; None loads so101_config/safety.json.
    workspace: the task's own workspace, narrowing the one in `limits` (sampling, and the hold in `ReachIO`).
    goal_region: where random goals may be, for the tip (and `options["goal"]` must be).
    render_mode: "human" opens the MuJoCo viewer and runs in real time.
    """

    metadata: ClassVar[dict] = {"render_modes": ["human"], "render_fps": 30}

    def __init__(
        self,
        control_hz: int = 30,
        episode_s: float = 4.0,
        action_scale: float = 0.05,
        success_m: float = 0.02,
        success_bonus: float = 0.1,
        action_cost: float = 0.01,
        init_noise: float = 0.3,
        limits: SafetyLimits | None = None,
        workspace: Workspace | None = None,
        goal_region: Workspace = REACH_GOAL_REGION,
        workspace_cost: float = 0.1,
        contact_cost: float = 0.1,
        render_mode: str | None = None,
    ):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']} or None, got {render_mode!r}")
        if init_noise < 0:
            raise ValueError(f"init_noise must be >= 0, got {init_noise}")
        self.metadata = {**self.metadata, "render_fps": control_hz}
        self.render_mode = render_mode
        self.control_hz = control_hz
        self.max_steps = round(episode_s * control_hz)
        self.success_m = success_m
        self.success_bonus = success_bonus
        self.action_cost = action_cost
        self.workspace_cost = workspace_cost
        self.contact_cost = contact_cost
        self.init_noise = init_noise
        self.goal_region = goal_region

        limits = limits if limits is not None else SafetyLimits.load()
        self.robot = MujocoFollower(control_hz=control_hz, viewer=render_mode == "human", scene=install_scene(SCENE))
        self.robot.connect()
        try:
            model = self.robot.model
            self.io = ReachIO(limits, action_scale, workspace, Kinematics(model))
            self._mocap = int(model.body("goal").mocapid[0])
            self._floor = model.geom("floor").id
            # Geoms that move with the arm: their body is not welded to the world (the base and the floor are).
            self._moving_geoms = np.flatnonzero(model.body_weldid[model.geom_bodyid] != 0)
        except BaseException:
            self.robot.disconnect()
            raise
        self.limits = self.io.limits  # with the task's workspace

        self.observation_space = gym.spaces.Box(-OBS_HIGH, OBS_HIGH, dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(len(ARM_JOINTS),), dtype=np.float32)
        self.goal = np.zeros(3)
        self._steps = 0
        self._next_frame = 0.0
        self._q = np.zeros(len(ARM_JOINTS))  # measured arm joints after the last reset or step
        self._t = 0.0  # the sim time then (s)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        """Home, a new goal (or `options["goal"]`), then drive to a random start pose with `send_action`.

        The start pose is drawn first, so a seed gives the same start pose with or without `options["goal"]`.
        """
        super().reset(seed=seed)
        options = options or {}
        self.robot.reset()
        start = sample_start(self.np_random, self.limits, self.init_noise, self.io.arm)
        if options.get("goal") is not None:
            self.goal = self._checked_goal(options["goal"])
        else:
            self.goal = sample_goal(self.np_random, self.io.kinematics, self.limits, self.goal_region, self.io.arm)
        self.robot.data.mocap_pos[self._mocap] = self.goal

        home = arm_positions(self.robot.get_observation())
        for i in range(1, RESET_RAMP_STEPS + 1):
            self.robot.send_action(self._action(home + (start - home) * i / RESET_RAMP_STEPS))
        for _ in range(RESET_HOLD_STEPS):
            self.robot.send_action(self._action(start))

        obs = self.robot.get_observation()
        self.io.reset(obs)
        observation = self.io.observe(obs, self.goal)
        self._steps = 0
        self._q, self._t = arm_positions(obs), float(self.robot.data.time)
        self._next_frame = time.perf_counter()
        return observation, self._info(held=False, contact=False, joint_limit=False, joint_speed=0.0)

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        """reward = -distance + success_bonus·[distance < success_m] - action_cost·‖a‖²
        - workspace_cost·[step held at the workspace] - contact_cost·[the arm touches the floor]

        `info["reward_terms"]` has each term with its sign; the reward is their sum. `info["joint_limit"]` and
        `info["joint_speed"]` are not in the reward: they are for evaluation (`EVAL_SPEC`).
        """
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.robot.send_action(self.io.act(action))
        measured = self.robot.get_observation()
        observation = self.io.observe(measured, self.goal)
        self._steps += 1

        held, contact = self.io.held, self._touches_floor()
        info = self._info(held, contact, self.io.at_limit, self._joint_speed(arm_positions(measured)))
        info["reward_terms"] = {
            "distance": -info["distance"],
            "success": self.success_bonus * info["is_success"],
            "action": -self.action_cost * float(np.sum(action**2)),
            "workspace": -self.workspace_cost * held,
            "contact": -self.contact_cost * contact,
        }
        reward = sum(info["reward_terms"].values())
        if self.render_mode == "human":
            self._pace()
        return observation, float(reward), False, self._steps >= self.max_steps, info

    def render(self) -> None:
        """Nothing to do: with render_mode="human" the viewer is synced on every step."""

    def close(self) -> None:
        if self.robot.is_connected:
            self.robot.disconnect()

    def _action(self, arm: np.ndarray) -> dict[str, float]:
        return {f"{joint}{SUFFIX}": value for joint, value in _pose(arm, self.io.gripper).items()}

    def _checked_goal(self, goal) -> np.ndarray:
        goal = np.asarray(goal, dtype=np.float64)
        if goal.shape != (3,) or not np.all(np.isfinite(goal)):
            raise ValueError(f'options["goal"] must be three finite numbers [x, y, z] in metres, got {goal!r}')
        if not self.goal_region.contains(goal):
            raise ValueError(f'options["goal"] {goal.tolist()} is outside the goal region {self.goal_region}')
        return goal

    def _info(self, held: bool, contact: bool, joint_limit: bool, joint_speed: float) -> dict:
        distance = float(np.linalg.norm(self.goal - self.io.ee))
        return {
            "distance": distance,
            "is_success": distance < self.success_m,
            "held": held,
            "contact": contact,
            "joint_limit": joint_limit,
            "joint_speed": joint_speed,
        }

    def _joint_speed(self, q: np.ndarray) -> float:
        """The fastest arm joint over the last step (rad/s): max |dq| / dt, with dt on the sim's clock.

        A step is whole physics steps (17 of 2 ms at 30 Hz: 0.034 s, not 1/30 s), so the sim time is the true dt.
        """
        t = float(self.robot.data.time)
        dt = t - self._t
        speed = float(np.max(np.abs(q - self._q)) / dt) if dt > 0 else 0.0
        self._q, self._t = q, t
        return speed

    def _touches_floor(self) -> bool:
        pairs = self.robot.data.contact.geom  # (ncon, 2) geom ids of the active contacts
        if len(pairs) == 0:
            return False
        on_floor = pairs == self._floor
        other = np.where(on_floor[:, 0], pairs[:, 1], np.where(on_floor[:, 1], pairs[:, 0], -1))
        return bool(np.isin(other, self._moving_geoms).any())

    def _pace(self) -> None:
        """Real time for the viewer: wait until the next frame is due."""
        self._next_frame += 1.0 / self.control_hz
        delay = self._next_frame - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self._next_frame = time.perf_counter()


# --- evaluation: how so101-rl-eval benchmarks this task (registered in so101_rl.envs.EVAL_SPECS) -----------------------


def _steps_to_success(episode: Episode) -> int | None:
    """Steps until the tip was first within `success_m` (0: it started there); None if it never was."""
    for step, info in enumerate(episode.infos):
        if info.get("is_success"):
            return step
    return None


def _time_in_zone(episode: Episode) -> float | None:
    """The fraction of the steps with the tip within `success_m`."""
    return float(episode.flags("is_success").mean()) if episode.length else None


def _max_joint_speed(episode: Episode) -> float | None:
    """The fastest any arm joint moved over the episode (rad/s, `info["joint_speed"]`)."""
    speeds = episode.values("joint_speed")
    return float(np.nanmax(speeds)) if speeds.size and not np.all(np.isnan(speeds)) else None


def _goal(axis: int):
    return lambda episode: float(episode.observations[0][GOAL][axis])


# The goal map (`so101-rl-eval --grid`): 5 radii x 4 heights x 5 angles over where training goals are. The ranges are
# the 1st-99th percentiles of 50 000 goals drawn with `sample_goal` (seed 0, the default safety.json), rounded inwards:
# radius 0.128-0.445 m, height 0.054-0.503 m, angle -64.7-64.6 deg (docs/evaluation.md#goal-map-so101-rl-eval---grid).
REACH_GRID = GoalGrid(radius=(0.14, 0.44, 5), height=(0.06, 0.48, 4), angle=(-math.radians(64), math.radians(64), 5))
REACHABLE_SAMPLES = 50_000  # goals drawn as in training, to decide which grid goals are like them
REACHABLE_SEED = 30_000  # used nowhere else


def training_goals(env: gym.Env, n: int | None = None, seed: int = REACHABLE_SEED) -> np.ndarray:
    """(n, 3): goals drawn as `env` draws them in training (`sample_goal` on its limits and goal region)."""
    reach = env.unwrapped
    rng = np.random.default_rng(seed)
    n = REACHABLE_SAMPLES if n is None else n
    return np.array(
        [sample_goal(rng, reach.io.kinematics, reach.limits, reach.goal_region, reach.io.arm) for _ in range(n)]
    )


def reachable_goal_filter(env: gym.Env, goals: np.ndarray, samples: int | None = None) -> np.ndarray:
    """(N,) bool: which `goals` (N, 3) are fair to test, i.e. like the goals the policy trained on.

    A goal counts when it is inside the env's goal region (`ReachEnv` rejects any other) and within `success_m` of one
    of `samples` goals drawn as in training (`training_goals`, 50 000 by default). No inverse kinematics: a goal next to
    a training goal is reachable with the arm inside the workspace, because that training goal is. Training goals are
    uniform in joint space, not in space, so a region the arm rarely trains on (low and close) can count as not like
    them although the arm reaches it.
    """
    reach = env.unwrapped
    goals = np.asarray(goals, dtype=np.float64).reshape(-1, 3)
    inside = np.array([reach.goal_region.contains(goal) for goal in goals], dtype=bool)
    if not inside.any():
        return inside
    reference = training_goals(env, samples)
    nearest = np.full(len(goals), np.inf)
    for start in range(0, len(reference), 10_000):  # 10 000 x N distances at a time
        chunk = reference[start : start + 10_000]
        distances = np.linalg.norm(goals[:, None, :] - chunk[None, :, :], axis=2)
        nearest = np.minimum(nearest, distances.min(axis=1))
    return inside & (nearest <= reach.success_m)


EVAL_SPEC = EvalSpec(
    name="reach",
    version=1,
    success="is_success",
    safety=("held", "joint_limit", "contact"),
    metrics={
        "final_distance": Metric(lambda ep: float(ep.last("distance")), "m", ("mean", "median", "p90", "max")),
        "steps_to_success": Metric(_steps_to_success, "steps", ("mean", "median", "max")),
        "time_in_zone": Metric(_time_in_zone, "fraction", ("mean",)),
        "max_joint_speed": Metric(_max_joint_speed, "rad/s", ("mean", "max")),
        "goal_x": Metric(_goal(0), "m", ()),
        "goal_y": Metric(_goal(1), "m", ()),
        "goal_z": Metric(_goal(2), "m", ()),
    },
    validated=Thresholds(min_success=0.90, min_lower=0.85),
    grid=REACH_GRID,
    grid_filter=reachable_goal_filter,
)
