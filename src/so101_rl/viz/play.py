"""What `so101-rl-play` adds to so101-core's Rerun `Visualizer`: the policy's actions, the goal, the tip and its distance.

The Visualizer (`so101.viz.rerun_arm`) already shows the arm and, per joint, what the policy sent to SafeFollower
(`command`, labelled "policy"), what SafeFollower sent on (`sent`) and what the arm measured, with their velocities and,
in the sim, the reported velocity and effort. This module logs only what the policy knows on top of that, into the
same recording at the time `Visualizer.log_step` set, and shows it in one more tab (`play_views`, passed as the
Visualizer's `extra_views`):

    policy/action/<joint>   the policy's output, in [-1, 1] (before ReachIO scales it into a target change)
    task/distance           tip to goal, m
    task/goal               the goal: a sphere of the success radius
    task/tip, task/trail    the gripper tip (FK of the measured joints, as the policy sees it) and its path
    task/log                each goal and its result
"""

from collections.abc import Sequence

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from so101.viz.rerun_arm import TIME, WINDOW_S, Visualizer

from so101_rl.envs.reach import EE
from so101_rl.policy import PolicyStep
from so101_rl.sim import ARM_JOINTS
from so101_rl.viz.recording import CRITICAL, GOAL, GOOD, RUN_COLORS, rgb

TIP_RADIUS = 0.006  # m
TRAIL_RADIUS = 0.002  # m


def play_views() -> list[rrb.Container]:
    """The Policy tab: tip to goal, the policy's actions, and the goal log."""
    window = rrb.VisibleTimeRange(
        TIME,
        start=rrb.TimeRangeBoundary.cursor_relative(seconds=-WINDOW_S),
        end=rrb.TimeRangeBoundary.cursor_relative(seconds=0.0),
    )
    return [
        rrb.Vertical(
            rrb.TimeSeriesView(origin="/task/distance", name="Tip to goal (m)", time_ranges=window),
            rrb.TimeSeriesView(origin="/policy/action", name="Policy action, per joint [-1, 1]", time_ranges=window),
            rrb.TextLogView(origin="/task/log", name="Goals"),
            name="Policy",
        )
    ]


class PolicyLog:
    """Logs a `run_policy` run on top of a core `Visualizer`, into its recording.

    Call `goal` before each goal, `step` after `Visualizer.log_step` (which sets the time), `result` after each goal.
    success_m: the run's success distance: the goal sphere's radius, and when the tip turns green.
    """

    def __init__(self, visualizer: Visualizer, success_m: float):
        self.recording = visualizer.recording
        self.success_m = success_m
        self._goal: tuple[int, np.ndarray] | None = None  # logged at the next step, once the time is set
        self._trail: list[np.ndarray] = []
        self.recording.log("task/distance", rr.SeriesLines(names="distance", colors=[rgb(RUN_COLORS[0])]), static=True)
        for i, joint in enumerate(ARM_JOINTS):
            style = rr.SeriesLines(names=joint, colors=[rgb(RUN_COLORS[i])])
            self.recording.log(f"policy/action/{joint}", style, static=True)

    def goal(self, index: int, goal: Sequence[float]) -> None:
        self._goal = (index, np.asarray(goal, dtype=np.float64))
        self._trail = []

    def step(self, step: PolicyStep) -> None:
        rec = self.recording
        if self._goal is not None:
            index, goal = self._goal
            self._goal = None
            rec.log("task/goal", rr.Points3D([goal], radii=[self.success_m], colors=[GOAL]))
            where = ", ".join(f"{v:.3f}" for v in goal)
            rec.log("task/log", rr.TextLog(f"goal {index + 1}: [{where}] m", level="INFO"))
        tip = np.asarray(step.obs[EE], dtype=np.float64)
        self._trail.append(tip)
        color = rgb(GOOD) if step.distance < self.success_m else rgb(RUN_COLORS[0])
        rec.log("task/tip", rr.Points3D([tip], radii=[TIP_RADIUS], colors=[color]))
        rec.log("task/trail", rr.LineStrips3D([self._trail], radii=[TRAIL_RADIUS], colors=[rgb(RUN_COLORS[0])]))
        rec.log("task/distance", rr.Scalars(step.distance))
        for joint, value in zip(ARM_JOINTS, np.asarray(step.action).reshape(-1), strict=True):
            rec.log(f"policy/action/{joint}", rr.Scalars(float(value)))

    def result(self, index: int, goal: Sequence[float], distance: float) -> None:
        reached = distance < self.success_m
        text = f"goal {index + 1}: final distance {distance * 100:.1f} cm, {'reached' if reached else 'missed'}"
        self.recording.log("task/log", rr.TextLog(text, level="INFO", color=rgb(GOOD) if reached else rgb(CRITICAL)))
