"""Pure-ARI EpisodeAPI bridge over RoboDojo's public TASK_ENV interface.

Interacts with `TASK_ENV` strictly through its three public methods:
  - `TASK_ENV.get_obs()`
  - `TASK_ENV.take_action(action)`
  - `TASK_ENV.is_episode_end()`

Zero access to `robot_manager`, `camera_manager`, `reward_manager`, `step_lim`,
`step_limit`, `take_action_cnt`, `success`, `end_flag`, or internal evaluator state.
Only public RGB, public proprioceptive `obs["state"]`, public instructions, and
static ARX-X5 hardware calibration cross the tool boundary.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ari.adapters.robodojo.kinematics import (
    BadRequest,
    GRIPPER_STEPS,
    NoDepth,
    SETTLE_MAX_STEPS,
    SETTLE_TOL_RAD,
    TCP_OFFSET_M,
    WORKSPACE,
    geometry,
    motion,
    tool_rotation,
)
from ari.adapters.robodojo.x5_embodiment import (
    DUAL_X5_BASE_POSES,
    X5A_JOINT_LIMITS,
    X5CPUPlanner,
    discover_action_keys,
    extract_camera_calibration_from_obs,
    extract_ee_pose_from_obs,
    extract_gripper_norm_from_obs,
    extract_joints_from_obs,
)

CAMERAS = {"cam_head": "head", "cam_left_wrist": "wrist_l", "cam_right_wrist": "wrist_r"}


def _blank_cameras(observations: dict) -> list[list]:
    """Return [[env_id, cam_name], ...] for any missing, non-finite, or all-black RGB frame."""
    bad = []
    for env_id, obs in observations.items():
        vision = obs.get("vision", {}) if isinstance(obs, dict) else {}
        for name in CAMERAS:
            pixels = np.asarray(vision.get(name, {}).get("color", []))
            if (
                pixels.ndim != 3
                or pixels.shape[-1] < 3
                or not pixels.size
                or not np.isfinite(pixels).all()
                or not np.any(pixels[..., :3])
            ):
                bad.append([env_id, name])
    return bad


def plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path: Path | str, value: Any) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Arm:
    """Public-observation arm state backed purely by `EpisodeAPI.raw_obs()['state']`."""

    def __init__(self, api: "EpisodeAPI", tag: str) -> None:
        self._api = api
        self.tag = tag
        self._planner = X5CPUPlanner(tag)
        self.home_joints = self.joints().copy()
        self.joint_target = self.home_joints.copy()
        self.gripper_target = extract_gripper_norm_from_obs(api.raw_obs(), tag, fallback=1.0)
        self.tcp_to_ee = np.eye(4, dtype=float)
        self.tcp_to_ee[0, 3] = -TCP_OFFSET_M

    def ee(self) -> np.ndarray:
        return extract_ee_pose_from_obs(self._api.raw_obs(), self.tag)

    def tcp(self) -> np.ndarray:
        return self.ee() @ np.linalg.inv(self.tcp_to_ee)

    def joints(self) -> np.ndarray:
        return extract_joints_from_obs(self._api.raw_obs(), self.tag)

    def gripper(self) -> float:
        return self.gripper_target

    def measured_gripper_norm(self) -> float:
        return extract_gripper_norm_from_obs(self._api.raw_obs(), self.tag, fallback=self.gripper_target)


class EpisodeAPI:
    geometry = geometry
    motion = motion

    def __init__(self, env: Any, output: Path | str) -> None:
        self._env = env
        self._output = Path(output)
        self._step = 0
        self.commands_used = 0
        self.stop_reason: str | None = None
        self._raw_obs: dict[str, Any] | None = None
        self._cached_obs: dict[str, Any] | None = None
        # Prime initial public observation once via public get_obs()
        init_obs = self.raw_obs()
        self.action_keys = discover_action_keys(init_obs)
        self.arms = {tag: Arm(self, tag) for tag in ("left", "right")}
        self._action_log = (self._output / "actions.jsonl").open("w", encoding="utf-8")

    def close(self) -> None:
        self._action_log.close()

    def raw_obs(self) -> dict[str, Any]:
        """Return latest public observation dict from `TASK_ENV.get_obs()`, cached until next action."""
        if self._raw_obs is None:
            for _ in range(31):
                obs = self._env.get_obs()
                if not isinstance(obs, dict):
                    raise RuntimeError("TASK_ENV.get_obs() must return a dict")
                if not _blank_cameras({0: obs}):
                    self._raw_obs = obs
                    break
            else:
                raise RuntimeError("RGB remained blank during render-only retries")
        return self._raw_obs

    def step_action(self, action: dict[str, Any]) -> None:
        """Dispatch one public action dict via `TASK_ENV.take_action` and invalidate obs cache."""
        self._env.take_action(action)
        self._step += 1
        self._raw_obs = None
        self._cached_obs = None

    @property
    def step(self) -> int:
        return self._step

    @property
    def over(self) -> bool:
        return self.stop_reason is not None or bool(self._env.is_episode_end())

    def arm(self, tag: str) -> Arm:
        if tag not in self.arms:
            raise BadRequest(f"Unknown arm {tag}")
        return self.arms[tag]

    def planner(self, tag: str) -> X5CPUPlanner:
        return self.arm(tag)._planner

    def robot_base_pose(self, tag: str) -> list[float]:
        pos, quat = DUAL_X5_BASE_POSES[tag]
        return [*pos, *quat]

    def stop(self, reason: str) -> None:
        """Mark policy-side stop without ever mutating evaluator internal state."""
        self.stop_reason = reason

    def observe(self) -> dict[str, Any]:
        if self._cached_obs is not None:
            return self._cached_obs
        obs = self.raw_obs()
        result: dict[str, Any] = {"png": {}, "cameras": {}, "depth": NoDepth()}
        for name, short in CAMERAS.items():
            rgb = np.asarray(obs["vision"][name]["color"], dtype=np.uint8)
            height, width = int(rgb.shape[0]), int(rgb.shape[1])
            K, T = extract_camera_calibration_from_obs(obs, name, width, height)
            buffer = io.BytesIO()
            Image.fromarray(rgb[:, :, :3]).save(buffer, format="PNG")
            calibration = {
                "intrinsics": K.tolist(),
                "extrinsics_world": T.tolist(),
                "size": [width, height],
            }
            for key in (name, short):
                result["png"][key] = buffer.getvalue()
                result["cameras"][key] = calibration
        self._cached_obs = result
        return result

    def state(self) -> dict[str, Any]:
        value: dict[str, Any] = dict(
            step=self.step,
            sim_time_s=self.step / motion.CONTROL_HZ,
            budget_left=60 - self.commands_used,
            episode_over=self.over,
            cameras=self.observe()["cameras"],
        )
        for tag, arm in self.arms.items():
            pose = arm.tcp()
            value[tag] = dict(
                tcp_pos=pose[:3, 3].tolist(),
                tcp_quat=geometry.matrix_to_pose(pose)[3:],
                tcp_rpy=geometry.rpy_deg(pose[:3, :3]),
                approach_dir=pose[:3, 0].tolist(),
                open_dir=pose[:3, 1].tolist(),
                gripper=arm.gripper(),
                joints=arm.joints().tolist(),
            )
        return value

    def save_observation(self, directory: Path | str) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        obs_bundle = self.observe()
        for name, short in CAMERAS.items():
            (directory / f"{short}.png").write_bytes(obs_bundle["png"][name])
        write_json(directory / "state.json", self.state())

    def run(self, sequences: dict[str, Any]) -> bool:
        sequences = {tag: np.asarray(seq, float) for tag, seq in sequences.items()}
        for tag, seq in sequences.items():
            if seq.ndim != 2 or seq.shape[1] != 6 or not len(seq) or not np.isfinite(seq).all():
                raise BadRequest("Invalid joint sequence")
        count = max((len(seq) for seq in sequences.values()), default=0)
        for index in range(count):
            if self.over:
                return False
            action: dict[str, Any] = {}
            for tag, arm in self.arms.items():
                if tag in sequences:
                    arm.joint_target = sequences[tag][min(index, len(sequences[tag]) - 1)].copy()
                action[self.action_keys[tag]["arm"]] = arm.joint_target.tolist()
                action[self.action_keys[tag]["gripper"]] = [float(arm.gripper_target)]
            self.step_action(action)
            self._action_log.write(json.dumps(dict(step=self.step, action=action)) + "\n")
            self._action_log.flush()
        return not self.over

    def hold(self, steps: int) -> bool:
        return (
            self.run({tag: np.tile(arm.joint_target, (int(steps), 1)) for tag, arm in self.arms.items()})
            if steps
            else not self.over
        )

    def set_gripper(self, arm: Arm, value: float) -> bool:
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise BadRequest("Gripper opening must be in [0,1]")
        arm.gripper_target = float(value)
        return self.hold(GRIPPER_STEPS)

    def _plan(
        self,
        arm: Arm,
        target: np.ndarray,
        joints: np.ndarray | None = None,
        start_ee: np.ndarray | None = None,
    ) -> np.ndarray:
        return motion.plan_line(
            self.planner(arm.tag),
            None,
            arm.joints() if joints is None else joints,
            arm.ee() if start_ee is None else start_ee,
            target @ arm.tcp_to_ee,
            X5A_JOINT_LIMITS,
        )

    def move_tcp(self, arm: Arm, target: np.ndarray, feedback: dict[str, Any]) -> int:
        target = np.asarray(target, float).copy()
        if target.shape != (4, 4) or not np.isfinite(target).all():
            raise BadRequest("Expected finite 4x4 TCP pose")
        original = target.copy()
        for i, axis in enumerate("xyz"):
            target[i, 3] = np.clip(target[i, 3], *WORKSPACE[axis])
        feedback.update(plan_ok=False, workspace_limited=not np.allclose(target, original), clipped=False)
        if self.over:
            feedback["plan_fail_reason"] = "episode_over"
            return 3
        try:
            sequence = self._plan(arm, target)
        except motion.PlanFailure as exc:
            feedback.update(plan_fail_reason=exc.reason, plan_detail=exc.detail)
            return 2
        alive = self.run({arm.tag: sequence})
        settle = 0
        while alive and settle < SETTLE_MAX_STEPS and np.max(np.abs(arm.joints() - arm.joint_target)) > SETTLE_TOL_RAD:
            alive = self.hold(1)
            settle += 1
        reached = arm.tcp()
        feedback.update(
            plan_ok=True,
            plan_fail_reason=None,
            settled=bool(np.max(np.abs(arm.joints() - arm.joint_target)) <= SETTLE_TOL_RAD),
            settle_steps=settle,
            error_m=float(np.linalg.norm(reached[:3, 3] - target[:3, 3])),
            error_deg=geometry.angle_between_deg(reached[:3, :3], target[:3, :3]),
            reached_tcp=dict(
                pos=reached[:3, 3].tolist(),
                quat=geometry.matrix_to_pose(reached)[3:],
                rpy=geometry.rpy_deg(reached[:3, :3]),
            ),
        )
        return 0 if alive else 3

    def estimate_tcp_chain(self, arm: Arm, stages: list[tuple[str, np.ndarray]]) -> dict[str, Any]:
        joints, ee = arm.joints(), arm.ee()
        costs = []
        try:
            for label, target in stages:
                seq = self._plan(arm, target, joints, ee)
                costs.append(dict(stage=label, action_steps=len(seq)))
                joints, ee = seq[-1], target @ arm.tcp_to_ee
            return dict(estimate_ok=True, stage_costs=costs)
        except motion.PlanFailure as exc:
            return dict(estimate_ok=False, stage_costs=costs, plan_fail_reason=exc.reason)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise BadRequest(message)


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.parser = Parser(prog="robo", add_help=False)
        subs = self.parser.add_subparsers(dest="command", required=True)
        self.commands = {}
        manuals = [self.root / "interface/INTERFACE.md"]
        for name in ("obs", "status", "done"):
            subs.add_parser(name, add_help=False)
        for name in ("move", "rotate", "point", "gripper", "home", "wait"):
            p = subs.add_parser(name, add_help=False)
            if name == "wait":
                p.add_argument("sec", type=float)
                continue
            p.add_argument("arm", choices=["left", "right", "both"] if name == "home" else ["left", "right"])
            if name == "move":
                for axis in "xyz":
                    p.add_argument(f"--d{axis}", type=float, default=0.0)
            elif name == "rotate":
                for axis in ("roll", "pitch", "yaw"):
                    p.add_argument(f"--{axis}", type=float, default=0.0)
                p.add_argument("--frame", choices=["world", "tool"], default="world")
            elif name == "point":
                p.add_argument("preset", choices=["down", "forward", "down45"])
                p.add_argument("--open", choices=["x", "y", "z"], required=True)
            elif name == "gripper":
                p.add_argument("value")
        if (self.root / "interface/INTERFACE.md").is_file():
            self.manual = manuals[0].read_text()
        else:
            self.manual = ""
        self.last_result = {}

    def execute(self, api, argv):
        if argv and argv[0] == "robo":
            argv = argv[1:]
        if argv == ["--help"]:
            return dict(help=self.parser.format_help(), manual=self.manual), 0
        try:
            args = vars(self.parser.parse_args(argv))
            name = args.pop("command")
            if any(isinstance(v, float) and not np.isfinite(v) for v in args.values()):
                raise BadRequest("All numeric arguments must be finite")
            if api.over:
                return dict(episode_over=True, step=api.step), 3
            budget = name not in ("obs", "status", "done")
            if name in self.commands:
                budget = self.commands[name][1].get("budget", False)
            before = api.step
            if budget:
                if api.commands_used >= 60:
                    api.stop("command_budget")
                    return dict(episode_over=True, reason="command_budget", step=api.step), 3
                api.commands_used += 1
            feedback = dict(command=name, args=args, step_before=before)
            code = 0
            if name == "obs":
                feedback["cameras"] = list(CAMERAS.values())
            elif name == "status":
                feedback["state"] = api.state()
            elif name == "done":
                api.stop("agent_done")
                feedback["reason"] = "agent_done"
            elif name == "wait":
                if not 0 <= args["sec"] <= 2.0:
                    raise BadRequest("Wait seconds must be in [0, 2]")
                steps = int(round(args["sec"] * motion.CONTROL_HZ))
                if not api.hold(steps):
                    code = 3
            elif name == "home":
                targets = ("left", "right") if args["arm"] == "both" else (args["arm"],)
                seqs = {t: motion.time_path(np.stack([api.arm(t).joints(), api.arm(t).home_joints])) for t in targets}
                if not api.run(seqs):
                    code = 3
            elif name == "gripper":
                val = args["value"]
                val = 1.0 if val == "open" else 0.0 if val == "close" else float(val)
                if not api.set_gripper(api.arm(args["arm"]), val):
                    code = 3
            elif name in ("move", "rotate", "point"):
                arm = api.arm(args["arm"])
                target = arm.tcp().copy()
                if name == "move":
                    target[:3, 3] += [args["dx"], args["dy"], args["dz"]]
                elif name == "rotate":
                    delta = geometry.rotation_from_rpy_deg(args["roll"], args["pitch"], args["yaw"])
                    target[:3, :3] = target[:3, :3] @ delta if args["frame"] == "tool" else delta @ target[:3, :3]
                else:
                    target[:3, :3] = tool_rotation(args["preset"], args["open"], target[:3, :3])
                code = api.move_tcp(arm, target, feedback)
            else:
                result = self.commands[name][0](api, **args)
                if isinstance(result, tuple):
                    extra, code = result
                    feedback.update(extra)
                elif isinstance(result, dict):
                    feedback.update(result)
            feedback.update(
                step_after=api.step,
                action_steps=api.step - before,
                sim_time_s=api.step / motion.CONTROL_HZ,
                budget_left=60 - api.commands_used,
                episode_over=api.over,
            )
            self.last_result = feedback
            return feedback, code
        except BadRequest as exc:
            return dict(error=str(exc), step=api.step), 2
