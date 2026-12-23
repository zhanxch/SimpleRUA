"""Hardware-grounded kinematic validation, smooth retiming, and public-API execution for ARX-X5.

Derived from public ARX-X5 hardware specifications (`X5A.urdf` joint limits,
5.0 rad/s actuator velocity limit at 25 Hz, 0.088 m parallel-jaw span) and public
`TASK_ENV` observations (`get_obs`, `take_action`, `is_episode_end`).
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .action_targets import TCP_OFFSET_M, compile_targets
from .kinematics import symbolic_tool_rotation
from .rag_execution import validate_delta_actions
from .x5_embodiment import (
    DUAL_X5_BASE_POSES,
    X5A_BRANCH_FLIP_RAD,
    X5A_JOINT_LIMITS,
    X5A_MAX_GRIPPER_WIDTH_M,
    X5A_MAX_JOINT_STEP_RAD,
)

GUARDRAIL_MODES = ("on", "off")

MAX_ROW_TRANS_M = 0.035
MAX_ROW_ROT_RAD = 0.35
# Physically-matched ARX-X5 25 Hz step bounds (within 5.0 rad/s actuator velocity spec).
COMFORT_ROW_TRANS_M = 0.022
COMFORT_ROW_ROT_RAD = 0.15
# Long-range empty-hand transit compression: only when every moving arm is strictly
# fully open (gripper == 1.0) with no gripper transition and >=4 cm travel, compress
# overly conservative transits to the existing ARX-X5 comfort cruise bounds
# (COMFORT_ROW_TRANS_M, COMFORT_ROW_ROT_RAD). Closed/partial-jaw segments (<1.0),
# stationary holds, gripper transitions, and <4 cm fine segments are preserved verbatim.
TRANSIT_COMPRESS_MIN_TRANS_M = 0.04
GRIPPER_FULLY_OPEN_TOL = 1e-3

# Public ARX-X5 parallel-jaw span (URDF joint7/joint8: [0.0, 0.044] m each -> 0.088 m).
X5_MAX_GRIPPER_WIDTH_M = X5A_MAX_GRIPPER_WIDTH_M
GRIPPER_CLOSED_CMD_THRESH = 0.10

# Public dual_x5 shoulder base coordinates from dual_x5.yml.
X5_DEFAULT_SHOULDER_BASE_XYZ: dict[str, tuple[float, float, float]] = {
    side: DUAL_X5_BASE_POSES[side][0] for side in ("left", "right")
}


def canonical_arm_name(raw_arm: str | None) -> str:
    if not raw_arm:
        return "unknown"
    text = str(raw_arm).lower()
    if text.startswith("left"):
        return "left"
    if text.startswith("right"):
        return "right"
    return str(raw_arm)


def format_tracking_error_abort(
    tracking_error_m: dict[str, float],
    error_xyz_m: dict[str, list[float]],
    *,
    threshold_m: float = 0.04,
) -> dict[str, Any]:
    offending_arm = max(tracking_error_m, key=lambda k: float(tracking_error_m[k]))
    max_err = float(tracking_error_m[offending_arm])
    vec = [round(float(v), 4) for v in error_xyz_m.get(offending_arm, [0.0, 0.0, 0.0])]
    guidance = (
        f"{offending_arm} TCP tracking residual reached {max_err * 100.0:.1f} cm "
        f"(> {threshold_m * 100.0:.1f} cm threshold; target - actual = {vec} m). "
        "Likely physical obstruction, tabletop/fixture contact, or overly rapid step. "
        "Inspect live RGB before retreating or adjusting trajectory."
    )
    return {
        "failure_mode": "TRACKING_ERROR_ABORT",
        "abort_reason": "tracking_error_abort",
        "offending_arm": offending_arm,
        "tracking_error_m": round(max_err, 4),
        "error_xyz_m": vec,
        "per_arm_error_xyz_m": {
            side: [round(float(v), 4) for v in vals] for side, vals in error_xyz_m.items()
        },
        "actionable_guidance": guidance,
    }


def measure_gripper_proprioception(
    api: Any,
    *,
    closed_cmd_thresh: float = GRIPPER_CLOSED_CMD_THRESH,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Read gripper proprioception strictly from public `obs['state']` (zero internal manager calls)."""
    per_arm: dict[str, dict[str, Any]] = {}

    for side in ("left", "right"):
        try:
            arm = api.arm(side)
        except Exception:
            continue
        cmd = float(getattr(arm, "gripper_target", 1.0))
        measured_width_m: float | None = None

        width_fn = getattr(arm, "measured_gripper_width_m", None)
        if callable(width_fn):
            try:
                val = width_fn()
                if val is not None and math.isfinite(float(val)):
                    measured_width_m = round(max(0.0, float(val)), 5)
            except Exception:
                measured_width_m = None

        opening_norm: float | None = None
        if measured_width_m is not None:
            opening_norm = round(min(1.0, max(0.0, measured_width_m / X5_MAX_GRIPPER_WIDTH_M)), 4)
            status = "open" if cmd > 0.5 else ("closed" if cmd <= closed_cmd_thresh else "partial")
        else:
            status = "open" if cmd > 0.5 else "commanded_closed_verify_visually"

        per_arm[side] = {
            "commanded": round(cmd, 4),
            "measured_width_m": measured_width_m,
            "opening_norm": opening_norm,
            "status": status,
        }
    return per_arm, []


def copy_segment(seg: dict[str, Any], new_steps: int) -> dict[str, Any]:
    out = dict(seg)
    out["steps"] = int(new_steps)
    return out


def compile_targets_with_autoretime(
    state: dict[str, Any],
    segments: list[dict[str, Any]],
    *,
    max_rows: int = 32,
    comfort_retime: bool = True,
    compress_long_transit: bool = True,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Compile target segments with ARX-X5 hardware-matched smooth retiming.

    - When `comfort_retime=True` (default), stretches fast segments into smooth ARX-X5
      comfort bounds (0.022 m/step, 0.15 rad/step), relaxing smoothly toward hard row
      bounds (0.035 m/step, 0.35 rad/step) only if needed to fit within `max_rows`.
    - When `compress_long_transit=True` (default), compresses overly conservative >=4 cm
      empty-hand transits to the same comfort bounds ONLY when every moving arm stays
      strictly fully open (gripper == 1.0) with no gripper transition. Any closed or
      partial-jaw (<1.0) manipulation, stationary hold, gripper transition, or <4 cm
      fine alignment is preserved verbatim.
    """
    from scipy.spatial.transform import Rotation

    if not isinstance(segments, list) or not segments:
        raise ValueError("Supply at least one target segment")

    orig_steps = sum(int(s.get("steps", 0)) for s in segments if isinstance(s.get("steps"), int))

    def _compute_retimed(trans_lim: float, rot_lim: float) -> tuple[list[dict[str, Any]], int]:
        position: dict[str, np.ndarray] = {}
        rotation: dict[str, Rotation] = {}
        grip: dict[str, float] = {}
        for side in ("left", "right"):
            pose = state[f"{side}_ee_pose"]
            position[side] = np.asarray(pose[:3], dtype=float)
            rotation[side] = Rotation.from_quat(np.asarray(pose[3:])[[1, 2, 3, 0]])
            g_arr = state.get(f"{side}_ee_joint_state")
            grip[side] = float(g_arr[0]) if g_arr else 1.0

        retimed: list[dict[str, Any]] = []
        total = 0
        for seg in segments:
            count = seg.get("steps")
            if type(count) is not int or count < 1:
                raise ValueError("Target segments need integer steps >= 1")
            if not any(seg.get(s) for s in ("left", "right")):
                raise ValueError("Specify an arm target or explicit gripper hold")
            hard_needed = 1
            max_seg_trans = 0.0
            max_seg_rot = 0.0
            gripper_changed = False
            any_arm_moved = False
            all_moving_arms_fully_open = True
            next_pos = dict(position)
            next_rot = dict(rotation)
            next_grip = dict(grip)
            for side in ("left", "right"):
                target = seg.get(side) or {}
                end_rot = rotation[side]
                quat = target.get("quaternion_wxyz")
                approach_preset = target.get("approach_preset")
                jaw_yaw_deg = target.get("jaw_yaw_deg")
                if quat is not None and (approach_preset is not None or jaw_yaw_deg is not None):
                    raise ValueError("Specify either quaternion_wxyz or approach_preset/jaw_yaw_deg, not both")
                if quat is not None:
                    if len(quat) != 4 or not all(math.isfinite(x) for x in quat) or np.linalg.norm(quat) < 1e-9:
                        raise ValueError("quaternion_wxyz requires a finite nonzero quaternion")
                    end_rot = Rotation.from_quat(np.asarray(quat)[[1, 2, 3, 0]])
                elif approach_preset is not None or jaw_yaw_deg is not None:
                    preset = approach_preset or "down"
                    yaw = 0.0 if jaw_yaw_deg is None else float(jaw_yaw_deg)
                    end_rot = Rotation.from_matrix(symbolic_tool_rotation(preset, yaw, current=rotation[side].as_matrix()))
                tcp = target.get("tcp_xyz")
                if tcp is None:
                    tcp = position[side] + rotation[side].apply([TCP_OFFSET_M, 0, 0])
                if len(tcp) != 3 or not all(math.isfinite(x) for x in tcp):
                    raise ValueError("tcp_xyz requires three finite metres")
                end_pos = np.asarray(tcp, dtype=float) - end_rot.apply([TCP_OFFSET_M, 0, 0])
                val_g = target.get("gripper")
                if val_g is not None:
                    val_gf = float(val_g)
                    if abs(val_gf - grip[side]) > 1e-3:
                        gripper_changed = True
                    next_grip[side] = val_gf
                trans_norm = float(np.linalg.norm(end_pos - position[side]))
                rot_norm = float(np.linalg.norm((end_rot * rotation[side].inv()).as_rotvec()))
                if trans_norm > 1e-3 or rot_norm > 1e-3:
                    any_arm_moved = True
                    if grip[side] < 1.0 - GRIPPER_FULLY_OPEN_TOL or next_grip[side] < 1.0 - GRIPPER_FULLY_OPEN_TOL:
                        all_moving_arms_fully_open = False
                max_seg_trans = max(max_seg_trans, trans_norm)
                max_seg_rot = max(max_seg_rot, rot_norm)
                req_trans = int(math.ceil(trans_norm / (trans_lim - 1e-4))) if trans_norm > 0 else 1
                req_rot = int(math.ceil(rot_norm / (rot_lim - 1e-3))) if rot_norm > 0 else 1
                hard_needed = max(hard_needed, req_trans, req_rot)
                next_pos[side] = end_pos
                next_rot[side] = end_rot

            if (
                compress_long_transit
                and not gripper_changed
                and any_arm_moved
                and all_moving_arms_fully_open
                and max_seg_trans >= TRANSIT_COMPRESS_MIN_TRANS_M
            ):
                cruise_trans = int(math.ceil(max_seg_trans / (COMFORT_ROW_TRANS_M - 1e-4)))
                cruise_rot = (
                    int(math.ceil(max_seg_rot / (COMFORT_ROW_ROT_RAD - 1e-3)))
                    if max_seg_rot > 1e-4
                    else 1
                )
                cruise_steps = max(2, cruise_trans, cruise_rot)
                eff_steps = max(min(count, cruise_steps), hard_needed)
            else:
                eff_steps = max(count, hard_needed)

            retimed.append(copy_segment(seg, eff_steps))
            total += eff_steps
            position, rotation, grip = next_pos, next_rot, next_grip
        return retimed, total

    if comfort_retime:
        retimed_segments, total_steps = _compute_retimed(COMFORT_ROW_TRANS_M, COMFORT_ROW_ROT_RAD)
        if total_steps > max_rows:
            for alpha in (0.25, 0.5, 0.75, 1.0):
                t_lim_i = COMFORT_ROW_TRANS_M + alpha * (MAX_ROW_TRANS_M - COMFORT_ROW_TRANS_M)
                r_lim_i = COMFORT_ROW_ROT_RAD + alpha * (MAX_ROW_ROT_RAD - COMFORT_ROW_ROT_RAD)
                retimed_segments, total_steps = _compute_retimed(t_lim_i, r_lim_i)
                if total_steps <= max_rows:
                    break
    else:
        retimed_segments, total_steps = _compute_retimed(MAX_ROW_TRANS_M, MAX_ROW_ROT_RAD)
    if total_steps > max_rows:
        raise ValueError(
            f"Target segments require at least {total_steps} steps (> {max_rows} row cap); "
            "split into closer intermediate targets or use pick_and_verify / place_and_release."
        )

    actions = compile_targets(state, retimed_segments, max_rows=max_rows)
    changed = any(int(r["steps"]) != int(o["steps"]) for r, o in zip(retimed_segments, segments))
    return actions, {
        "auto_retimed": changed,
        "original_steps": orig_steps,
        "compiled_rows": len(actions),
        "compressed_steps": max(0, orig_steps - len(actions)),
        "retimed_steps_per_segment": [int(s["steps"]) for s in retimed_segments],
    }


def validate_joint_hold(request: dict[str, Any], *, max_steps: int = 24) -> dict[str, Any]:
    """Validate an IK-free measured joint hold request."""
    steps = request.get("steps")
    if type(steps) is not int or not 1 <= steps <= max_steps:
        raise ValueError(f"joint_hold steps must be an integer from 1 to {max_steps}")
    out: dict[str, Any] = {"steps": steps}
    for key in ("left_gripper", "right_gripper"):
        val = request.get(key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not 0.0 <= float(val) <= 1.0:
                raise ValueError(f"{key} must be in [0, 1]")
            out[key] = float(val)
    return out


def execute_ari_joint_hold(api: Any, request: dict[str, Any], *, max_steps: int = 24) -> dict[str, Any]:
    """Execute stationary measured-joint hold via public `TASK_ENV.take_action`."""
    validated = validate_joint_hold(request, max_steps=max_steps)
    steps = validated["steps"]
    before = api.step
    joints_held = {side: api.arm(side).joints().copy() for side in ("left", "right")}
    grippers = {
        side: float(validated.get(f"{side}_gripper", getattr(api.arm(side), "gripper_target", 1.0)))
        for side in ("left", "right")
    }
    executed = 0
    for _ in range(steps):
        if api.over:
            break
        command: dict[str, Any] = {}
        for side in ("left", "right"):
            command[api.action_keys[side]["arm"]] = joints_held[side].tolist()
            command[api.action_keys[side]["gripper"]] = [grippers[side]]
        api.step_action(command)
        action_log = getattr(api, "_action_log", None)
        if action_log is not None:
            row_14 = (
                [float(v) for v in joints_held["left"]]
                + [float(grippers["left"])]
                + [float(v) for v in joints_held["right"]]
                + [float(grippers["right"])]
            )
            if hasattr(action_log, "write"):
                action_log.write(json.dumps({"step": api.step, "joint_hold": row_14, "command": command}) + "\n")
                if hasattr(action_log, "flush"):
                    action_log.flush()
            elif isinstance(action_log, list):
                action_log.append(row_14)
        for side in ("left", "right"):
            arm = api.arm(side)
            arm.joint_target = joints_held[side].copy()
            arm.gripper_target = grippers[side]
        executed += 1
    for side in ("left", "right"):
        arm = api.arm(side)
        arm.joint_target = arm.joints().copy()
    grip_info, grip_warnings = measure_gripper_proprioception(api)
    out: dict[str, Any] = {
        "action_space": "dual-arx-x5/joint_hold/25hz",
        "submitted_rows": steps,
        "executed_rows": executed,
        "discarded_rows": steps - executed,
        "action_steps": api.step - before,
        "step": api.step,
        "episode_over": api.over,
        "stopped_reason": "episode_over" if api.over else "completed",
    }
    if grip_info:
        out["gripper_proprioception"] = grip_info
    if grip_warnings:
        out["gripper_warnings"] = grip_warnings
    return out


def _solve_checked_joint_command(
    api: Any,
    next_targets: dict[str, np.ndarray],
    delta_row: list[float],
    *,
    guard_active: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Solve client-side URDF IK for both arms and verify URDF joint limits + branch continuity."""
    joint_cmd: dict[str, Any] = {}
    for side, offset in (("left", 0), ("right", 7)):
        arm = api.arm(side)
        seed = arm.joints()
        pose7 = api.geometry.matrix_to_pose(next_targets[side])
        ik_res = api.planner(side).solve_ik_to_joint(seed, pose7)
        if not isinstance(ik_res, dict) or ik_res.get("status") != "Success" or ik_res.get("joint_value") is None:
            target_xyz = [round(float(v), 5) for v in next_targets[side][:3, 3]]
            shoulder = np.asarray(X5_DEFAULT_SHOULDER_BASE_XYZ[side], dtype=float)
            reach_m = round(float(np.linalg.norm(next_targets[side][:3, 3] - shoulder)), 4)
            return None, {
                "failure_mode": "IK_UNREACHABLE",
                "arm": side,
                "reason": "ik_failed",
                "target_xyz": target_xyz,
                "reach_from_shoulder_m": reach_m,
                "actionable_guidance": (
                    f"{side} arm IK failed at {target_xyz} (reach={reach_m:.3f} m from shoulder). "
                    "Use check_reach(arm='auto', ...) or switch arm/approach preset."
                ),
            }
        q_sol = np.asarray(ik_res["joint_value"], dtype=float)
        if guard_active:
            if np.any(q_sol < X5A_JOINT_LIMITS[0] - 1e-3) or np.any(q_sol > X5A_JOINT_LIMITS[1] + 1e-3):
                return None, {
                    "failure_mode": "IK_UNREACHABLE",
                    "arm": side,
                    "reason": "joint_target_out_of_bounds",
                    "actionable_guidance": f"{side} arm IK solution exceeds ARX-X5 URDF joint limits.",
                }
            max_jump = float(np.max(np.abs(q_sol - seed)))
            if max_jump > X5A_BRANCH_FLIP_RAD:
                return None, {
                    "failure_mode": "IK_BRANCH_FLIP",
                    "arm": side,
                    "reason": "branch_flip",
                    "max_joint_jump_rad": round(max_jump, 4),
                    "actionable_guidance": (
                        f"{side} arm IK jumped {max_jump:.2f} rad (> pi/2 rad hardware continuity limit). "
                        "Use check_reach or add an intermediate waypoint / alternate approach_preset."
                    ),
                }
        joint_cmd[api.action_keys[side]["arm"]] = q_sol.tolist()
        joint_cmd[api.action_keys[side]["gripper"]] = [float(delta_row[offset + 6])]
    return joint_cmd, None


def subdivide_joint_step(
    q_prev: np.ndarray,
    q_next: np.ndarray,
    *,
    max_step_rad: float = X5A_MAX_JOINT_STEP_RAD,
) -> list[np.ndarray]:
    """Split a joint transition exceeding hardware actuator step limit into uniform substeps.

    Derived strictly from ARX-X5's public actuator velocity limit (5.0 rad/s at 25 Hz -> 0.20 rad/step),
    preventing single-tick velocity/PD impulses near stretched or wrist-rotated IK poses without
    rejecting valid continuous motions.
    """
    prev = np.asarray(q_prev, dtype=float).reshape(-1)
    nxt = np.asarray(q_next, dtype=float).reshape(-1)
    dq = nxt - prev
    max_dq = float(np.max(np.abs(dq))) if dq.size else 0.0
    limit = max(1e-6, float(max_step_rad))
    if max_dq <= limit + 1e-9:
        return [nxt.copy()]
    n = max(1, int(math.ceil(max_dq / limit)))
    return [prev + (k / n) * dq for k in range(1, n + 1)]


def execute_ari_delta(
    api: Any,
    actions: list[list[float]],
    *,
    guardrails: str = "on",
    max_rows: int = 48,
) -> dict[str, Any]:
    """Execute validated Cartesian delta rows via client-side URDF IK and public `TASK_ENV.take_action`."""
    from scipy.spatial.transform import Rotation

    validate_delta_actions(actions, max_rows=max_rows)
    guard_active = str(guardrails).strip().lower() != "off"

    before = api.step
    receipts: list[dict[str, Any]] = []
    rejected: dict[str, Any] | None = None
    tracking_abort: dict[str, Any] | None = None
    last_command: dict[str, Any] | None = None
    completed_rows = 0
    subdivided_rows = 0
    extra_substeps = 0
    targets = {side: api.arm(side).ee().copy() for side in ("left", "right")}
    prev_cmd_q = {side: api.arm(side).joints().copy() for side in ("left", "right")}

    for row in actions:
        if api.over:
            break
        next_t = {s: targets[s].copy() for s in ("left", "right")}
        for side, offset in (("left", 0), ("right", 7)):
            next_t[side][:3, 3] += row[offset : offset + 3]
            next_t[side][:3, :3] = Rotation.from_rotvec(row[offset + 3 : offset + 6]).as_matrix() @ next_t[side][:3, :3]

        cmd, rej = _solve_checked_joint_command(api, next_t, row, guard_active=guard_active)
        if rej is not None or cmd is None:
            rejected = rej
            break

        q_sols = {
            side: np.asarray(cmd[api.action_keys[side]["arm"]], dtype=float)
            for side in ("left", "right")
        }
        n_sub = 1
        if guard_active:
            max_dq_both = max(
                float(np.max(np.abs(q_sols[side] - prev_cmd_q[side])))
                for side in ("left", "right")
            )
            if max_dq_both > X5A_MAX_JOINT_STEP_RAD + 1e-9:
                n_sub = max(1, int(math.ceil(max_dq_both / X5A_MAX_JOINT_STEP_RAD)))

        if n_sub == 1:
            api.step_action(cmd)
            last_command = cmd
        else:
            subdivided_rows += 1
            extra_substeps += n_sub - 1
            for k in range(1, n_sub + 1):
                if api.over:
                    break
                frac = k / n_sub
                sub_cmd: dict[str, Any] = {}
                for side, offset in (("left", 0), ("right", 7)):
                    q_interp = prev_cmd_q[side] + frac * (q_sols[side] - prev_cmd_q[side])
                    sub_cmd[api.action_keys[side]["arm"]] = q_interp.tolist()
                    sub_cmd[api.action_keys[side]["gripper"]] = [float(row[offset + 6])]
                api.step_action(sub_cmd)
                last_command = sub_cmd

        prev_cmd_q = {side: q_sols[side].copy() for side in ("left", "right")}
        targets = next_t

        error: dict[str, float] = {}
        error_xyz: dict[str, list[float]] = {}
        for side, offset in (("left", 0), ("right", 7)):
            arm = api.arm(side)
            arm.joint_target = arm.joints().copy()
            arm.gripper_target = float(row[offset + 6])
            actual_xyz = arm.ee()[:3, 3]
            residual = next_t[side][:3, 3] - actual_xyz
            error[side] = float(np.linalg.norm(residual))
            error_xyz[side] = [round(float(v), 5) for v in residual]

        action_log = getattr(api, "_action_log", None)
        if action_log is not None and hasattr(action_log, "write"):
            action_log.write(
                json.dumps(
                    dict(
                        step=api.step,
                        delta_row=row,
                        command=last_command,
                        substeps=n_sub,
                        tracking_error_m=error,
                        tracking_error_xyz_m=error_xyz,
                    )
                )
                + "\n"
            )
            if hasattr(action_log, "flush"):
                action_log.flush()

        receipts.append(dict(step=api.step, substeps=n_sub, tracking_error_m=error, tracking_error_xyz_m=error_xyz))
        completed_rows += 1

        if guard_active and max(error.values()) > 0.04:
            tracking_abort = format_tracking_error_abort(error, error_xyz, threshold_m=0.04)
            break

    grip_info, grip_warnings = measure_gripper_proprioception(api)
    if rejected is not None:
        stopped_reason = "ik_rejected"
    elif tracking_abort is not None:
        stopped_reason = "tracking_error_abort"
    elif api.over:
        stopped_reason = "episode_over"
    else:
        stopped_reason = "completed"

    result: dict[str, Any] = {
        "action_space": "dual-arx-x5/link6/ee_delta/world/m/rotvec-rad/25hz",
        "guardrails": "on" if guard_active else "off",
        "submitted_rows": len(actions),
        "executed_rows": completed_rows,
        "executed_sim_steps": api.step - before,
        "executed_waypoints": 0,
        "action_steps": api.step - before,
        "discarded_rows": max(0, len(actions) - completed_rows),
        "last_command": last_command,
        "last_tracking": receipts[-1] if receipts else None,
        "step": api.step,
        "episode_over": api.over,
        "stopped_reason": stopped_reason,
    }
    if subdivided_rows > 0:
        result["hardware_subdivision"] = {
            "max_joint_step_rad": round(float(X5A_MAX_JOINT_STEP_RAD), 4),
            "subdivided_rows": subdivided_rows,
            "extra_substeps": extra_substeps,
        }
    if rejected is not None:
        result["rejected"] = rejected
    if tracking_abort is not None:
        result["tracking_abort"] = tracking_abort
    if grip_info:
        result["gripper_proprioception"] = grip_info
    if grip_warnings:
        result["gripper_warnings"] = grip_warnings
    return result
