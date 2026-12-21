"""Pure-ARI Task-Agnostic Closed-Loop Manipulation Primitives & Zero-Step Reachability Pre-Check.

Implements ARI Clauses ARI-1, ARI-2, and ARI-4 for RoboDojo ARX-X5:
  - `check_ari_reach`: 0-step kinematic IK & straight-line continuity pre-check with automatic
    fallback discovery (`down -> down45 -> forward` and opposite arm).
  - `execute_ari_pick`: atomic `pick_and_verify` (0-step chain pre-plan + `down -> down45`
    fallback + smooth `plan_line` trajectories + gripper settle + GT-free jaw-width receipt).
  - `execute_ari_place`: atomic `place_and_release` (0-step chain pre-plan + smooth `plan_line`
    descend + release settle + vertical retreat).
Strictly GT-free, zero HexaShell imports, zero task-specific logic.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .ari_guardrails import (
    GRIPPER_CLOSED_EMPTY_WIDTH_M,
    measure_gripper_proprioception,
)
from .kinematics import (
    GRIPPER_STEPS,
    PlanFailure,
    SETTLE_MAX_STEPS,
    SETTLE_TOL_RAD,
    WORKSPACE,
    symbolic_tool_rotation,
)


def _resolve_target_tcp_matrix(
    arm: Any,
    tcp_xyz: list[float],
    *,
    approach_preset: str | None = "down",
    jaw_yaw_deg: float | None = 0.0,
    quaternion_wxyz: list[float] | None = None,
) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    if len(tcp_xyz) != 3 or not all(math.isfinite(float(v)) for v in tcp_xyz):
        raise ValueError("tcp_xyz must be three finite world coordinates in meters")
    T = np.eye(4, dtype=float)
    T[:3, 3] = np.asarray(tcp_xyz, dtype=float)
    curr_rot = arm.tcp()[:3, :3]
    if quaternion_wxyz is not None:
        if len(quaternion_wxyz) != 4 or not all(math.isfinite(float(v)) for v in quaternion_wxyz):
            raise ValueError("quaternion_wxyz must have 4 finite elements")
        q = np.asarray(quaternion_wxyz, dtype=float)
        if float(np.linalg.norm(q)) < 1e-9:
            raise ValueError("quaternion_wxyz must be non-zero")
        T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    elif approach_preset is not None or jaw_yaw_deg is not None:
        preset = approach_preset or "down"
        yaw = 0.0 if jaw_yaw_deg is None else float(jaw_yaw_deg)
        T[:3, :3] = symbolic_tool_rotation(preset, yaw, current=curr_rot)
    else:
        T[:3, :3] = curr_rot.copy()
    return T


def _clip_tcp_to_workspace(target: np.ndarray) -> tuple[np.ndarray, bool]:
    clipped = target.copy()
    for idx, axis in enumerate("xyz"):
        clipped[idx, 3] = float(np.clip(clipped[idx, 3], *WORKSPACE[axis]))
    return clipped, not bool(np.allclose(clipped, target))


def check_ari_reach(api: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Zero-step kinematic IK & straight-line continuity pre-check (ARI Clause ARI-2)."""
    arm_req = str(request.get("arm", "auto"))
    tcp_xyz = request.get("tcp_xyz")
    if not isinstance(tcp_xyz, (list, tuple)) or len(tcp_xyz) != 3:
        raise ValueError("check_reach requires tcp_xyz=[x, y, z]")
    preset = request.get("approach_preset", "down")
    jaw_yaw = float(request.get("jaw_yaw_deg", 0.0) or 0.0)
    quat = request.get("quaternion_wxyz")

    arm_order = (
        ["left", "right"] if float(tcp_xyz[0]) <= 0.0 else ["right", "left"]
    ) if arm_req == "auto" else [arm_req, ("right" if arm_req == "left" else "left")]

    def _probe(side: str, p: str | None, q_wxyz: list[float] | None) -> dict[str, Any]:
        arm = api.arm(side)
        T = _resolve_target_tcp_matrix(arm, list(tcp_xyz), approach_preset=p, jaw_yaw_deg=jaw_yaw, quaternion_wxyz=q_wxyz)
        T_clip, was_clipped = _clip_tcp_to_workspace(T)
        if was_clipped:
            return {"ok": False, "arm": side, "approach_preset": p, "reason": "workspace_boundary"}
        try:
            seq = api._plan(arm, T_clip)
            max_step_jump = float(np.max(np.abs(np.diff(seq, axis=0)))) if len(seq) > 1 else 0.0
            return {
                "ok": True,
                "arm": side,
                "approach_preset": p,
                "jaw_yaw_deg": round(jaw_yaw, 2),
                "estimated_steps": int(len(seq)),
                "max_step_joint_delta_rad": round(max_step_jump, 4),
            }
        except PlanFailure as exc:
            return {"ok": False, "arm": side, "approach_preset": p, "reason": exc.reason, "detail": exc.detail}

    primary_arm = arm_order[0]
    primary = _probe(primary_arm, None if quat is not None else preset, quat)
    if primary["ok"]:
        return {
            "reachable": True,
            "requested_ok": True,
            "recommended_arm": primary["arm"],
            "recommended_approach_preset": primary["approach_preset"],
            "recommended_jaw_yaw_deg": primary.get("jaw_yaw_deg", round(jaw_yaw, 2)),
            "estimated_steps": primary["estimated_steps"],
            "max_step_joint_delta_rad": primary["max_step_joint_delta_rad"],
            "step": api.step,
            "action_steps": 0,
        }

    alternatives: list[dict[str, Any]] = []
    fallback_presets = [p for p in ("down", "down45", "forward") if p != preset] if quat is None else ["down45", "down", "forward"]
    for side in arm_order:
        cand_presets = fallback_presets if side == primary_arm else ([preset] if quat is None else []) + fallback_presets
        for p in cand_presets:
            res = _probe(side, p, None)
            if res["ok"]:
                alternatives.append(res)
                break

    best = alternatives[0] if alternatives else None
    return {
        "reachable": best is not None,
        "requested_ok": False,
        "primary_failure": primary,
        "recommended_arm": best["arm"] if best else None,
        "recommended_approach_preset": best["approach_preset"] if best else None,
        "recommended_jaw_yaw_deg": best.get("jaw_yaw_deg", round(jaw_yaw, 2)) if best else None,
        "estimated_steps": best["estimated_steps"] if best else None,
        "alternatives": alternatives,
        "actionable_guidance": (
            f"Requested ({primary_arm}, {preset}) failed ({primary.get('reason')}); "
            + (
                f"use arm={best['arm']!r}, approach_preset={best['approach_preset']!r} (~{best['estimated_steps']} steps)."
                if best
                else "no straight-line IK solution found for either arm; add an intermediate waypoint or adjust target xyz."
            )
        ),
        "step": api.step,
        "action_steps": 0,
    }


def _plan_tcp_chain_sequences(
    api: Any,
    arm: Any,
    stages: list[tuple[str, np.ndarray]],
) -> tuple[bool, list[tuple[str, np.ndarray]], str | None, str | None]:
    joints = arm.joints().copy()
    ee = arm.ee().copy()
    planned: list[tuple[str, np.ndarray]] = []
    for label, target in stages:
        T_clip, was_clipped = _clip_tcp_to_workspace(target)
        if was_clipped:
            return False, [], "workspace_boundary", f"stage {label} outside workspace bounds"
        try:
            seq = api._plan(arm, T_clip, joints=joints, start_ee=ee)
        except PlanFailure as exc:
            return False, [], exc.reason, f"stage {label}: {exc.detail or exc.reason}"
        planned.append((label, seq))
        joints = seq[-1].copy()
        ee = T_clip @ arm.tcp_to_ee
    return True, planned, None, None


def execute_ari_pick(api: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Atomic closed-loop pick_and_verify (ARI Clauses ARI-1 & ARI-4, 100% task-agnostic)."""
    side = str(request.get("arm", "right"))
    if side not in ("left", "right"):
        raise ValueError("pick_and_verify requires arm='left' or 'right'")
    tcp_xyz = [float(v) for v in request["tcp_xyz"]]
    preset = str(request.get("approach_preset", "down") or "down")
    jaw_yaw = float(request.get("jaw_yaw_deg", 0.0) or 0.0)
    clearance_m = float(np.clip(float(request.get("clearance_m", 0.10)), 0.02, 0.25))
    lift_m = float(np.clip(float(request.get("lift_m", 0.10)), 0.0, 0.25))
    grasp_grip = float(np.clip(float(request.get("grasp_gripper", 0.0)), 0.0, 1.0))
    allow_fallback = bool(request.get("allow_down45_fallback", True))

    arm = api.arm(side)
    before = api.step

    presets_to_try = [preset]
    if allow_fallback and preset == "down":
        presets_to_try.append("down45")

    clearance_pairs: list[tuple[float, float]] = []
    for cand_c, cand_l in (
        (clearance_m, lift_m),
        (min(clearance_m, 0.05), min(lift_m, 0.06)),
        (min(clearance_m, 0.025), min(lift_m, 0.03)),
    ):
        pair = (round(float(cand_c), 4), round(float(cand_l), 4))
        if pair not in clearance_pairs:
            clearance_pairs.append(pair)

    used_preset = preset
    used_clearance_m = clearance_m
    used_lift_m = lift_m
    planned_chain: list[tuple[str, np.ndarray]] = []
    fail_reason: str | None = None
    fail_detail: str | None = None
    for cand_c, cand_l in clearance_pairs:
        for cand_p in presets_to_try:
            T_grasp = _resolve_target_tcp_matrix(arm, tcp_xyz, approach_preset=cand_p, jaw_yaw_deg=jaw_yaw)
            T_pre = T_grasp.copy()
            T_pre[2, 3] += cand_c
            T_lift = T_grasp.copy()
            T_lift[2, 3] += cand_l
            stages = [("pre_grasp", T_pre), ("descend", T_grasp)]
            if cand_l > 1e-4:
                stages.append(("lift", T_lift))
            ok, seqs, rsn, dtl = _plan_tcp_chain_sequences(api, arm, stages)
            if ok:
                used_preset = cand_p
                used_clearance_m = cand_c
                used_lift_m = cand_l
                planned_chain = seqs
                break
            fail_reason, fail_detail = rsn, dtl
        if planned_chain:
            break

    if not planned_chain:
        return {
            "action_space": "dual-arx-x5/pick_and_verify/25hz",
            "submitted_rows": 0,
            "executed_rows": 0,
            "discarded_rows": 0,
            "action_steps": 0,
            "step": api.step,
            "episode_over": api.over,
            "stopped_reason": "ik_rejected",
            "rejected": {
                "failure_mode": "WORKSPACE_BOUNDARY" if fail_reason == "workspace_boundary" else "IK_UNREACHABLE",
                "reason": fail_detail or fail_reason or "ik_unreachable",
                "actionable_guidance": (
                    f"Zero-step pre-plan failed for arm={side!r} at {tcp_xyz} (tried {presets_to_try}): {fail_detail}. "
                    "Use check_reach(arm='auto', ...) to find a reachable arm/approach or add an intermediate waypoint."
                ),
            },
        }

    stage_receipts: list[dict[str, Any]] = []
    arm.gripper_target = 1.0
    alive = True
    for label, seq in planned_chain:
        if not alive or api.over:
            break
        s0 = api.step
        alive = api.run({side: seq})
        settle = 0
        while alive and settle < SETTLE_MAX_STEPS and float(np.max(np.abs(arm.joints() - arm.joint_target))) > SETTLE_TOL_RAD:
            alive = api.hold(1)
            settle += 1
        stage_receipts.append({"stage": label, "steps": api.step - s0, "settle_steps": settle})
        if label == "descend" and alive and not api.over:
            g0 = api.step
            arm.gripper_target = grasp_grip
            alive = api.hold(GRIPPER_STEPS)
            stage_receipts.append({"stage": "grasp_close", "steps": api.step - g0, "gripper": grasp_grip})

    grip_info, grip_warnings = measure_gripper_proprioception(api)
    side_grip = grip_info.get(side, {}) if isinstance(grip_info, dict) else {}
    meas_w = side_grip.get("measured_width_m")
    if grasp_grip > 0.15:
        grasp_status = "open"
    elif meas_w is None:
        grasp_status = "verify_visually"
    elif float(meas_w) >= GRIPPER_CLOSED_EMPTY_WIDTH_M:
        grasp_status = "holding_verified"
    else:
        grasp_status = "closed_empty"

    out: dict[str, Any] = {
        "action_space": "dual-arx-x5/pick_and_verify/25hz",
        "arm": side,
        "used_approach_preset": used_preset,
        "used_clearance_m": used_clearance_m,
        "used_lift_m": used_lift_m,
        "fallback_used": used_preset != preset or abs(used_clearance_m - clearance_m) > 1e-4 or abs(used_lift_m - lift_m) > 1e-4,
        "stages": stage_receipts,
        "grasp_status": {
            "status": grasp_status,
            "holding": True if grasp_status == "holding_verified" else (False if grasp_status in ("open", "closed_empty") else None),
            "settled_width_m": meas_w,
            "note": "Verify grasp contact visually in wrist RGB.",
        },
        "submitted_rows": sum(len(s) for _, s in planned_chain) + GRIPPER_STEPS,
        "executed_rows": api.step - before,
        "discarded_rows": 0,
        "action_steps": api.step - before,
        "step": api.step,
        "episode_over": api.over,
        "stopped_reason": "episode_over" if api.over else ("holding_verified" if grasp_status == "holding_verified" else "completed"),
    }
    if grip_info:
        out["gripper_proprioception"] = grip_info
    if grip_warnings:
        out["gripper_warnings"] = grip_warnings
    return out


def execute_ari_place(api: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Atomic closed-loop place_and_release (ARI Clauses ARI-1 & ARI-4, 100% task-agnostic)."""
    side = str(request.get("arm", "right"))
    if side not in ("left", "right"):
        raise ValueError("place_and_release requires arm='left' or 'right'")
    tcp_xyz = [float(v) for v in request["tcp_xyz"]]
    preset = request.get("approach_preset")
    jaw_yaw = request.get("jaw_yaw_deg")
    clearance_m = float(np.clip(float(request.get("clearance_m", 0.08)), 0.0, 0.25))
    retreat_m = float(np.clip(float(request.get("retreat_m", 0.10)), 0.0, 0.25))
    release_grip = float(np.clip(float(request.get("release_gripper", 1.0)), 0.0, 1.0))
    allow_fallback = bool(request.get("allow_down45_fallback", True))

    arm = api.arm(side)
    before = api.step

    presets_to_try: list[str | None] = [preset]
    if allow_fallback and preset in (None, "down"):
        presets_to_try.append("down45")

    clearance_pairs: list[tuple[float, float]] = []
    for cand_c, cand_r in (
        (clearance_m, retreat_m),
        (min(clearance_m, 0.04), min(retreat_m, 0.05)),
        (min(clearance_m, 0.02), min(retreat_m, 0.025)),
    ):
        pair = (round(float(cand_c), 4), round(float(cand_r), 4))
        if pair not in clearance_pairs:
            clearance_pairs.append(pair)

    used_preset = preset
    used_clearance_m = clearance_m
    used_retreat_m = retreat_m
    planned_chain: list[tuple[str, np.ndarray]] = []
    fail_reason: str | None = None
    fail_detail: str | None = None
    for cand_c, cand_r in clearance_pairs:
        for cand_p in presets_to_try:
            T_place = _resolve_target_tcp_matrix(arm, tcp_xyz, approach_preset=cand_p, jaw_yaw_deg=jaw_yaw)
            stages: list[tuple[str, np.ndarray]] = []
            if cand_c > 1e-4:
                T_pre = T_place.copy()
                T_pre[2, 3] += cand_c
                stages.append(("pre_place", T_pre))
            stages.append(("place", T_place))
            if cand_r > 1e-4:
                T_ret = T_place.copy()
                T_ret[2, 3] += cand_r
                stages.append(("retreat", T_ret))
            ok, seqs, rsn, dtl = _plan_tcp_chain_sequences(api, arm, stages)
            if ok:
                used_preset = cand_p
                used_clearance_m = cand_c
                used_retreat_m = cand_r
                planned_chain = seqs
                break
            fail_reason, fail_detail = rsn, dtl
        if planned_chain:
            break

    if not planned_chain:
        return {
            "action_space": "dual-arx-x5/place_and_release/25hz",
            "submitted_rows": 0,
            "executed_rows": 0,
            "discarded_rows": 0,
            "action_steps": 0,
            "step": api.step,
            "episode_over": api.over,
            "stopped_reason": "ik_rejected",
            "rejected": {
                "failure_mode": "WORKSPACE_BOUNDARY" if fail_reason == "workspace_boundary" else "IK_UNREACHABLE",
                "reason": fail_detail or fail_reason or "ik_unreachable",
                "actionable_guidance": (
                    f"Zero-step pre-plan failed for place arm={side!r} at {tcp_xyz}: {fail_detail}. "
                    "Use check_reach(...) or adjust placement height/orientation."
                ),
            },
        }

    stage_receipts: list[dict[str, Any]] = []
    alive = True
    for label, seq in planned_chain:
        if not alive or api.over:
            break
        s0 = api.step
        alive = api.run({side: seq})
        settle = 0
        while alive and settle < SETTLE_MAX_STEPS and float(np.max(np.abs(arm.joints() - arm.joint_target))) > SETTLE_TOL_RAD:
            alive = api.hold(1)
            settle += 1
        stage_receipts.append({"stage": label, "steps": api.step - s0, "settle_steps": settle})
        if label == "place" and alive and not api.over:
            g0 = api.step
            arm.gripper_target = release_grip
            alive = api.hold(GRIPPER_STEPS)
            stage_receipts.append({"stage": "release_open", "steps": api.step - g0, "gripper": release_grip})

    grip_info, grip_warnings = measure_gripper_proprioception(api)
    out: dict[str, Any] = {
        "action_space": "dual-arx-x5/place_and_release/25hz",
        "arm": side,
        "used_approach_preset": used_preset,
        "used_clearance_m": used_clearance_m,
        "used_retreat_m": used_retreat_m,
        "fallback_used": used_preset != preset or abs(used_clearance_m - clearance_m) > 1e-4 or abs(used_retreat_m - retreat_m) > 1e-4,
        "stages": stage_receipts,
        "submitted_rows": sum(len(s) for _, s in planned_chain) + GRIPPER_STEPS,
        "executed_rows": api.step - before,
        "discarded_rows": 0,
        "action_steps": api.step - before,
        "step": api.step,
        "episode_over": api.over,
        "stopped_reason": "episode_over" if api.over else "released",
    }
    if grip_info:
        out["gripper_proprioception"] = grip_info
    if grip_warnings:
        out["gripper_warnings"] = grip_warnings
    return out
