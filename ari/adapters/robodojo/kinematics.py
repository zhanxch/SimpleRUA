"""Pure-ARI robot kinematics, pose math, and trapezoidal trajectory timing for RoboDojo ARX-X5.

Self-contained pure-Python 14-DOF ARX-X5 kinematics, geometry, and motion primitives with zero external task-framework imports.
self-contained numpy + scipy implementation. Strictly task-agnostic and GT-free.
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

CONTROL_HZ = 25.0
SETTLE_STEPS = int(os.environ.get("ARI_SETTLE_STEPS", 0))
SETTLE_TOL_RAD = float(os.environ.get("ARI_SETTLE_TOL", 0.01))
SETTLE_MAX_STEPS = int(os.environ.get("ARI_SETTLE_MAX", 10))
GRIPPER_STEPS = int(os.environ.get("ARI_GRIPPER_STEPS", 8))

# Physical ARX-X5 workspace bounds and actuator kinematics constants
WORKSPACE = {"x": (-0.75, 0.75), "y": (-0.75, 0.60), "z": (0.74, 1.45)}
TCP_OFFSET_M = 0.145  # end-link (link6) to fingertip midpoint along tool +X

# Official ARX-X5 actuator velocity/acceleration limits & straight-line IK spacing
MAX_JOINT_SPEED = 4.0      # rad/s (within 5.0 rad/s simulator actuator velocity limit)
MAX_JOINT_ACCEL = 10.0     # rad/s^2 (official ARX-X5 cuRobo acceleration limit)
MIN_STEPS = 2
WAYPOINT_SPACING_M = 0.02
WAYPOINT_SPACING_DEG = 5.0
MAX_JOINT_JUMP = 0.45
IK_ATTEMPTS = 8

APPROACH_PRESETS = {
    "down": np.array([0.0, 0.0, -1.0], dtype=float),
    "forward": np.array([0.0, 1.0, 0.0], dtype=float),
    "down45": np.array([0.0, math.sqrt(0.5), -math.sqrt(0.5)], dtype=float),
}
WORLD_AXES = {
    "x": np.array([1.0, 0.0, 0.0], dtype=float),
    "y": np.array([0.0, 1.0, 0.0], dtype=float),
    "z": np.array([0.0, 0.0, 1.0], dtype=float),
}


class BadRequest(Exception):
    """Raised on invalid tool or trajectory arguments."""


class PlanFailure(Exception):
    """Raised when Cartesian straight-line IK planning fails."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = str(reason)
        self.detail = str(detail)
        super().__init__(f"{reason}: {detail}" if detail else str(reason))


class NoDepth(dict):
    """Explicit marker indicating depth is unavailable (RGB + camera calibration only)."""

    MESSAGE = (
        "no depth in this harness: the observation is RGB and camera calibration only; "
        "use calibrated ray-plane intersection or two-view triangulation via measure_geometry"
    )

    def __getitem__(self, key: Any) -> Any:
        raise KeyError(self.MESSAGE)


def _quat_wxyz_to_rot(quat_wxyz: np.ndarray | list[float]) -> Rotation:
    q = np.asarray(quat_wxyz, dtype=float).reshape(4)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Quaternion must be finite and non-zero")
    q = q / norm
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def _rot_to_quat_wxyz(rot: Rotation) -> list[float]:
    xyzw = rot.as_quat()
    wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=float)
    if wxyz[0] < 0.0:
        wxyz = -wxyz
    return [float(x) for x in wxyz]


def pose_to_matrix(pose: np.ndarray | list[float]) -> np.ndarray:
    """Convert [x, y, z, qw, qx, qy, qz] pose to 4x4 homogeneous transform."""
    arr = np.asarray(pose, dtype=float).reshape(7)
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = _quat_wxyz_to_rot(arr[3:7]).as_matrix()
    mat[:3, 3] = arr[:3]
    return mat


def matrix_to_pose(matrix: np.ndarray) -> list[float]:
    """Convert 4x4 homogeneous transform to [x, y, z, qw, qx, qy, qz]."""
    mat = np.asarray(matrix, dtype=float).reshape(4, 4)
    quat = _rot_to_quat_wxyz(Rotation.from_matrix(mat[:3, :3]))
    return [float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3]), *quat]


def rpy_deg(rotation: np.ndarray) -> list[float]:
    """Extrinsic XYZ (roll, pitch, yaw) in degrees."""
    angles = Rotation.from_matrix(np.asarray(rotation, dtype=float).reshape(3, 3)).as_euler("xyz", degrees=True)
    return [float(a) for a in angles]


def rotation_from_rpy_deg(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Build 3x3 rotation matrix from extrinsic XYZ Euler angles in degrees."""
    return Rotation.from_euler("xyz", [float(roll), float(pitch), float(yaw)], degrees=True).as_matrix()


def angle_between_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    """Geodesic angle between two 3x3 rotation matrices in degrees."""
    ra = np.asarray(rotation_a, dtype=float).reshape(3, 3)
    rb = np.asarray(rotation_b, dtype=float).reshape(3, 3)
    cos_val = (float(np.trace(ra.T @ rb)) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))


def slerp(rotation_a: np.ndarray, rotation_b: np.ndarray, fraction: float) -> np.ndarray:
    """Spherical linear interpolation between two 3x3 rotation matrices."""
    ra = Rotation.from_matrix(np.asarray(rotation_a, dtype=float).reshape(3, 3))
    rb = Rotation.from_matrix(np.asarray(rotation_b, dtype=float).reshape(3, 3))
    rel = (rb * ra.inv()).as_rotvec()
    return (Rotation.from_rotvec(float(fraction) * rel) * ra).as_matrix()


def _nearest_symmetric_tool_matrix(
    approach: np.ndarray,
    jaw_axis: np.ndarray,
    current: np.ndarray | None = None,
) -> np.ndarray:
    """Construct right-handed ARX-X5 tool frame (+X approach, +Y jaw opening, +Z = X x Y).

    Parallel jaws are 180-deg symmetric about +X; picks the sign (+/- jaw_axis) closest to `current`
    to eliminate unnecessary 180-deg wrist branch flips.
    """
    a = np.asarray(approach, dtype=float).reshape(3)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    y_raw = np.asarray(jaw_axis, dtype=float).reshape(3)
    across = y_raw - float(np.dot(y_raw, a)) * a
    norm_across = float(np.linalg.norm(across))
    if norm_across < 0.2:
        raise BadRequest("Finger opening axis cannot be parallel to approach direction")
    across = across / norm_across
    candidates = [
        np.column_stack([a, sign * across, np.cross(a, sign * across)])
        for sign in (1.0, -1.0)
    ]
    if current is None:
        return candidates[0]
    curr_mat = np.asarray(current, dtype=float).reshape(3, 3)
    return min(candidates, key=lambda r: angle_between_deg(curr_mat, r))


def tool_rotation(preset: str, open_axis: str, current: np.ndarray) -> np.ndarray:
    """Preset tool rotation selecting nearest symmetric jaw orientation to `current`."""
    if preset not in APPROACH_PRESETS:
        raise BadRequest(f"Unknown approach preset {preset!r}")
    if open_axis not in WORLD_AXES:
        raise BadRequest(f"Unknown finger opening axis {open_axis!r}")
    return _nearest_symmetric_tool_matrix(APPROACH_PRESETS[preset], WORLD_AXES[open_axis], current)


def symbolic_tool_rotation(
    approach_preset: str,
    jaw_yaw_deg: float = 0.0,
    current: np.ndarray | None = None,
) -> np.ndarray:
    """Symbolic flip-free ARX-X5 tool rotation from approach preset and jaw angle in degrees.

    - `down`: approach [0, 0, -1]; `jaw_yaw_deg` is jaw-opening angle CCW from world +X in XY plane
      (0 deg = jaws open left/right along X; 90 deg = jaws open front/back along Y).
    - `down45`: approach [0, +0.7071, -0.7071]; `jaw_yaw_deg` is jaw-opening angle CCW from world +X
      projected perpendicular to the approach vector.
    - `forward`: approach [0, 1, 0]; `jaw_yaw_deg` tilts jaw-opening axis from world +X toward +Z
      (0 deg = horizontal jaws opening along X; 90 deg = vertical jaws opening along Z).
    Automatically chooses the 180-deg symmetric jaw sign closest to `current` to prevent wrist flips.
    """
    if approach_preset not in APPROACH_PRESETS:
        raise ValueError(f"approach_preset must be one of {tuple(APPROACH_PRESETS)}, got {approach_preset!r}")
    if not math.isfinite(float(jaw_yaw_deg)):
        raise ValueError("jaw_yaw_deg must be finite")
    rad = math.radians(float(jaw_yaw_deg))
    if approach_preset == "forward":
        jaw_axis = np.array([math.cos(rad), 0.0, math.sin(rad)], dtype=float)
    else:
        jaw_axis = np.array([math.cos(rad), math.sin(rad), 0.0], dtype=float)
    return _nearest_symmetric_tool_matrix(APPROACH_PRESETS[approach_preset], jaw_axis, current)


def time_path(waypoints: np.ndarray) -> np.ndarray:
    """Resample joint waypoints with a trapezoidal speed/accel profile at 25 Hz."""
    pts = np.asarray(waypoints, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 1:
        raise ValueError("waypoints must be a non-empty 2D array")
    if pts.shape[0] == 1:
        return pts.copy()
    seg_len = np.abs(np.diff(pts, axis=0)).max(axis=1)
    length = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(length[-1])
    if total < 1e-6:
        return pts[-1:].copy()
    speed, accel = MAX_JOINT_SPEED, MAX_JOINT_ACCEL
    if total < speed * speed / accel:
        ramp = float(np.sqrt(total / accel))
        peak = accel * ramp
        duration = 2.0 * ramp
    else:
        ramp = speed / accel
        peak = speed
        duration = total / speed + ramp
    steps = max(MIN_STEPS, int(np.ceil(duration * CONTROL_HZ - 1e-9)))
    times = np.arange(1, steps + 1, dtype=float) / steps * duration
    travelled = np.where(
        times < ramp,
        0.5 * accel * times * times,
        np.where(
            times < duration - ramp,
            0.5 * accel * ramp * ramp + peak * (times - ramp),
            total - 0.5 * accel * (duration - times) ** 2,
        ),
    )
    travelled = np.clip(travelled, 0.0, total)
    out = np.stack([np.interp(travelled, length, pts[:, j]) for j in range(pts.shape[1])], axis=1)
    out[-1] = pts[-1]
    return out


def solve_ik(planner: Any, robot: Any, pose: list[float], seed: np.ndarray, start_joints: np.ndarray) -> dict[str, Any]:
    """Solve numerical IK with deterministic multi-seed fallback."""
    seeds = [np.asarray(seed, dtype=float), np.asarray(start_joints, dtype=float)]
    rng = np.random.default_rng(0)
    real_pose = list(robot.entity_origin_pose) if robot is not None and hasattr(robot, "entity_origin_pose") else None
    result: dict[str, Any] = {"status": "Failed"}
    for attempt in range(IK_ATTEMPTS):
        cand = seeds[attempt] if attempt < len(seeds) else seeds[0] + rng.normal(0.0, 0.15, size=len(seeds[0]))
        result = planner.solve_ik_to_joint(cand, pose, real_robot_pose=real_pose)
        if result.get("status") == "Success":
            return result
    return result


def wrap_near(joints: np.ndarray, reference: np.ndarray) -> np.ndarray:
    j = np.asarray(joints, dtype=float)
    r = np.asarray(reference, dtype=float)
    return j + 2.0 * np.pi * np.round((r - j) / (2.0 * np.pi))


def check_limits(joints: np.ndarray, limits: np.ndarray | None) -> None:
    if limits is not None and (np.any(joints < limits[0] - 1e-3) or np.any(joints > limits[1] + 1e-3)):
        raise PlanFailure("ik_unreachable", "joint solution outside physical actuator limits")


def plan_line(
    planner: Any,
    robot: Any,
    start_joints: np.ndarray,
    start_ee: np.ndarray,
    target_ee: np.ndarray,
    limits: np.ndarray | None = None,
) -> np.ndarray:
    """Plan straight-line Cartesian TCP trajectory using the official robot IK solver."""
    distance = float(np.linalg.norm(target_ee[:3, 3] - start_ee[:3, 3]))
    angle = angle_between_deg(start_ee[:3, :3], target_ee[:3, :3])
    segments = max(1, int(np.ceil(max(distance / WAYPOINT_SPACING_M, angle / WAYPOINT_SPACING_DEG))))

    waypoints = [np.asarray(start_joints, dtype=float)]
    for index in range(1, segments + 1):
        frac = index / segments
        pose = np.eye(4, dtype=float)
        pose[:3, 3] = (1.0 - frac) * start_ee[:3, 3] + frac * target_ee[:3, 3]
        pose[:3, :3] = slerp(start_ee[:3, :3], target_ee[:3, :3], frac)
        result = solve_ik(planner, robot, matrix_to_pose(pose), waypoints[-1], start_joints)
        if result.get("status") != "Success":
            raise PlanFailure(
                "ik_unreachable",
                f"no solution at waypoint {index}/{segments}, {distance * frac:.3f} m along line",
            )
        joints = wrap_near(result["joint_value"], waypoints[-1])
        check_limits(joints, limits)
        if float(np.abs(joints - waypoints[-1]).max()) > MAX_JOINT_JUMP:
            raise PlanFailure(
                "ik_jump",
                f"configuration jump {float(np.abs(joints - waypoints[-1]).max()):.2f} rad at waypoint {index}/{segments}",
            )
        waypoints.append(joints)

    return time_path(np.stack(waypoints))


# Compatibility namespaces matching EpisodeAPI.geometry / EpisodeAPI.motion attributes
class _GeometryNS:
    pose_to_matrix = staticmethod(pose_to_matrix)
    matrix_to_pose = staticmethod(matrix_to_pose)
    rpy_deg = staticmethod(rpy_deg)
    rotation_from_rpy_deg = staticmethod(rotation_from_rpy_deg)
    angle_between_deg = staticmethod(angle_between_deg)
    slerp = staticmethod(slerp)


class _MotionNS:
    CONTROL_HZ = CONTROL_HZ
    PlanFailure = PlanFailure
    time_path = staticmethod(time_path)
    plan_line = staticmethod(plan_line)


geometry = _GeometryNS()
motion = _MotionNS()
