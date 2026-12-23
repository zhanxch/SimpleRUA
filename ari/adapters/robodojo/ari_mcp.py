"""Pure ARI 4-Module Layer for RoboDojo-Sim MCP server (14-DOF dual-arm ARX-X5).

Zero dependency on experience banks or graph retrieval. Strictly task-agnostic and
Strictly RoboDojo Agent-Track compliant (task-agnostic 8-tool MCP surface only):
  - `observe` (with step-0 `ari.manifest.v1`, `obs_reuse`, and disk-backed `obs_id`)
  - `measure_geometry` (pure-ARI calibrated RGB ray-plane, two-view triangulation,
    and 3D->2D reprojection backed directly by `ari.core.geometry`, zero HexaShell)
  - `execute_chunk` (auto-retime + two-stage physical guardrails + `ari.receipt.v1`)
  - `execute_joint_hold` (IK-free stationary gripper settle)

Upper-layer harnesses (e.g., RoboPraxis) may attach an optional `memory.ari_experience`
hook exposing `initial_card_bundle()`, `on_execution_receipt(...)`, `phase`,
`disclosed_card_ids`, and `telemetry()`.
"""
from __future__ import annotations

import base64
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw
try:
    from mcp.server.mcpserver.exceptions import ToolError
except ImportError:
    from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, ImageContent, TextContent

from ari.core.geometry import (
    estimate_planar_transform,
    locate_3d_epipolar,
    project_3d_to_2d,
    ray_plane_intersection,
    triangulate_two_views,
)
from ari.core.schemas import (
    ARI_MANIFEST_SCHEMA,
    ARI_PROFILE_CORE,
    ARI_RECEIPT_SCHEMA,
    assert_gt_free,
    build_manifest,
    normalize_receipt,
)
from ari.adapters.robodojo.ari_guardrails import (
    GUARDRAIL_MODES,
    X5_MAX_GRIPPER_WIDTH_M,
    compile_targets_with_autoretime,
    validate_joint_hold,
)
from ari.adapters.robodojo.x5_embodiment import X5A_BRANCH_FLIP_RAD, X5A_MAX_JOINT_STEP_RAD
from ari.adapters.robodojo.mcp.schemas import DeltaSegment, TargetSegment, Waypoint
from ari.adapters.robodojo.rag_execution import expand_delta_actions, validate_chunk

ARI_MODES = ("legacy_v3", "ari_v2")
ON_OFF = ("on", "off")
EXPERIENCE_OPT_CHOICES = ("no_rag",)
ALL_CAMERAS = ("head", "wrist_l", "wrist_r")

ROBODOJO_WORKSPACE_BOUNDS: dict[str, list[float]] = {
    "x": [-0.65, 0.65],
    "y": [-0.45, 0.45],
    "z": [0.72, 1.35],
}


class _NullExperienceHook:
    """Zero-experience default hook used when running pure ARI RoboDojo."""

    phase: str = "INIT_APPROACH"
    disclosed_card_ids: tuple[str, ...] = ()

    def initial_card_bundle(self) -> dict[str, Any] | None:
        return None

    def on_execution_receipt(self, *, request: dict[str, Any], state: dict[str, Any], exec_result: dict[str, Any]) -> dict[str, Any] | None:
        return None

    def telemetry(self) -> dict[str, Any]:
        return {"experience_mode": "none", "disclosed_cards": 0}


@dataclass(frozen=True)
class RoboDojoARIConfig:
    ari_mode: Literal["legacy_v3", "ari_v2"] = "ari_v2"
    require_plan: Literal["on", "off"] = "off"
    guardrails: Literal["on", "off"] = "on"
    obs_reuse: Literal["on", "off"] = "on"
    experience_opt: Literal["no_rag"] = "no_rag"

    @classmethod
    def from_flags(
        cls,
        *,
        ari_mode: str = "ari_v2",
        require_plan: str | None = None,
        guardrails: str | None = None,
        obs_reuse: str | None = None,
        no_rag: bool = True,
    ) -> "RoboDojoARIConfig":
        if ari_mode not in ARI_MODES:
            raise ValueError(f"ari_mode must be one of {ARI_MODES}, got {ari_mode!r}")
        if not no_rag:
            raise ValueError("Precomputed cross-episode retrieval is disabled in strictly compliant RUI.")
        is_v2 = ari_mode == "ari_v2"
        eff_require_plan = require_plan if require_plan is not None else ("off" if is_v2 else "on")
        eff_guardrails = guardrails if guardrails is not None else ("on" if is_v2 else "off")
        eff_obs_reuse = obs_reuse if obs_reuse is not None else ("on" if is_v2 else "off")
        return cls(
            ari_mode=ari_mode,  # type: ignore[arg-type]
            require_plan=eff_require_plan,  # type: ignore[arg-type]
            guardrails=eff_guardrails,  # type: ignore[arg-type]
            obs_reuse=eff_obs_reuse,  # type: ignore[arg-type]
            experience_opt="no_rag",
        ).validate()

    def validate(self) -> "RoboDojoARIConfig":
        if self.ari_mode not in ARI_MODES:
            raise ValueError(f"ari_mode must be one of {ARI_MODES}")
        if self.require_plan not in ON_OFF:
            raise ValueError(f"require_plan must be one of {ON_OFF}")
        if self.guardrails not in GUARDRAIL_MODES:
            raise ValueError(f"guardrails must be one of {GUARDRAIL_MODES}")
        if self.obs_reuse not in ON_OFF:
            raise ValueError(f"obs_reuse must be one of {ON_OFF}")
        if self.experience_opt not in EXPERIENCE_OPT_CHOICES:
            raise ValueError(f"experience_opt must be one of {EXPERIENCE_OPT_CHOICES}")
        return self

    @property
    def agent_track_compliant(self) -> bool:
        """Always True in standalone compliant RUI (zero cross-episode state, task-agnostic tools only)."""
        return self.experience_opt == "no_rag"

    def is_ari_active(self) -> bool:
        return (
            self.ari_mode == "ari_v2"
            or self.require_plan == "off"
            or self.guardrails != "off"
            or self.obs_reuse == "on"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Backward-compatible config alias
V3ARIConfig = RoboDojoARIConfig


def add_v3_ari_arguments(parser) -> None:
    parser.add_argument("--ari-mode", choices=ARI_MODES, default="ari_v2")
    parser.add_argument("--require-plan", choices=ON_OFF, default=None)
    parser.add_argument("--guardrails", choices=GUARDRAIL_MODES, default=None)
    parser.add_argument("--obs-reuse", choices=ON_OFF, default=None)


def attach_ari_runtime(memory: Any, config: V3ARIConfig) -> V3ARIConfig:
    """Attach V3ARIConfig, obs_id counter, and zero-experience null hook onto EpisodeMemory."""
    config = config.validate()
    memory.ari_config = config
    memory.no_rag = True
    memory.ari_obs_counter = 0
    memory.ari_last_obs_id = None
    memory.ari_self_step_budget = None
    memory.ari_experience = _NullExperienceHook()
    return config


def _record_self_step_budget(memory: Any, estimated_step_budget: int | None) -> int | None:
    """Store or update the agent's self-authored advisory step budget (zero evaluator oracle)."""
    if estimated_step_budget is not None:
        val = int(estimated_step_budget)
        if val > 0:
            memory.ari_self_step_budget = val
    cur = getattr(memory, "ari_self_step_budget", None)
    return int(cur) if cur is not None and int(cur) > 0 else None


def _build_self_budget_info(memory: Any, elapsed_steps: int) -> dict[str, Any] | None:
    """Build pacing telemetry comparing local elapsed steps against the agent's own step budget."""
    budget = getattr(memory, "ari_self_step_budget", None)
    if budget is None or int(budget) <= 0:
        return None
    b = int(budget)
    s = int(elapsed_steps)
    ratio = s / float(b)
    if ratio <= 0.85:
        pacing_status = "on_track"
    elif ratio <= 1.25:
        pacing_status = "tight_no_detours"
    else:
        pacing_status = "overtime_cutoff_risk"
    return {
        "estimated_step_budget": b,
        "elapsed_steps": s,
        "remaining_estimated_steps": b - s,
        "pacing_status": pacing_status,
    }


def next_obs_id(memory: Any, step: int) -> str:
    counter = int(getattr(memory, "ari_obs_counter", 0)) + 1
    memory.ari_obs_counter = counter
    obs_id = f"obs_s{int(step):04d}_n{counter:03d}"
    memory.ari_last_obs_id = obs_id
    return obs_id


def build_ari_manifest(*, config: RoboDojoARIConfig, task: str = "", controller: str = "delta") -> dict[str, Any]:
    """Build strictly GT-free, task-agnostic unified `ari.manifest.v1` embodiment contract."""
    primitives = ["observe", "zoom_inspect", "measure_geometry", "execute_chunk"]
    if controller == "delta":
        primitives.extend(["check_reach", "pick_and_verify", "place_and_release"])
    if config.guardrails != "off" and controller == "delta":
        primitives.append("execute_joint_hold")

    guard_meta: dict[str, Any] = {"mode": config.guardrails}
    if config.guardrails != "off":
        guard_meta.update(
            branch_flip_limit_rad=round(float(X5A_BRANCH_FLIP_RAD), 4),
            max_joint_step_rad=round(float(X5A_MAX_JOINT_STEP_RAD), 4),
            tcp_watchdog_m=0.04,
        )

    return build_manifest(
        benchmark="RoboDojo",
        embodiment="arx_x5_dual_arm_14dof",
        arms=["left", "right"],
        dof=14,
        control_freq_hz=25,
        jaw_span_m=float(X5_MAX_GRIPPER_WIDTH_M),
        workspace_bounds=ROBODOJO_WORKSPACE_BOUNDS,
        cameras=list(ALL_CAMERAS),
        modalities=["rgb", "proprioception"],
        primitives=primitives,
        profile=ARI_PROFILE_CORE,
        agent_track_compliant=config.agent_track_compliant,
        extra={
            "ari_config": {
                "ari_mode": config.ari_mode,
                "require_plan": config.require_plan,
                "obs_reuse": config.obs_reuse,
                "guardrails": guard_meta,
            },
        },
    )


def _extract_achieved_pose(state: dict[str, Any], exec_result: dict[str, Any]) -> dict[str, Any]:
    achieved: dict[str, Any] = {}
    for side in ("left", "right"):
        side_state = state.get(side)
        if isinstance(side_state, dict):
            tcp = side_state.get("tcp_pos")
            if tcp is None:
                tcp = side_state.get("tcp_xyz")
            achieved[f"{side}_tcp_xyz"] = tcp
            achieved[f"{side}_gripper"] = side_state.get("gripper")
        elif isinstance(state.get("action_state"), dict):
            pose = state["action_state"].get(f"{side}_ee_pose")
            if isinstance(pose, (list, tuple)) and len(pose) >= 3:
                achieved[f"{side}_ee_xyz"] = [round(float(v), 5) for v in pose[:3]]
    last_track = exec_result.get("last_tracking")
    if isinstance(last_track, dict):
        achieved["tracking_error_m"] = last_track.get("tracking_error_m")
        if "tracking_error_xyz_m" in last_track:
            achieved["tracking_error_xyz_m"] = last_track.get("tracking_error_xyz_m")
    grip = exec_result.get("gripper_proprioception") or state.get("gripper_proprioception")
    if grip:
        achieved["gripper_proprioception"] = grip
    return achieved


def build_ari_receipt(
    *,
    obs_id: str,
    commanded_intent: dict[str, Any],
    state: dict[str, Any],
    exec_result: dict[str, Any],
    step_before: int | None = None,
    phase_hint: str = "INIT_APPROACH",
    experience_update: dict[str, Any] | None = None,
    retime_info: dict[str, Any] | None = None,
    self_budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standardized `ari.receipt.v1` causal receipt for every execute_chunk / rejection."""
    step_after = int(state.get("step", exec_result.get("step", 0)))
    if step_before is None:
        step_before = max(0, step_after - int(exec_result.get("action_steps", 0)))

    rejected = exec_result.get("rejected")
    tracking_abort = exec_result.get("tracking_abort")

    stopped_reason = str(exec_result.get("stopped_reason") or "")
    rejection_failure_mode: str | None = None
    actionable_guidance: str | None = None

    if isinstance(rejected, dict):
        stopped_reason = stopped_reason or "ik_rejected"
        rejection_failure_mode = str(rejected.get("failure_mode") or "IK_SMOOTH_OVERSHOOT")
        actionable_guidance = str(rejected.get("actionable_guidance") or rejected.get("reason") or "")
    elif isinstance(tracking_abort, dict):
        stopped_reason = stopped_reason or "tracking_error_abort"
        rejection_failure_mode = str(tracking_abort.get("failure_mode") or "TRACKING_ERROR_ABORT")
        actionable_guidance = str(tracking_abort.get("actionable_guidance") or "")
    elif exec_result.get("rejection_failure_mode"):
        stopped_reason = stopped_reason or "validation_error"
        rejection_failure_mode = str(exec_result["rejection_failure_mode"])
        actionable_guidance = str(exec_result.get("actionable_guidance") or "")
    elif not stopped_reason:
        if state.get("episode_over") or exec_result.get("episode_over"):
            stopped_reason = "episode_over"
        elif int(exec_result.get("discarded_rows", 0)) > 0:
            stopped_reason = "tracking_error_abort"
            rejection_failure_mode = "TRACKING_ERROR_ABORT"
        else:
            stopped_reason = "completed"

    receipt: dict[str, Any] = normalize_receipt(
        {
            "obs_id": obs_id,
            "step_before": int(step_before),
            "step_after": step_after,
            "submitted_rows": int(exec_result.get("submitted_rows", exec_result.get("submitted_waypoints", 0))),
            "executed_rows": int(exec_result.get("executed_rows", exec_result.get("executed_waypoints", 0))),
            "discarded_rows": int(exec_result.get("discarded_rows", 0)),
            "commanded_intent": commanded_intent,
            "achieved_pose": _extract_achieved_pose(state, exec_result),
            "stopped_reason": stopped_reason,
            "rejection_failure_mode": rejection_failure_mode,
            "actionable_guidance": actionable_guidance,
            "phase_hint": phase_hint,
            "episode_over": bool(state.get("episode_over", exec_result.get("episode_over", False))),
        },
        benchmark="RoboDojo",
        tool=str(commanded_intent.get("tool", "execute_chunk")),
        profile=ARI_PROFILE_CORE,
    )
    if retime_info and retime_info.get("auto_retimed"):
        receipt["auto_retime"] = retime_info
    if exec_result.get("hardware_subdivision"):
        receipt["hardware_subdivision"] = exec_result["hardware_subdivision"]
    if self_budget is not None:
        receipt["self_budget"] = self_budget
    if exec_result.get("gripper_warnings"):
        receipt["gripper_warnings"] = exec_result["gripper_warnings"]
    if experience_update is not None:
        receipt["experience_update"] = experience_update
    return receipt


def _overlay_pixel_grid_png(raw_png: bytes, *, overlay_grid: bool = True) -> bytes:
    """Annotate an RGB PNG with a task-agnostic labeled pixel coordinate grid (ARI Module 1)."""
    if not overlay_grid:
        return raw_png
    try:
        img = Image.open(io.BytesIO(raw_png)).convert("RGBA")
        w, h = img.size
        if w < 64 or h < 64:
            return raw_png
        step = 64 if max(w, h) >= 400 else 32
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)
        for gx in range(step, w, step):
            draw.line([(gx, 0), (gx, h - 1)], fill=(255, 255, 255, 85), width=1)
            draw.text((gx + 2, 2), str(gx), fill=(0, 0, 0, 220))
            draw.text((gx + 1, 1), str(gx), fill=(255, 255, 0, 240))
        for gy in range(step, h, step):
            draw.line([(0, gy), (w - 1, gy)], fill=(255, 255, 255, 85), width=1)
            draw.text((2, gy + 2), str(gy), fill=(0, 0, 0, 220))
            draw.text((1, gy + 1), str(gy), fill=(255, 255, 0, 240))
        out = Image.alpha_composite(img, ov).convert("RGB")
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return raw_png


def build_ari_observation_result(
    memory: Any,
    cameras: list[str],
    *,
    calibration: bool = False,
    overlay_grid: bool = True,
    receipt: dict[str, Any] | None = None,
    ari_receipt: dict[str, Any] | None = None,
    include_manifest: bool = False,
    initial_experience: dict[str, Any] | None = None,
) -> CallToolResult:
    """Build disk-backed observation packet with explicit obs_id, obs_reuse policy, and ari.manifest.v1."""
    config: RoboDojoARIConfig = memory.ari_config
    state = memory.state()
    assert_gt_free(state)
    step = int(state.get("step", 0))

    if config.obs_reuse == "off":
        eff_cams = list(ALL_CAMERAS)
        eff_cal = True
    else:
        eff_cams = list(cameras)
        eff_cal = bool(calibration) if step == 0 else False

    if not eff_cal:
        state.pop("cameras", None)
    elif isinstance(state.get("cameras"), dict):
        state["cameras"] = {c: state["cameras"][c] for c in eff_cams if c in state["cameras"]}

    obs_id = (ari_receipt or {}).get("obs_id") or next_obs_id(memory, step)
    obs_dir = memory.workspace / "obs"
    packet: dict[str, Any] = {
        "obs_id": obs_id,
        "obs_files": {
            "state": "obs/state.json",
            "images": {c: f"obs/{c}.png" for c in eff_cams},
        },
        "current_observation": state,
    }
    if include_manifest:
        packet["embodiment_manifest"] = build_ari_manifest(
            config=config,
            task=memory.task,
            controller=memory.controller,
        )
    if receipt is not None:
        packet["execution"] = receipt
    if ari_receipt is not None:
        packet["ari_receipt"] = ari_receipt
    self_budget = _build_self_budget_info(memory, step)
    if self_budget is not None:
        packet["self_budget"] = self_budget
    if initial_experience is not None:
        packet["experience_initial"] = initial_experience

    content: list[Any] = [TextContent(type="text", text=json.dumps(packet, ensure_ascii=False, separators=(",", ":")))]
    for camera in eff_cams:
        if camera not in ALL_CAMERAS:
            raise ToolError("Unknown camera")
        raw_png = (obs_dir / f"{camera}.png").read_bytes()
        img_png = _overlay_pixel_grid_png(raw_png, overlay_grid=overlay_grid)
        content += [
            TextContent(type="text", text=f"CURRENT {camera}, step {step}, obs_id={obs_id}"),
            ImageContent(
                type="image",
                mimeType="image/png",
                data=base64.b64encode(img_png).decode(),
            ),
        ]
    return CallToolResult(content=content)


def _extract_cam_matrices(state: dict[str, Any], camera: str) -> tuple[np.ndarray, np.ndarray, tuple[int, int] | None]:
    cams = state.get("cameras")
    if not isinstance(cams, dict) or camera not in cams:
        raise ToolError(f"Calibration for camera {camera!r} is missing from current observation state")
    cam = cams[camera]
    if "intrinsics" in cam:
        K = np.asarray(cam["intrinsics"], dtype=float).reshape(3, 3)
    elif "K" in cam:
        K = np.asarray(cam["K"], dtype=float).reshape(3, 3)
    elif all(k in cam for k in ("fx", "fy")):
        cx = float(cam.get("cx", cam.get("width", 640) * 0.5))
        cy = float(cam.get("cy", cam.get("height", 480) * 0.5))
        K = np.array([[float(cam["fx"]), 0.0, cx], [0.0, float(cam["fy"]), cy], [0.0, 0.0, 1.0]], dtype=float)
    else:
        raise ToolError(f"Camera {camera!r} lacks intrinsics (intrinsics/K/fx,fy)")
    if "extrinsics_world" in cam:
        T_wc = np.asarray(cam["extrinsics_world"], dtype=float).reshape(4, 4)
    elif "T_world_cam" in cam:
        T_wc = np.asarray(cam["T_world_cam"], dtype=float).reshape(4, 4)
    elif "extrinsics" in cam:
        T_wc = np.asarray(cam["extrinsics"], dtype=float).reshape(4, 4)
    elif "T_cam_world" in cam:
        T_wc = np.linalg.inv(np.asarray(cam["T_cam_world"], dtype=float).reshape(4, 4))
    else:
        raise ToolError(f"Camera {camera!r} lacks extrinsics (extrinsics_world/T_world_cam)")
    img_sz = None
    if isinstance(cam.get("size"), (list, tuple)) and len(cam["size"]) == 2:
        img_sz = (int(cam["size"][0]), int(cam["size"][1]))
    elif "width" in cam and "height" in cam:
        img_sz = (int(cam["width"]), int(cam["height"]))
    return K, T_wc, img_sz


def register_ari_observation_tools(server: Any, memory: Any, read_only: Any) -> None:
    """Register ARI observe + zoom_inspect + pure task-agnostic measure_geometry (plus opt-in legacy tools)."""
    config: RoboDojoARIConfig = memory.ari_config
    exp_mgr = memory.ari_experience

    @server.tool(annotations=read_only)
    def observe(
        cameras: list[Literal["head", "wrist_l", "wrist_r"]] = ["head"],
        calibration: bool = False,
        overlay_grid: bool = True,
    ) -> CallToolResult:
        """Current RGB (with labeled pixel coordinate grid when overlay_grid=True) and measured fingertip TCP state."""
        state = memory.state()
        step = int(state.get("step", 0))
        include_manifest = step == 0 or bool(calibration) or config.obs_reuse == "off"
        obs_res = build_ari_observation_result(
            memory,
            list(cameras),
            calibration=calibration,
            overlay_grid=overlay_grid,
            include_manifest=include_manifest,
            initial_experience=None,
        )
        memory.audit(
            "observe",
            dict(cameras=cameras, calibration=calibration, overlay_grid=overlay_grid),
            dict(step=step, obs_id=memory.ari_last_obs_id, manifest=include_manifest),
        )
        return obs_res

    @server.tool(annotations=read_only)
    def zoom_inspect(
        camera: Literal["head", "wrist_l", "wrist_r"] = "head",
        u: float = 320.0,
        v: float = 240.0,
        half_size_px: int = 80,
        overlay_world_points: list[list[float]] | None = None,
    ) -> CallToolResult:
        """Zero-step high-resolution optical crop with full-frame (u, v) grid and optional 3D point overlays."""
        obs_dir = memory.workspace / "obs"
        img_path = obs_dir / f"{camera}.png"
        if not img_path.is_file():
            raise ToolError(f"Camera image {camera!r} not found")
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        r = max(24, min(int(half_size_px), min(w, h) // 2))
        uc, vc = float(np.clip(u, 0.0, w - 1.0)), float(np.clip(v, 0.0, h - 1.0))
        x0, x1 = max(0, int(round(uc)) - r), min(w, int(round(uc)) + r)
        y0, y1 = max(0, int(round(vc)) - r), min(h, int(round(vc)) + r)
        crop = img.crop((x0, y0, x1, y1))
        scale = 3 if (x1 - x0) <= 160 else 2
        nw, nh = max(1, (x1 - x0) * scale), max(1, (y1 - y0) * scale)
        up = crop.resize((nw, nh), resample=Image.Resampling.BILINEAR).convert("RGBA")
        ov = Image.new("RGBA", (nw, nh), (0, 0, 0, 0))
        draw = ImageDraw.Draw(ov)
        gstep = 16 if (x1 - x0) >= 64 else 8
        gx0 = ((x0 + gstep - 1) // gstep) * gstep
        for gx in range(gx0, x1, gstep):
            px = int((gx - x0) * scale)
            draw.line([(px, 0), (px, nh - 1)], fill=(255, 255, 255, 95), width=1)
            draw.text((px + 2, 2), str(gx), fill=(0, 0, 0, 220))
            draw.text((px + 1, 1), str(gx), fill=(255, 255, 0, 240))
        gy0 = ((y0 + gstep - 1) // gstep) * gstep
        for gy in range(gy0, y1, gstep):
            py = int((gy - y0) * scale)
            draw.line([(0, py), (nw - 1, py)], fill=(255, 255, 255, 95), width=1)
            draw.text((2, py + 2), str(gy), fill=(0, 0, 0, 220))
            draw.text((1, py + 1), str(gy), fill=(255, 255, 0, 240))
        cx, cy = int(round((uc - x0) * scale)), int(round((vc - y0) * scale))
        draw.line([(cx - 10, cy), (cx + 10, cy)], fill=(0, 255, 240, 230), width=1)
        draw.line([(cx, cy - 10), (cx, cy + 10)], fill=(0, 255, 240, 230), width=1)

        projected_overlays: list[dict[str, Any]] = []
        if overlay_world_points:
            state = memory.state()
            K_cam, T_cam, sz_cam = _extract_cam_matrices(state, camera)
            palette = [
                (0, 255, 128, 255),
                (255, 80, 255, 255),
                (255, 160, 0, 255),
                (80, 220, 255, 255),
            ]
            for idx, pt in enumerate(overlay_world_points[:16]):
                if not isinstance(pt, (list, tuple)) or len(pt) != 3:
                    continue
                proj = project_3d_to_2d([float(pt[0]), float(pt[1]), float(pt[2])], K_cam, T_cam, image_size=sz_cam)
                entry = {"label": f"P{idx}", "world_xyz": [round(float(x), 5) for x in pt], **proj}
                projected_overlays.append(entry)
                if proj.get("u") is not None and proj.get("v") is not None:
                    pu, pv = float(proj["u"]), float(proj["v"])
                    if x0 <= pu <= x1 and y0 <= pv <= y1:
                        px_i = int(round((pu - x0) * scale))
                        py_i = int(round((pv - y0) * scale))
                        col = palette[idx % len(palette)]
                        draw.ellipse([(px_i - 5, py_i - 5), (px_i + 5, py_i + 5)], outline=col, width=2)
                        draw.line([(px_i - 8, py_i), (px_i + 8, py_i)], fill=col, width=1)
                        draw.line([(px_i, py_i - 8), (px_i, py_i + 8)], fill=col, width=1)
                        draw.text((px_i + 7, py_i - 7), f"P{idx}", fill=(0, 0, 0, 240))
                        draw.text((px_i + 6, py_i - 8), f"P{idx}", fill=col)

        out_img = Image.alpha_composite(up, ov).convert("RGB")
        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        info: dict[str, Any] = {
            "camera": camera,
            "crop_bounds_uv": {"u_min": x0, "u_max": x1, "v_min": y0, "v_max": y1},
            "center_uv": [round(uc, 1), round(vc, 1)],
            "grid_note": "Grid labels are in ORIGINAL full-frame (u, v) pixels for direct use in measure_geometry.",
        }
        if projected_overlays:
            info["overlay_projections"] = projected_overlays
        memory.audit("zoom_inspect", dict(camera=camera, u=u, v=v, half_size_px=half_size_px), info)
        return CallToolResult(
            content=[
                TextContent(type="text", text=json.dumps(info, ensure_ascii=False, separators=(",", ":"))),
                ImageContent(type="image", mimeType="image/png", data=base64.b64encode(buf.getvalue()).decode()),
            ]
        )

    @server.tool(annotations=read_only)
    def measure_geometry(
        command: Literal["ray_plane", "batch_ray_plane", "triangulate", "locate_3d", "project_3d_to_2d", "planar_transform"] = "ray_plane",
        camera: Literal["head", "wrist_l", "wrist_r"] = "head",
        u: float | None = None,
        v: float | None = None,
        pixels: list[list[float]] | None = None,
        src_pixels: list[list[float]] | None = None,
        dst_pixels: list[list[float]] | None = None,
        plane_z: float | None = None,
        other_camera: Literal["auto", "head", "wrist_l", "wrist_r"] = "auto",
        other_u: float | None = None,
        other_v: float | None = None,
        z_min: float = 0.70,
        z_max: float = 1.32,
        world_xyz: list[float] | None = None,
    ) -> dict[str, Any]:
        """Pure-ARI calibrated RGB geometry (ray_plane, batch_ray_plane, triangulate, locate_3d, project_3d_to_2d, planar_transform; 0 sim steps)."""
        state = memory.state()
        step = int(state.get("step", 0))
        K1, T1, sz1 = _extract_cam_matrices(state, camera)
        try:
            if command == "ray_plane":
                if u is None or v is None or plane_z is None:
                    raise ToolError("ray_plane requires u, v, and plane_z")
                res = ray_plane_intersection(u, v, K1, T1, plane_z=plane_z)
            elif command == "batch_ray_plane":
                if not pixels or plane_z is None:
                    raise ToolError("batch_ray_plane requires pixels=[[u,v], ...] and plane_z")
                pts = []
                xyzs = []
                for uv in pixels[:32]:
                    hit = ray_plane_intersection(float(uv[0]), float(uv[1]), K1, T1, plane_z=plane_z)
                    pts.append({"uv": [float(uv[0]), float(uv[1])], **hit})
                    xyzs.append(hit["world_xyz"])
                res = {"points": pts, "plane_z_m": round(float(plane_z), 5)}
                if len(xyzs) >= 2:
                    arr = np.asarray(xyzs, dtype=float)
                    dx = float(arr[-1, 0] - arr[0, 0])
                    dy = float(arr[-1, 1] - arr[0, 1])
                    res["centroid_xyz"] = [round(float(x), 5) for x in arr.mean(axis=0)]
                    res["span_xy_m"] = round(float(np.hypot(dx, dy)), 5)
                    res["heading_deg"] = round(float(np.degrees(np.arctan2(dy, dx))), 3)
            elif command == "planar_transform":
                if not src_pixels or not dst_pixels or plane_z is None:
                    raise ToolError("planar_transform requires src_pixels, dst_pixels (len>=2 each), and plane_z")
                if len(src_pixels) != len(dst_pixels) or len(src_pixels) < 2:
                    raise ToolError("planar_transform requires equal-length src_pixels and dst_pixels with >= 2 pairs")
                src_pts = [
                    ray_plane_intersection(float(uv[0]), float(uv[1]), K1, T1, plane_z=plane_z)["world_xyz"]
                    for uv in src_pixels[:16]
                ]
                dst_pts = [
                    ray_plane_intersection(float(uv[0]), float(uv[1]), K1, T1, plane_z=plane_z)["world_xyz"]
                    for uv in dst_pixels[:16]
                ]
                xf = estimate_planar_transform(src_pts, dst_pts)
                res = {
                    **xf,
                    "plane_z_m": round(float(plane_z), 5),
                    "src_world_xyz": src_pts,
                    "dst_world_xyz": dst_pts,
                }
            elif command == "locate_3d":
                if u is None or v is None:
                    raise ToolError("locate_3d requires u and v pixel coordinates in `camera`")
                obs_dir = memory.workspace / "obs"
                img1_p = obs_dir / f"{camera}.png"
                if not img1_p.is_file():
                    raise ToolError(f"Camera image {camera!r} not found")
                img1_arr = np.asarray(Image.open(img1_p).convert("RGB"))
                cands = [c for c in ALL_CAMERAS if c != camera] if other_camera == "auto" else [other_camera]
                matches: list[dict[str, Any]] = []
                last_err: str | None = None
                for oc in cands:
                    img2_p = obs_dir / f"{oc}.png"
                    if not img2_p.is_file():
                        continue
                    try:
                        K2, T2, _ = _extract_cam_matrices(state, oc)
                        img2_arr = np.asarray(Image.open(img2_p).convert("RGB"))
                        m = locate_3d_epipolar(
                            img1_arr, float(u), float(v), K1, T1,
                            img2_arr, K2, T2,
                            z_min=float(z_min), z_max=float(z_max),
                        )
                        matches.append({"other_camera": oc, **m})
                    except Exception as exc:
                        last_err = f"{oc}: {exc}"
                if not matches:
                    raise ToolError(f"locate_3d failed across {cands} ({last_err or 'no visible epipolar match'})")
                best = max(matches, key=lambda item: float(item["ncc_score"]) + 0.25 * float(item["confidence_margin"]))
                res = {**best, "all_camera_matches": matches}
            elif command == "triangulate":
                if u is None or v is None or other_u is None or other_v is None:
                    raise ToolError("triangulate requires u, v, other_u, and other_v")
                oc = "wrist_r" if other_camera == "auto" else other_camera
                K2, T2, _ = _extract_cam_matrices(state, oc)
                res = triangulate_two_views(u, v, K1, T1, other_u, other_v, K2, T2)
            elif command == "project_3d_to_2d":
                if world_xyz is None or len(world_xyz) != 3:
                    raise ToolError("project_3d_to_2d requires world_xyz=[x, y, z]")
                res = project_3d_to_2d(world_xyz, K1, T1, image_size=sz1)
            else:
                raise ToolError(f"Unsupported geometry command: {command!r}")
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        payload = {
            **res,
            "command": command,
            "camera": camera,
            "measured_at_step": step,
            "role": "CURRENT_RGB_MEASUREMENT",
            "source": "ari.core.geometry",
        }
        memory.audit("measure_geometry", dict(command=command, camera=camera, u=u, v=v), payload)
        return payload


def register_ari_motion_tools(server: Any, memory: Any, read_only: Any) -> None:
    """Register ARI execute_chunk (auto-retime + guardrails + ari.receipt.v1) and execute_joint_hold."""
    config: V3ARIConfig = memory.ari_config
    exp_mgr = memory.ari_experience

    if memory.controller != "delta":
        @server.tool()
        async def execute_chunk(
            subgoal: str,
            waypoints: list[Waypoint],
            expected_feedback: str,
            cameras: list[Literal["head", "wrist_l", "wrist_r"]] = ["head"],
        ) -> CallToolResult:
            """Execute 1-8 TCP waypoints and return standardized ari.receipt.v1 + current RGB."""
            if config.require_plan == "on" and memory.plan is None:
                raise ToolError("record_plan must precede execution")
            values = [w.model_dump() for w in waypoints]
            try:
                validate_chunk(values)
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
            async with memory.lock:
                st_before = memory.state()
                if st_before.get("episode_over"):
                    return build_ari_observation_result(memory, list(cameras))
                request = dict(chunk=values, subgoal=subgoal, expected_feedback=expected_feedback, guardrails=config.guardrails)
                receipt = await memory.submit(request)
                st_after = memory.state()
                obs_id = next_obs_id(memory, int(st_after.get("step", 0)))
                exp_upd = exp_mgr.on_execution_receipt(request=request, state=st_after, exec_result=receipt["result"])
                ari_rec = build_ari_receipt(
                    obs_id=obs_id,
                    commanded_intent=dict(tool="execute_chunk", subgoal=subgoal, expected_feedback=expected_feedback, mode="waypoints", count=len(values)),
                    state=st_after,
                    exec_result=receipt["result"],
                    step_before=int(st_before.get("step", 0)),
                    phase_hint=exp_mgr.phase,
                    experience_update=exp_upd,
                )
                memory.audit("execute_chunk", request, {"result": receipt["result"], "ari_receipt": ari_rec})
                return build_ari_observation_result(memory, list(cameras), receipt=receipt["result"], ari_receipt=ari_rec)
        return

    @server.tool(name="execute_chunk")
    async def execute_delta_chunk(
        subgoal: str,
        expected_feedback: str,
        actions: list[list[float]] | None = None,
        segments: list[DeltaSegment] | None = None,
        targets: list[TargetSegment] | None = None,
        return_home: bool = False,
        estimated_step_budget: int | None = None,
        cameras: list[Literal["head", "wrist_l", "wrist_r"]] = ["head"],
    ) -> CallToolResult:
        """Execute 1-48 delta rows via targets/segments/actions/return_home with ARI guardrails & ari.receipt.v1.

        Optional `estimated_step_budget`: agent-authored advisory 25 Hz step budget (pass once after step-0 observe
        to track elapsed steps against your own plan; purely advisory, never truncates execution).
        """
        if config.require_plan == "on" and memory.plan is None:
            raise ToolError("record_plan must precede execution")
        if return_home and (actions or segments or targets):
            raise ToolError("Leave actions, segments and targets empty for return_home")
        if not return_home and sum(bool(value) for value in (actions, segments, targets)) != 1:
            raise ToolError("Choose exactly one of actions, segments or targets")

        _record_self_step_budget(memory, estimated_step_budget)
        encoding = [s.model_dump() for s in segments] if segments else None
        target_values = [s.model_dump(exclude_none=True) for s in targets] if targets else None

        async with memory.lock:
            st_before = memory.state()
            step_before = int(st_before.get("step", 0))
            if st_before.get("episode_over"):
                return build_ari_observation_result(memory, list(cameras))

            retime_info: dict[str, Any] | None = None
            compiled_actions = actions
            try:
                if not return_home and not targets:
                    compiled_actions = expand_delta_actions(actions, encoding, max_rows=48)
                elif target_values:
                    compiled_actions, retime_info = compile_targets_with_autoretime(
                        st_before["action_state"],
                        target_values,
                        max_rows=48,
                        comfort_retime=True,
                        compress_long_transit=True,
                    )
            except ValueError as exc:
                obs_id = next_obs_id(memory, step_before)
                err_result = {
                    "submitted_rows": 0,
                    "executed_rows": 0,
                    "discarded_rows": 0,
                    "action_steps": 0,
                    "step": step_before,
                    "episode_over": False,
                    "stopped_reason": "validation_error",
                    "rejection_failure_mode": "VALIDATION_ERROR",
                    "actionable_guidance": f"VALIDATION_ERROR: {exc}. Adjust steps or split into closer intermediate targets within <=48 rows.",
                }
                exp_upd = exp_mgr.on_execution_receipt(
                    request=dict(subgoal=subgoal, expected_feedback=expected_feedback),
                    state=st_before,
                    exec_result=err_result,
                )
                ari_rec = build_ari_receipt(
                    obs_id=obs_id,
                    commanded_intent=dict(tool="execute_chunk", subgoal=subgoal, expected_feedback=expected_feedback, mode="targets" if target_values else "delta"),
                    state=st_before,
                    exec_result=err_result,
                    step_before=step_before,
                    phase_hint=exp_mgr.phase,
                    experience_update=exp_upd,
                    self_budget=_build_self_budget_info(memory, step_before),
                )
                memory.audit("execute_chunk", dict(subgoal=subgoal, error=str(exc)), {"ari_receipt": ari_rec})
                return build_ari_observation_result(memory, list(cameras), receipt=err_result, ari_receipt=ari_rec)

            request: dict[str, Any] = dict(
                subgoal=subgoal,
                expected_feedback=expected_feedback,
                guardrails=config.guardrails,
            )
            mode_label = "return_home" if return_home else ("targets" if target_values else ("segments" if encoding else "actions"))
            if return_home:
                request["chunk"] = [dict(home_both=True, gripper=1.0)]
            else:
                request["actions"] = compiled_actions
                if encoding:
                    request["action_encoding"] = dict(segments=encoding)
                elif target_values:
                    request["action_encoding"] = dict(targets=target_values)

            receipt = await memory.submit(request)
            st_after = memory.state()
            obs_id = next_obs_id(memory, int(st_after.get("step", 0)))
            exec_res = receipt["result"]
            exp_upd = exp_mgr.on_execution_receipt(request=request, state=st_after, exec_result=exec_res)
            ari_rec = build_ari_receipt(
                obs_id=obs_id,
                commanded_intent=dict(
                    tool="execute_chunk",
                    subgoal=subgoal,
                    expected_feedback=expected_feedback,
                    mode=mode_label,
                    target_count=len(target_values) if target_values else None,
                ),
                state=st_after,
                exec_result=exec_res,
                step_before=step_before,
                phase_hint=exp_mgr.phase,
                experience_update=exp_upd,
                retime_info=retime_info,
                self_budget=_build_self_budget_info(memory, int(st_after.get("step", 0))),
            )
            memory.audit("execute_chunk", request, {"result": exec_res, "ari_receipt": ari_rec})
            return build_ari_observation_result(memory, list(cameras), receipt=exec_res, ari_receipt=ari_rec)

    if config.guardrails != "off":
        @server.tool()
        async def execute_joint_hold(
            subgoal: str,
            steps: int = 8,
            left_gripper: float | None = None,
            right_gripper: float | None = None,
            estimated_step_budget: int | None = None,
            cameras: list[Literal["head", "wrist_l", "wrist_r"]] = ["head", "wrist_r"],
        ) -> CallToolResult:
            """IK-free stationary joint hold for safe gripper close/open/settle without IK branch flips."""
            if config.require_plan == "on" and memory.plan is None:
                raise ToolError("record_plan must precede execution")
            _record_self_step_budget(memory, estimated_step_budget)
            try:
                jh = validate_joint_hold(
                    dict(steps=steps, left_gripper=left_gripper, right_gripper=right_gripper),
                    max_steps=48,
                )
            except ValueError as exc:
                raise ToolError(str(exc)) from exc
            async with memory.lock:
                st_before = memory.state()
                step_before = int(st_before.get("step", 0))
                if st_before.get("episode_over"):
                    return build_ari_observation_result(memory, list(cameras))
                request = dict(joint_hold=jh, subgoal=subgoal, guardrails=config.guardrails)
                receipt = await memory.submit(request)
                st_after = memory.state()
                obs_id = next_obs_id(memory, int(st_after.get("step", 0)))
                exec_res = receipt["result"]
                exp_upd = exp_mgr.on_execution_receipt(request=request, state=st_after, exec_result=exec_res)
                ari_rec = build_ari_receipt(
                    obs_id=obs_id,
                    commanded_intent=dict(tool="execute_joint_hold", subgoal=subgoal, mode="joint_hold", **jh),
                    state=st_after,
                    exec_result=exec_res,
                    step_before=step_before,
                    phase_hint=exp_mgr.phase,
                    experience_update=exp_upd,
                    self_budget=_build_self_budget_info(memory, int(st_after.get("step", 0))),
                )
                memory.audit("execute_joint_hold", request, {"result": exec_res, "ari_receipt": ari_rec})
                return build_ari_observation_result(memory, list(cameras), receipt=exec_res, ari_receipt=ari_rec)

    @server.tool(annotations=read_only)
    async def check_reach(
        tcp_xyz: list[float],
        arm: Literal["auto", "left", "right"] = "auto",
        approach_preset: Literal["down", "down45", "forward"] = "down",
        jaw_yaw_deg: float = 0.0,
        quaternion_wxyz: list[float] | None = None,
    ) -> dict[str, Any]:
        """Zero-step kinematic IK reachability pre-check (ARI Clause ARI-2; auto-suggests reachable arm/approach)."""
        async with memory.lock:
            state = memory.state()
            if state.get("episode_over"):
                return dict(reachable=False, episode_over=True, step=state.get("step", 0))
            request = dict(
                check_reach=dict(
                    arm=arm,
                    tcp_xyz=list(tcp_xyz),
                    approach_preset=approach_preset,
                    jaw_yaw_deg=float(jaw_yaw_deg),
                    quaternion_wxyz=list(quaternion_wxyz) if quaternion_wxyz is not None else None,
                ),
                subgoal="Zero-step IK reachability pre-check",
            )
            receipt = await memory.submit(request)
            memory.audit("check_reach", request, receipt["result"])
            return receipt["result"]

    @server.tool()
    async def pick_and_verify(
        arm: Literal["left", "right"],
        tcp_xyz: list[float],
        subgoal: str = "Pick target object",
        approach_preset: Literal["down", "down45", "forward"] = "down",
        jaw_yaw_deg: float = 0.0,
        clearance_m: float = 0.10,
        lift_m: float = 0.10,
        grasp_gripper: float = 0.0,
        allow_down45_fallback: bool = True,
        estimated_step_budget: int | None = None,
        cameras: list[Literal["head", "wrist_l", "wrist_r"]] | None = None,
    ) -> CallToolResult:
        """Atomic closed-loop pick (0-step IK pre-plan + down->down45 fallback + smooth grasp/lift + jaw-width receipt)."""
        if config.require_plan == "on" and memory.plan is None:
            raise ToolError("record_plan must precede execution")
        _record_self_step_budget(memory, estimated_step_budget)
        eff_cams = list(cameras) if cameras else ["head", "wrist_l" if arm == "left" else "wrist_r"]
        async with memory.lock:
            st_before = memory.state()
            step_before = int(st_before.get("step", 0))
            if st_before.get("episode_over"):
                return build_ari_observation_result(memory, eff_cams)
            request = dict(
                pick_and_verify=dict(
                    arm=arm,
                    tcp_xyz=list(tcp_xyz),
                    approach_preset=approach_preset,
                    jaw_yaw_deg=float(jaw_yaw_deg),
                    clearance_m=float(clearance_m),
                    lift_m=float(lift_m),
                    grasp_gripper=float(grasp_gripper),
                    allow_down45_fallback=bool(allow_down45_fallback),
                ),
                subgoal=subgoal,
                guardrails=config.guardrails,
            )
            receipt = await memory.submit(request)
            st_after = memory.state()
            obs_id = next_obs_id(memory, int(st_after.get("step", 0)))
            exec_res = receipt["result"]
            exp_upd = exp_mgr.on_execution_receipt(request=request, state=st_after, exec_result=exec_res)
            ari_rec = build_ari_receipt(
                obs_id=obs_id,
                commanded_intent=dict(tool="pick_and_verify", subgoal=subgoal, arm=arm, tcp_xyz=list(tcp_xyz), approach_preset=approach_preset, jaw_yaw_deg=jaw_yaw_deg),
                state=st_after,
                exec_result=exec_res,
                step_before=step_before,
                phase_hint=exp_mgr.phase,
                experience_update=exp_upd,
                self_budget=_build_self_budget_info(memory, int(st_after.get("step", 0))),
            )
            if exec_res.get("grasp_status"):
                ari_rec["grasp_status"] = exec_res["grasp_status"]
            memory.audit("pick_and_verify", request, {"result": exec_res, "ari_receipt": ari_rec})
            return build_ari_observation_result(memory, eff_cams, receipt=exec_res, ari_receipt=ari_rec)

    @server.tool()
    async def place_and_release(
        arm: Literal["left", "right"],
        tcp_xyz: list[float],
        subgoal: str = "Place and release object",
        approach_preset: Literal["down", "down45", "forward"] | None = None,
        jaw_yaw_deg: float | None = None,
        clearance_m: float = 0.08,
        retreat_m: float = 0.10,
        release_gripper: float = 1.0,
        allow_down45_fallback: bool = True,
        estimated_step_budget: int | None = None,
        cameras: list[Literal["head", "wrist_l", "wrist_r"]] | None = None,
    ) -> CallToolResult:
        """Atomic closed-loop place (0-step IK pre-plan + smooth descend + open/settle + vertical retreat)."""
        if config.require_plan == "on" and memory.plan is None:
            raise ToolError("record_plan must precede execution")
        _record_self_step_budget(memory, estimated_step_budget)
        eff_cams = list(cameras) if cameras else ["head", "wrist_l" if arm == "left" else "wrist_r"]
        async with memory.lock:
            st_before = memory.state()
            step_before = int(st_before.get("step", 0))
            if st_before.get("episode_over"):
                return build_ari_observation_result(memory, eff_cams)
            request = dict(
                place_and_release=dict(
                    arm=arm,
                    tcp_xyz=list(tcp_xyz),
                    approach_preset=approach_preset,
                    jaw_yaw_deg=float(jaw_yaw_deg) if jaw_yaw_deg is not None else None,
                    clearance_m=float(clearance_m),
                    retreat_m=float(retreat_m),
                    release_gripper=float(release_gripper),
                    allow_down45_fallback=bool(allow_down45_fallback),
                ),
                subgoal=subgoal,
                guardrails=config.guardrails,
            )
            receipt = await memory.submit(request)
            st_after = memory.state()
            obs_id = next_obs_id(memory, int(st_after.get("step", 0)))
            exec_res = receipt["result"]
            exp_upd = exp_mgr.on_execution_receipt(request=request, state=st_after, exec_result=exec_res)
            ari_rec = build_ari_receipt(
                obs_id=obs_id,
                commanded_intent=dict(tool="place_and_release", subgoal=subgoal, arm=arm, tcp_xyz=list(tcp_xyz), approach_preset=approach_preset, jaw_yaw_deg=jaw_yaw_deg),
                state=st_after,
                exec_result=exec_res,
                step_before=step_before,
                phase_hint=exp_mgr.phase,
                experience_update=exp_upd,
                self_budget=_build_self_budget_info(memory, int(st_after.get("step", 0))),
            )
            memory.audit("place_and_release", request, {"result": exec_res, "ari_receipt": ari_rec})
            return build_ari_observation_result(memory, eff_cams, receipt=exec_res, ari_receipt=ari_rec)
