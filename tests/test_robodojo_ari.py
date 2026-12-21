"""Offline unit tests for pure ARI RoboDojo guardrails and MCP server (zero Harness dependency)."""
from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock

import numpy as np
from mcp import Client

from ari.adapters.robodojo.ari_guardrails import (
    compile_targets_with_autoretime,
    execute_ari_delta,
    validate_joint_hold,
)
from ari.adapters.robodojo.x5_embodiment import (
    X5A_BRANCH_FLIP_RAD,
    X5CPUPlanner,
    extract_camera_calibration_from_obs,
    fk_link6,
    solve_ik_dls,
)
from ari.adapters.robodojo.ari_mcp import RoboDojoARIConfig, V3ARIConfig
from ari.adapters.robodojo.kinematics import (
    angle_between_deg,
    matrix_to_pose,
    pose_to_matrix,
    symbolic_tool_rotation,
    time_path,
)
from ari.adapters.robodojo.mcp.server import create_server
from ari.adapters.robodojo.mcp.session import EpisodeMemory
from ari.adapters.robodojo.rag_tasks import (
    GENERIC_ROBODOJO_ARI_SYSTEM_PROMPT,
    build_compliant_robodojo_prompt,
)
from ari.core.schemas import ARI_MANIFEST_SCHEMA, ARI_RECEIPT_SCHEMA, validate_manifest, validate_receipt

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
)


def _look_at_T(pos: list[float], target: list[float]) -> list[list[float]]:
    o = np.asarray(pos, dtype=float)
    z_axis = np.asarray(target, dtype=float) - o
    z_axis /= np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(z_axis, up))) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    T = np.eye(4, dtype=float)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = o
    return T.tolist()


def _make_obs_workspace(root: Path, step: int = 0) -> dict:
    obs_dir = root / "obs"
    obs_dir.mkdir(parents=True, exist_ok=True)
    K_head = [[400.0, 0.0, 200.0], [0.0, 400.0, 200.0], [0.0, 0.0, 1.0]]
    state = {
        "step": step,
        "episode_over": False,
        "left": {"tcp_xyz": [-0.20, 0.0, 0.95], "gripper": 1.0},
        "right": {"tcp_xyz": [0.20, 0.0, 0.95], "gripper": 1.0},
        "cameras": {
            "head": {"size": [400, 400], "intrinsics": K_head, "extrinsics_world": _look_at_T([0.0, -0.8, 1.6], [0.0, 0.0, 0.9])},
            "wrist_l": {"size": [400, 400], "intrinsics": K_head, "extrinsics_world": _look_at_T([-0.5, -0.5, 1.4], [0.0, 0.0, 0.9])},
            "wrist_r": {"size": [400, 400], "intrinsics": K_head, "extrinsics_world": _look_at_T([0.5, -0.5, 1.4], [0.0, 0.0, 0.9])},
        },
        "action_state": {
            "left_ee_pose": [-0.345, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
            "left_ee_joint_state": [1.0],
            "right_ee_pose": [0.055, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
            "right_ee_joint_state": [1.0],
        },
    }
    (obs_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    for cam in ("head", "wrist_l", "wrist_r"):
        (obs_dir / f"{cam}.png").write_bytes(TINY_PNG)
    return state


class TestRoboDojoARIGuardrails(unittest.TestCase):
    def test_pure_cpu_urdf_fk_ik_and_static_camera_calibration(self):
        q0 = np.array([0.1, -0.2, 0.3, -0.1, 0.05, 0.0], dtype=float)
        T_goal = fk_link6("left", q0)
        res = solve_ik_dls("left", T_goal, np.zeros(6, dtype=float))
        self.assertEqual(res["status"], "Success")
        T_sol = fk_link6("left", res["joint_value"])
        self.assertLess(float(np.linalg.norm(T_sol[:3, 3] - T_goal[:3, 3])), 1e-3)

        obs = {
            "state": {
                "left_ee_pose": matrix_to_pose(T_goal),
                "right_ee_pose": matrix_to_pose(fk_link6("right", np.zeros(6))),
            },
            "vision": {},
        }
        K_h, T_h = extract_camera_calibration_from_obs(obs, "cam_head", 640, 480)
        self.assertEqual(K_h.shape, (3, 3))
        self.assertEqual(T_h.shape, (4, 4))
        K_w, T_w = extract_camera_calibration_from_obs(obs, "cam_left_wrist", 640, 480)
        self.assertEqual(K_w.shape, (3, 3))
        self.assertEqual(T_w.shape, (4, 4))

    def test_autoretime_and_joint_hold(self):
        state = {
            "left_ee_pose": [-0.345, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
            "left_ee_joint_state": [1.0],
            "right_ee_pose": [0.055, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
            "right_ee_joint_state": [1.0],
        }
        rows, info = compile_targets_with_autoretime(
            state,
            [{"steps": 2, "right": {"tcp_xyz": [0.30, 0.0, 0.95], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "gripper": 1.0}}],
            max_rows=24,
        )
        self.assertTrue(info["auto_retimed"])
        self.assertGreater(len(rows), 2)
        jh = validate_joint_hold({"steps": 6, "right_gripper": 0.0}, max_steps=24)
        self.assertEqual(jh["steps"], 6)

    def test_pure_kinematics_and_symbolic_orientation(self):
        # Round-trip pose <-> matrix
        R_down0 = symbolic_tool_rotation("down", 0.0)
        np.testing.assert_allclose(R_down0[:, 0], [0.0, 0.0, -1.0], atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(R_down0)), 1.0, places=6)

        # Nearest symmetric jaw sign avoids 180-deg wrist flip
        R_flipped = R_down0 @ np.diag([1.0, -1.0, -1.0])
        R_near = symbolic_tool_rotation("down", 5.0, current=R_flipped)
        self.assertLess(angle_between_deg(R_flipped, R_near), 10.0)

        T = np.eye(4)
        T[:3, :3] = R_near
        T[:3, 3] = [0.1, -0.2, 0.9]
        T2 = pose_to_matrix(matrix_to_pose(T))
        np.testing.assert_allclose(T, T2, atol=1e-5)

        # Trapezoidal time_path
        seq = time_path(np.array([[0.0] * 6, [1.0, 0.5, -0.5, 0.0, 0.2, -0.3]]))
        self.assertGreaterEqual(seq.shape[0], 2)
        np.testing.assert_allclose(seq[-1], [1.0, 0.5, -0.5, 0.0, 0.2, -0.3], atol=1e-6)

        # Symbolic orientation works inside compile_targets_with_autoretime
        state = {
            "left_ee_pose": [-0.345, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
            "left_ee_joint_state": [1.0],
            "right_ee_pose": [0.055, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
            "right_ee_joint_state": [1.0],
        }
        rows, info = compile_targets_with_autoretime(
            state,
            [{"steps": 2, "right": {"tcp_xyz": [0.20, 0.0, 0.92], "approach_preset": "down", "jaw_yaw_deg": 45.0, "gripper": 1.0}}],
            max_rows=24,
        )
        self.assertGreaterEqual(len(rows), 2)
        self.assertLessEqual(len(rows), 24)


class TestRoboDojoPureARIMCP(unittest.TestCase):
    def test_pure_ari_mcp_manifest_and_receipt(self):
        async def _run():
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                ws = root / "ws"
                out = root / "out"
                out.mkdir()
                _make_obs_workspace(ws, step=0)
                mem = EpisodeMemory(workspace=ws, output=out, task="stack_bowls", no_rag=True, controller="delta")
                mem.submit = AsyncMock(
                    return_value={
                        "result": {
                            "submitted_rows": 2,
                            "executed_rows": 2,
                            "discarded_rows": 0,
                            "action_steps": 2,
                            "step": 2,
                            "episode_over": False,
                            "stopped_reason": "completed",
                        }
                    }
                )
                cfg = RoboDojoARIConfig.from_flags(ari_mode="ari_v2", no_rag=True)
                self.assertIs(V3ARIConfig, RoboDojoARIConfig)
                self.assertTrue(cfg.agent_track_compliant)
                server = create_server(mem, ari_config=cfg)
                async with Client(server) as client:
                    tools = {t.name for t in (await client.list_tools()).tools}
                    self.assertEqual(
                        tools,
                        {
                            "observe",
                            "zoom_inspect",
                            "measure_geometry",
                            "check_reach",
                            "pick_and_verify",
                            "place_and_release",
                            "execute_chunk",
                            "execute_joint_hold",
                        },
                    )
                    self.assertNotIn("retrieve_evidence", tools)
                    self.assertNotIn("record_plan", tools)
                    self.assertNotIn("measure_scene", tools)
                    self.assertNotIn("measure_planar", tools)

                    obs_res = await client.call_tool("observe", {"cameras": ["head"], "calibration": True, "overlay_grid": True})
                    obs_pkt = json.loads(obs_res.content[0].text)
                    self.assertEqual(obs_pkt["embodiment_manifest"]["schema_version"], ARI_MANIFEST_SCHEMA)
                    self.assertTrue(obs_pkt["embodiment_manifest"]["agent_track_compliant"])
                    self.assertEqual(validate_manifest(obs_pkt["embodiment_manifest"]), [])

                    # Pure-ARI calibrated geometry roundtrip + batch_ray_plane (zero HexaShell)
                    proj_res = await client.call_tool(
                        "measure_geometry",
                        {"command": "project_3d_to_2d", "camera": "head", "world_xyz": [0.10, -0.05, 0.90]},
                    )
                    proj_pkt = json.loads(proj_res.content[0].text)
                    self.assertTrue(proj_pkt["visible"])
                    ray_res = await client.call_tool(
                        "measure_geometry",
                        {"command": "ray_plane", "camera": "head", "u": proj_pkt["u"], "v": proj_pkt["v"], "plane_z": 0.90},
                    )
                    ray_pkt = json.loads(ray_res.content[0].text)
                    np.testing.assert_allclose(ray_pkt["world_xyz"], [0.10, -0.05, 0.90], atol=2e-3)

                    batch_res = await client.call_tool(
                        "measure_geometry",
                        {"command": "batch_ray_plane", "camera": "head", "pixels": [[proj_pkt["u"], proj_pkt["v"]]], "plane_z": 0.90},
                    )
                    batch_pkt = json.loads(batch_res.content[0].text)
                    self.assertEqual(len(batch_pkt["points"]), 1)
                    np.testing.assert_allclose(batch_pkt["points"][0]["world_xyz"], [0.10, -0.05, 0.90], atol=2e-3)

                    # Pure-ARI planar_transform end-to-end via calibrated camera projection
                    src_w = [[0.00, 0.00, 0.90], [0.10, 0.00, 0.90], [0.05, 0.08, 0.90]]
                    th = np.radians(25.0)
                    R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                    sc = np.mean([p[:2] for p in src_w], axis=0)
                    dst_w = []
                    for p in src_w:
                        q = (np.asarray(p[:2]) - sc) @ R2.T + sc + np.array([0.04, -0.03])
                        dst_w.append([float(q[0]), float(q[1]), 0.90])
                    src_uv = []
                    dst_uv = []
                    for p in src_w:
                        pr = json.loads((await client.call_tool("measure_geometry", {"command": "project_3d_to_2d", "camera": "head", "world_xyz": p})).content[0].text)
                        src_uv.append([pr["u"], pr["v"]])
                    for p in dst_w:
                        pr = json.loads((await client.call_tool("measure_geometry", {"command": "project_3d_to_2d", "camera": "head", "world_xyz": p})).content[0].text)
                        dst_uv.append([pr["u"], pr["v"]])
                    xf_res = await client.call_tool(
                        "measure_geometry",
                        {"command": "planar_transform", "camera": "head", "plane_z": 0.90, "src_pixels": src_uv, "dst_pixels": dst_uv},
                    )
                    xf_pkt = json.loads(xf_res.content[0].text)
                    np.testing.assert_allclose(xf_pkt["translation_xy_m"], [0.04, -0.03], atol=3e-3)
                    self.assertAlmostEqual(xf_pkt["rotation_deg"], 25.0, delta=0.8)
                    self.assertLess(xf_pkt["rms_residual_m"], 3e-3)

                    zoom_res = await client.call_tool(
                        "zoom_inspect",
                        {"camera": "head", "u": 200.0, "v": 200.0, "half_size_px": 40, "overlay_world_points": [[0.10, -0.05, 0.90]]},
                    )
                    zoom_pkt = json.loads(zoom_res.content[0].text)
                    self.assertEqual(zoom_pkt["camera"], "head")
                    self.assertEqual(len(zoom_pkt["overlay_projections"]), 1)

                    _make_obs_workspace(ws, step=2)
                    exec_res = await client.call_tool(
                        "execute_chunk",
                        {
                            "subgoal": "move right arm",
                            "expected_feedback": "right arm shifts",
                            "actions": [[0.0] * 6 + [1.0] + [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 2,
                            "cameras": ["head"],
                        },
                    )
                    exec_pkt = json.loads(exec_res.content[0].text)
                    self.assertEqual(exec_pkt["ari_receipt"]["schema_version"], ARI_RECEIPT_SCHEMA)
                    self.assertEqual(validate_receipt(exec_pkt["ari_receipt"]), [])

                    # Verify check_reach, pick_and_verify, and place_and_release MCP contracts
                    mem.submit = AsyncMock(
                        return_value={
                            "result": {
                                "reachable": True,
                                "requested_ok": True,
                                "recommended_arm": "right",
                                "recommended_approach_preset": "down",
                                "estimated_steps": 12,
                                "step": 2,
                                "action_steps": 0,
                            }
                        }
                    )
                    reach_res = await client.call_tool("check_reach", {"tcp_xyz": [0.15, -0.05, 0.85], "arm": "auto"})
                    reach_pkt = json.loads(reach_res.content[0].text)
                    self.assertTrue(reach_pkt["reachable"])

                    mem.submit = AsyncMock(
                        return_value={
                            "result": {
                                "action_space": "dual-arx-x5/pick_and_verify/25hz",
                                "arm": "right",
                                "used_approach_preset": "down45",
                                "fallback_used": True,
                                "grasp_status": {"status": "holding_verified", "holding": True, "settled_width_m": 0.032},
                                "submitted_rows": 26,
                                "executed_rows": 26,
                                "discarded_rows": 0,
                                "action_steps": 26,
                                "step": 28,
                                "episode_over": False,
                                "stopped_reason": "holding_verified",
                            }
                        }
                    )
                    pick_res = await client.call_tool("pick_and_verify", {"arm": "right", "tcp_xyz": [0.15, 0.05, 0.80]})
                    pick_pkt = json.loads(pick_res.content[0].text)
                    self.assertEqual(pick_pkt["ari_receipt"]["schema_version"], ARI_RECEIPT_SCHEMA)
                    self.assertEqual(pick_pkt["ari_receipt"]["stopped_reason"], "holding_verified")
                    self.assertEqual(validate_receipt(pick_pkt["ari_receipt"]), [])

                    mem.submit = AsyncMock(
                        return_value={
                            "result": {
                                "action_space": "dual-arx-x5/place_and_release/25hz",
                                "arm": "right",
                                "used_approach_preset": "down",
                                "fallback_used": False,
                                "submitted_rows": 22,
                                "executed_rows": 22,
                                "discarded_rows": 0,
                                "action_steps": 22,
                                "step": 50,
                                "episode_over": False,
                                "stopped_reason": "released",
                            }
                        }
                    )
                    place_res = await client.call_tool("place_and_release", {"arm": "right", "tcp_xyz": [0.10, -0.05, 0.82]})
                    place_pkt = json.loads(place_res.content[0].text)
                    self.assertEqual(place_pkt["ari_receipt"]["schema_version"], ARI_RECEIPT_SCHEMA)
                    self.assertEqual(place_pkt["ari_receipt"]["stopped_reason"], "released")
                    self.assertEqual(validate_receipt(place_pkt["ari_receipt"]), [])

        async def _bounded_offline_run():
            # Some sandboxes allow threads but deny asyncio's socketpair wakeup
            # writes. A periodic timer lets the real in-memory MCP dispatch and
            # worker completions progress without requiring socket permissions.
            async def clock_tick():
                while True:
                    await asyncio.sleep(0.01)

            ticker = asyncio.create_task(clock_tick())
            try:
                await asyncio.wait_for(_run(), timeout=15.0)
            finally:
                ticker.cancel()
                await asyncio.gather(ticker, return_exceptions=True)

        asyncio.run(_bounded_offline_run())

    def test_agent_track_task_invariance_and_compliant_prompt(self):
        """Identical tool set & manifest primitives across distinct tasks in default compliant mode."""
        async def _run():
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                tool_sets = {}
                expected_tools = {
                    "observe",
                    "zoom_inspect",
                    "measure_geometry",
                    "execute_chunk",
                    "execute_joint_hold",
                    "check_reach",
                    "pick_and_verify",
                    "place_and_release",
                }
                for task_name in ("stack_bowls", "fold_clothes", "push_T"):
                    ws = root / f"ws_{task_name}"
                    out = root / f"out_{task_name}"
                    out.mkdir()
                    _make_obs_workspace(ws, step=0)
                    mem = EpisodeMemory(workspace=ws, output=out, task=task_name, no_rag=True, controller="delta")
                    cfg = RoboDojoARIConfig.from_flags(ari_mode="ari_v2", no_rag=True)
                    self.assertTrue(cfg.agent_track_compliant)
                    server = create_server(mem, ari_config=cfg)
                    async with Client(server) as client:
                        tool_sets[task_name] = {t.name for t in (await client.list_tools()).tools}
                self.assertEqual(tool_sets["stack_bowls"], expected_tools)
                self.assertEqual(tool_sets["fold_clothes"], expected_tools)
                self.assertEqual(tool_sets["push_T"], expected_tools)

        asyncio.run(_run())

        p1 = build_compliant_robodojo_prompt("Push the T-shaped block into the target zone.")
        p2 = build_compliant_robodojo_prompt("Fold the sleeves of the garment neatly.")
        self.assertTrue(p1.startswith(GENERIC_ROBODOJO_ARI_SYSTEM_PROMPT))
        self.assertTrue(p2.startswith(GENERIC_ROBODOJO_ARI_SYSTEM_PROMPT))
        self.assertIn("T-shaped", p1)
        self.assertIn("sleeves", p2)

    def test_v121_primitives_adaptive_clearance_and_down45_fallback(self):
        """v1.2.1: place_and_release with preset=None falls back to down45 & steps down clearance/retreat."""
        import numpy as np
        from ari.adapters.robodojo.ari_primitives import execute_ari_pick, execute_ari_place
        from ari.adapters.robodojo.kinematics import PlanFailure

        class _FakeArm:
            def __init__(self):
                self._q = np.zeros(6, dtype=float)
                self._ee = np.eye(4, dtype=float)
                self._ee[:3, 3] = [0.1, -0.1, 0.85]
                self.tcp_to_ee = np.eye(4, dtype=float)
                self.joint_target = self._q.copy()
                self.gripper_target = 1.0
            def joints(self):
                return self._q.copy()
            def ee(self):
                return self._ee.copy()
            def tcp(self):
                return self._ee.copy()
            def measured_gripper_width_m(self):
                return 0.03 if self.gripper_target < 0.2 else 0.08

        class _FakeAPI:
            def __init__(self, max_z: float):
                self.max_z = max_z
                self.step = 0
                self.over = False
                self._arms = {"left": _FakeArm(), "right": _FakeArm()}
                self._env = type("E", (), {"ik_continuity_guard": None, "robot_manager": None})()
            def arm(self, side):
                return self._arms[side]
            def _plan(self, arm, T_clip, *, joints=None, start_ee=None):
                if float(T_clip[2, 3]) > self.max_z:
                    raise PlanFailure("ik", f"z={T_clip[2,3]:.3f} > {self.max_z}")
                return np.zeros((3, 6), dtype=float)
            def run(self, seq_map):
                self.step += 3
                return True
            def hold(self, n):
                self.step += int(n)
                return True

        # Target at z=0.80, clearance=0.10 -> z=0.90 fails (max_z=0.845), stepped down to 0.04 -> z=0.84 succeeds!
        api_place = _FakeAPI(max_z=0.845)
        res_p = execute_ari_place(api_place, {"arm": "left", "tcp_xyz": [0.10, -0.15, 0.80], "clearance_m": 0.10, "retreat_m": 0.10})
        self.assertEqual(res_p["stopped_reason"], "released")
        self.assertTrue(res_p["fallback_used"])
        self.assertLessEqual(res_p["used_clearance_m"], 0.041)

        api_pick = _FakeAPI(max_z=0.855)
        res_g = execute_ari_pick(api_pick, {"arm": "right", "tcp_xyz": [0.10, -0.15, 0.80], "clearance_m": 0.10, "lift_m": 0.10})
        self.assertEqual(res_g["stopped_reason"], "completed")
        self.assertEqual(res_g["grasp_status"]["status"], "closed")
        self.assertTrue(res_g["fallback_used"])
        self.assertLessEqual(res_g["used_clearance_m"], 0.051)

    def test_v130_comfort_retime_and_hardware_branch_guard(self):
        """v1.3.0: comfort_retime interpolation and pure-CPU hardware branch-flip rejection."""
        state = {
            "left_ee_pose": [0.0, -0.2, 0.85, 1.0, 0.0, 0.0, 0.0],
            "right_ee_pose": [0.2, -0.2, 0.85, 1.0, 0.0, 0.0, 0.0],
            "left_ee_joint_state": [1.0],
            "right_ee_joint_state": [1.0],
        }
        segs = [{"left": {"tcp_xyz": [0.35, -0.2, 0.85], "gripper": 1}, "steps": 5}]
        rows, info = compile_targets_with_autoretime(state, segs, max_rows=12, comfort_retime=True)
        self.assertLessEqual(len(rows), 12)
        self.assertGreaterEqual(len(rows), 10)

        # Hardware branch-flip guard rejects > pi/2 rad discontinuous jump at 0 sim steps.
        class _MiniArm:
            def __init__(self, side: str):
                self.side = side
                self._q = np.zeros(6, dtype=float)
                self.joint_target = np.zeros(6, dtype=float)
                self.gripper_target = 1.0
            def ee(self):
                return fk_link6(self.side, self._q)
            def joints(self):
                return self._q.copy()

        class _FlipPlanner:
            def __init__(self, jump: float):
                self._jump = jump
            def solve_ik_to_joint(self, seed, pose, real_robot_pose=None):
                q = np.asarray(seed, dtype=float).copy()
                q[0] += self._jump
                return {"status": "Success", "joint_value": q.tolist()}

        class _MiniAPI:
            def __init__(self, jump: float):
                self.step = 0
                self.over = False
                self.action_keys = {
                    "left": {"arm": "left_arm_joint_state", "gripper": "left_ee_joint_state"},
                    "right": {"arm": "right_arm_joint_state", "gripper": "right_ee_joint_state"},
                }
                self._arms = {"left": _MiniArm("left"), "right": _MiniArm("right")}
                self._planners = {"left": _FlipPlanner(jump), "right": X5CPUPlanner("right")}
                self.dispatched = []
                self.geometry = type("G", (), {"matrix_to_pose": staticmethod(matrix_to_pose)})()
            def arm(self, s):
                return self._arms[s]
            def planner(self, s):
                return self._planners[s]
            def step_action(self, cmd):
                self.dispatched.append(cmd)
                self.step += 1

        api = _MiniAPI(jump=X5A_BRANCH_FLIP_RAD + 0.5)
        row = [0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        out = execute_ari_delta(api, [row], guardrails="on")
        self.assertEqual(out["stopped_reason"], "ik_rejected")
        self.assertEqual(out["rejected"]["failure_mode"], "IK_BRANCH_FLIP")
        self.assertEqual(len(api.dispatched), 0)

    def test_long_transit_compression_and_fine_motion_preservation(self):
        """Bidirectional auto-retime compresses >=4 cm conservative transits without touching fine/hold/gripper segments."""
        state = {
            "left_ee_pose": [-0.345, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
            "left_ee_joint_state": [1.0],
            "right_ee_pose": [0.055, 0.0, 0.95, 1.0, 0.0, 0.0, 0.0],
            "right_ee_joint_state": [1.0],
        }
        # 1. Conservative 30 cm long-range transit requested at 30 steps -> compressed to ~16 steps (~0.50 m/s)
        rows_long, info_long = compile_targets_with_autoretime(
            state,
            [{"steps": 30, "right": {"tcp_xyz": [0.50, 0.0, 0.95], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "gripper": 1.0}}],
            max_rows=48,
        )
        self.assertTrue(info_long["auto_retimed"])
        self.assertGreater(info_long["compressed_steps"], 10)
        self.assertLessEqual(len(rows_long), 18)
        self.assertGreaterEqual(len(rows_long), 14)

        # 2. Short fine/pouring segment (2 cm, 12 steps) -> preserved verbatim
        rows_fine, info_fine = compile_targets_with_autoretime(
            state,
            [{"steps": 12, "right": {"tcp_xyz": [0.22, 0.0, 0.95], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "gripper": 1.0}}],
            max_rows=48,
        )
        self.assertFalse(info_fine["auto_retimed"])
        self.assertEqual(len(rows_fine), 12)

        # 3. Stationary dwell (0 cm, 10 steps) -> preserved verbatim
        rows_hold, info_hold = compile_targets_with_autoretime(
            state,
            [{"steps": 10, "right": {"gripper": 1.0}}],
            max_rows=48,
        )
        self.assertFalse(info_hold["auto_retimed"])
        self.assertEqual(len(rows_hold), 10)

        # 4. Long move with simultaneous gripper change (1.0 -> 0.0) -> preserved verbatim
        rows_grip, info_grip = compile_targets_with_autoretime(
            state,
            [{"steps": 14, "right": {"tcp_xyz": [0.35, 0.0, 0.95], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0], "gripper": 0.0}}],
            max_rows=48,
        )
        self.assertFalse(info_grip["auto_retimed"])
        self.assertEqual(len(rows_grip), 14)

    def test_primitive_stage_settle_cap_and_prompt_anchor(self):
        """pick_and_verify / place_and_release cap pre-gripper contact settle <= 2 and prompt anchors on 32 rows."""
        from ari.adapters.robodojo.ari_primitives import execute_ari_pick, execute_ari_place
        from ari.adapters.robodojo.kinematics import GRIPPER_STEPS
        from ari.adapters.robodojo.rag_tasks import GENERIC_ROBODOJO_ARI_SYSTEM_PROMPT

        self.assertEqual(GRIPPER_STEPS, 6)
        self.assertIn("up to 32 rows", GENERIC_ROBODOJO_ARI_SYSTEM_PROMPT)
        self.assertNotIn("up to 48 rows", GENERIC_ROBODOJO_ARI_SYSTEM_PROMPT)

        class _StaticLagArm:
            def __init__(self, side: str):
                self.tag = side
                self.joint_target = np.zeros(6, dtype=float)
                self.gripper_target = 1.0
                self.tcp_to_ee = np.eye(4, dtype=float)
            def joints(self):
                # Always 0.02 rad off joint_target to simulate tabletop/cloth contact steady-state lag
                return self.joint_target + 0.02
            def ee(self):
                return np.eye(4, dtype=float)
            def tcp(self):
                return np.eye(4, dtype=float)

        class _LagAPI:
            def __init__(self):
                self.step = 0
                self.over = False
                self._arms = {"left": _StaticLagArm("left"), "right": _StaticLagArm("right")}
            def arm(self, side: str):
                return self._arms[side]
            def _plan(self, arm, target, joints=None, start_ee=None):
                return np.zeros((4, 6), dtype=float)
            def run(self, seqs):
                self.step += max(len(v) for v in seqs.values())
                return True
            def hold(self, n):
                self.step += int(n)
                return True

        api = _LagAPI()
        res = execute_ari_pick(api, {"arm": "right", "tcp_xyz": [0.10, -0.15, 0.82]})
        by_stage = {st["stage"]: st for st in res["stages"]}
        self.assertEqual(by_stage["pre_grasp"]["settle_steps"], 2)
        self.assertEqual(by_stage["descend"]["settle_steps"], 2)
        self.assertEqual(by_stage["grasp_close"]["steps"], 6)
        self.assertEqual(by_stage["lift"]["settle_steps"], 4)

        res_p = execute_ari_place(api, {"arm": "right", "tcp_xyz": [0.10, -0.15, 0.82]})
        by_stage_p = {st["stage"]: st for st in res_p["stages"]}
        self.assertEqual(by_stage_p["pre_place"]["settle_steps"], 2)
        self.assertEqual(by_stage_p["place"]["settle_steps"], 2)
        self.assertEqual(by_stage_p["release_open"]["steps"], 6)
        self.assertEqual(by_stage_p["retreat"]["settle_steps"], 4)


if __name__ == "__main__":
    unittest.main()
