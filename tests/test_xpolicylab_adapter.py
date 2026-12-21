"""Offline regression tests for the XPolicyLab adapter and compliance fixes."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

from ari.adapters.robodojo.ari_guardrails import execute_ari_joint_hold
from ari.adapters.robodojo.ari_mcp import (
    RoboDojoARIConfig,
    _extract_achieved_pose,
    attach_ari_runtime,
    build_ari_observation_result,
)
from ari.adapters.robodojo.episode_api import _blank_cameras
from ari.adapters.robodojo.mcp.session import EpisodeMemory

REPO_ROOT = Path(__file__).resolve().parents[1]


def _blocking_stream_pair():
    """Use sockets when permitted, else real blocking pipe I/O with shutdown."""
    import socket
    sender, receiver = socket.socketpair()
    try:
        sender.sendall(b"x")
        assert receiver.recv(1) == b"x"
        return sender, receiver
    except PermissionError:
        sender.close()
        receiver.close()

    read_fd, write_fd = os.pipe()

    class PipeSender:
        fd = write_fd

        def sendall(self, data):
            view = memoryview(data)
            while view:
                fd = self.fd
                if fd is None:
                    raise OSError("pipe closed")
                view = view[os.write(fd, view):]

        def close(self):
            if self.fd is not None:
                fd, self.fd = self.fd, None
                os.close(fd)

    sender = PipeSender()

    class PipeRaw(io.RawIOBase):
        def readable(self):
            return True

        def readinto(self, buffer):
            data = os.read(read_fd, len(buffer))
            buffer[:len(data)] = data
            return len(data)

        def close(self):
            if not self.closed:
                os.close(read_fd)
            super().close()

    class PipeReceiver:
        def makefile(self, mode):
            raw = PipeRaw()
            raw._sock = self
            self.reader = io.BufferedReader(raw)
            return self.reader

        def settimeout(self, value):
            pass  # The hard-deadline watchdog must interrupt the blocked reader.

        def shutdown(self, how):
            sender.close()

        def close(self):
            sender.close()
            self.reader.close()

    return sender, PipeReceiver()


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestXPolicyLabAndComplianceFixes(unittest.TestCase):
    def test_xpolicylab_model_and_deploy_config_aligned(self) -> None:
        model_mod = _load_module("deploy/robodojo_xpolicylab/model.py", "xpl_rui_model")
        deploy_mod = _load_module("deploy/robodojo_xpolicylab/deploy.py", "xpl_rui_deploy")

        cfg = deploy_mod.load_deploy_config()
        self.assertEqual(cfg["policy_name"], "SimpleRUA")
        self.assertEqual(cfg["model"], "gpt-6.3-astra")
        self.assertEqual(cfg["protocol"], "ws")
        self.assertFalse(cfg["eval_batch"])
        self.assertEqual(cfg["obs_reuse"], "on")
        self.assertEqual(cfg["require_plan"], "off")
        self.assertEqual(cfg["reasoning_effort"], "xhigh")
        self.assertEqual(cfg["mcp_tool_timeout_sec"], 600)

        m = model_mod.Model(cfg)
        self.assertIsNone(m.reset())
        self.assertIsNone(m.update_obs({}))
        with self.assertRaises(RuntimeError):
            m.get_action()

    def test_extract_achieved_pose_reads_tcp_pos(self) -> None:
        state = {
            "left": {"tcp_pos": [0.1, 0.2, 0.9], "gripper": 0.5},
            "right": {"tcp_pos": [-0.1, 0.2, 0.9], "gripper": 1.0},
        }
        achieved = _extract_achieved_pose(state, {})
        self.assertEqual(achieved["left_tcp_xyz"], [0.1, 0.2, 0.9])
        self.assertEqual(achieved["right_tcp_xyz"], [-0.1, 0.2, 0.9])

    def test_build_ari_observation_blocks_injected_gt_and_redacts_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "task_s1_l7" / "workspace"
            out = Path(td) / "out"
            (ws / "obs").mkdir(parents=True)
            out.mkdir(parents=True)
            from PIL import Image
            for cam in ("head", "wrist_l", "wrist_r"):
                Image.new("RGB", (64, 48), color=(40, 80, 120)).save(ws / "obs" / f"{cam}.png")
            mem = EpisodeMemory(workspace=ws, output=out, task="stack_bowls", no_rag=True, controller="delta")
            attach_ari_runtime(mem, RoboDojoARIConfig.from_flags(ari_mode="ari_v2", no_rag=True))

            # Clean state produces relative obs_files (no seed/layout path leakage)
            (ws / "obs" / "state.json").write_text('{"step": 0, "left": {"tcp_pos": [0, 0, 1]}}', encoding="utf-8")
            res = build_ari_observation_result(mem, ["head"], calibration=False, overlay_grid=False)
            text = res.content[0].text
            self.assertNotIn("task_s1_l7", text)
            self.assertIn('"state":"obs/state.json"', text)

            # Injected object_poses MUST be blocked by assert_gt_free
            (ws / "obs" / "state.json").write_text('{"step": 0, "object_poses": {"bowl": [0, 0, 0.8]}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                build_ari_observation_result(mem, ["head"], calibration=False, overlay_grid=False)

    def test_joint_hold_writes_action_log(self) -> None:
        class _FakeArm:
            def __init__(self, name: str):
                self.joint_target = np.zeros(6)
                self.gripper_target = 1.0

            def joints(self):
                return np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=float)

        class _FakeAPI:
            def __init__(self, log_handle):
                self.actions = []
                self.action_keys = {
                    "left": {"arm": "left_arm_joint_state", "gripper": "left_ee_joint_state"},
                    "right": {"arm": "right_arm_joint_state", "gripper": "right_ee_joint_state"},
                }
                self._arms = {"left": _FakeArm("left"), "right": _FakeArm("right")}
                self._action_log = log_handle
                self.step = 0
                self.over = False

            def arm(self, side: str):
                return self._arms[side]

            def step_action(self, cmd):
                self.actions.append(cmd)
                self.step += 1

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "actions.jsonl"
            with log_path.open("w", encoding="utf-8") as fh:
                api = _FakeAPI(fh)
                out = execute_ari_joint_hold(api, {"steps": 3, "left_gripper": 0.0, "right_gripper": 1.0})
                self.assertEqual(out["executed_rows"], 3)
            lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 3)
            self.assertEqual(len(lines[0]["joint_hold"]), 14)
            self.assertIn("command", lines[0])

    def test_blank_cameras_inline_without_roboicl(self) -> None:
        good_rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
        black_rgb = np.zeros((16, 16, 3), dtype=np.uint8)
        obs_ok = {
            0: {
                "vision": {
                    "cam_head": {"color": good_rgb},
                    "cam_left_wrist": {"color": good_rgb},
                    "cam_right_wrist": {"color": good_rgb},
                }
            }
        }
        self.assertEqual(_blank_cameras(obs_ok), [])
        obs_bad = {
            0: {
                "vision": {
                    "cam_head": {"color": black_rgb},
                    "cam_left_wrist": {"color": good_rgb},
                    "cam_right_wrist": {"color": good_rgb},
                }
            }
        }
        self.assertEqual(_blank_cameras(obs_bad), [[0, "cam_head"]])

    def test_xpolicylab_eval_one_episode_end_to_end_live_instruction_and_obs_refresh(self) -> None:
        deploy_mod = _load_module("deploy/robodojo_xpolicylab/deploy.py", "xpl_rui_deploy_e2e")

        class _FakeCam:
            def get_world_pose(self, camera_axes="usd"):
                return np.array([0.0, 0.0, 1.5]), np.array([1.0, 0.0, 0.0, 0.0])

            def get_resolution(self):
                return (32, 24)

            def get_focal_length(self):
                return 24.0

            def get_horizontal_aperture(self):
                return 32.0

        class _FakeRobot:
            def __init__(self, side: str):
                self.robot_name = f"arx_{side}"
                self.arm_name = f"{side}_arm"
                self.gripper_name = f"{side}_grip"
                self.entity_origin_pose = [0.0, 0.25 if side == "left" else -0.25, 0.75, 1.0, 0.0, 0.0, 0.0]

        class _FakeOrigin:
            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return np.zeros(3)

        from ari.adapters.robodojo.kinematics import matrix_to_pose
        from ari.adapters.robodojo.x5_embodiment import fk_link6

        class _PublicOnlyTaskEnv:
            """Strict public-API TASK_ENV exposing ONLY get_obs, take_action, is_episode_end."""

            _ALLOWED = frozenset({"get_obs", "take_action", "is_episode_end"})

            def __init__(self):
                self._success = [True]
                self._end_flag = [False]
                self._ended = False
                self._fail_get_obs = False
                self._q = {"left": np.zeros(6), "right": np.zeros(6)}
                self._g = {"left": 1.0, "right": 1.0}
                self._actions = []

            def __getattribute__(self, name: str):
                if name.startswith("_") or name in object.__getattribute__(self, "_ALLOWED"):
                    return object.__getattribute__(self, name)
                raise AssertionError(f"Non-public TASK_ENV attribute accessed: {name!r}")

            def __setattr__(self, name: str, value) -> None:
                if name.startswith("_"):
                    object.__setattr__(self, name, value)
                    return
                raise AssertionError(f"Non-public TASK_ENV attribute mutated: {name!r}")

            def is_episode_end(self):
                return self._ended or self._end_flag[0]

            def get_obs(self):
                if self._fail_get_obs:
                    raise RuntimeError("camera_init_failed")
                rgb = np.full((24, 32, 3), 90, dtype=np.uint8)
                return {
                    "instruction": "Stack the bowls.",
                    "vision": {
                        "cam_head": {"color": rgb},
                        "cam_left_wrist": {"color": rgb},
                        "cam_right_wrist": {"color": rgb},
                    },
                    "state": {
                        "left_arm_joint_state": self._q["left"].tolist(),
                        "right_arm_joint_state": self._q["right"].tolist(),
                        "left_ee_pose": matrix_to_pose(fk_link6("left", self._q["left"])),
                        "right_ee_pose": matrix_to_pose(fk_link6("right", self._q["right"])),
                        "left_ee_joint_state": [self._g["left"]],
                        "right_ee_joint_state": [self._g["right"]],
                    },
                    "action": {
                        "left_arm_joint_state": self._q["left"].tolist(),
                        "right_arm_joint_state": self._q["right"].tolist(),
                        "left_ee_joint_state": [self._g["left"]],
                        "right_ee_joint_state": [self._g["right"]],
                    },
                    "extra_info": {
                        "detailed_instruction": "LIVE OFFICIAL INSTRUCTION FROM TASK_ENV"
                    },
                }

            def take_action(self, action):
                self._actions.append(action)

        seen_prompt: dict[str, str] = {}

        def _fake_runner(**kwargs):
            seen_prompt["prompt"] = kwargs["prompt"]
            ep_dir = Path(kwargs["output_dir"])
            assert (ep_dir / "obs" / "state.json").is_file()
            return {"completed_turns": 1, "failed_turns": 0, "stopped_reason": "assistant_stop"}

        with tempfile.TemporaryDirectory() as td, \
                mock.patch.object(deploy_mod, "_pick_free_port", return_value=18888), \
                mock.patch.object(deploy_mod.socket, "create_connection"), \
                mock.patch.object(deploy_mod, "_start_mcp_server", return_value=(lambda: True, lambda: None)):
            # 1) Default YAML load + assistant_stop leaves evaluator internal state untouched
            env = _PublicOnlyTaskEnv()
            with mock.patch.dict(os.environ, {"RUI_RESULT_DIR": td}, clear=False):
                with mock.patch.object(deploy_mod, "run_codex_episode", _fake_runner):
                    summary = deploy_mod.eval_one_episode(env, None)
            self.assertIsNone(summary["error"])
            self.assertTrue(env._success[0])
            self.assertFalse(env._end_flag[0])
            self.assertIn("LIVE OFFICIAL INSTRUCTION FROM TASK_ENV", seen_prompt["prompt"])
            ep_dir = Path(summary["episode_dir"])
            self.assertTrue((ep_dir / "obs" / "state.json").is_file())
            self.assertTrue((ep_dir / "actions.jsonl").is_file())
            self.assertTrue((ep_dir / "commands.jsonl").is_file())
            self.assertTrue((ep_dir / "xpolicylab_episode_summary.json").is_file())
            self.assertEqual(summary["effective_config"]["mcp_tool_timeout_sec"], 600)

            # 2) Runner error records error in summary without mutating evaluator internal state
            env_err = _PublicOnlyTaskEnv()

            def _failing_runner(**kwargs):
                raise RuntimeError("boom")

            with mock.patch.dict(os.environ, {"RUI_RESULT_DIR": td}, clear=False):
                with mock.patch.object(deploy_mod, "run_codex_episode", _failing_runner):
                    summary_err = deploy_mod.eval_one_episode(env_err, None)
            self.assertIn("RuntimeError: boom", summary_err["error"])
            self.assertTrue(env_err._success[0])
            self.assertFalse(env_err._end_flag[0])

            # 3) Native simulator-ended success preserves evaluator state
            env_ok = _PublicOnlyTaskEnv()

            def _solving_runner(**kwargs):
                env_ok._ended = True
                env_ok._end_flag[0] = True
                return {"completed_turns": 2, "failed_turns": 0, "stopped_reason": "episode_over"}

            with mock.patch.dict(os.environ, {"RUI_RESULT_DIR": td}, clear=False):
                with mock.patch.object(deploy_mod, "run_codex_episode", _solving_runner):
                    summary_ok = deploy_mod.eval_one_episode(env_ok, None)
            self.assertIsNone(summary_ok["error"])
            self.assertTrue(env_ok._success[0])

            # 4) Wall-clock timeout exits cleanly without mutating evaluator internal state
            env_to = _PublicOnlyTaskEnv()

            def _slow_runner(**kwargs):
                time.sleep(0.25)
                return {"completed_turns": 0, "failed_turns": 0, "stopped_reason": "wall_timeout"}

            cfg_to = deploy_mod.load_deploy_config()
            cfg_to["result_dir"] = td
            cfg_to["max_wall_seconds"] = -59.95
            with mock.patch.object(deploy_mod, "run_codex_episode", _slow_runner):
                summary_to = deploy_mod.eval_one_episode(env_to, None, deploy_cfg=cfg_to)
            self.assertIn("TimeoutError", str(summary_to["error"]))
            self.assertTrue(env_to._success[0])
            self.assertFalse(env_to._end_flag[0])

            # 5) Initialization exception propagates cleanly without mutating evaluator internal state
            env_init = _PublicOnlyTaskEnv()
            env_init._fail_get_obs = True
            with mock.patch.dict(os.environ, {"RUI_RESULT_DIR": td}, clear=False):
                with self.assertRaises(RuntimeError):
                    deploy_mod.eval_one_episode(env_init, None)
            self.assertTrue(env_init._success[0])
            self.assertFalse(env_init._end_flag[0])

    def test_resolve_official_prompt_strictly_live_detail_description_only(self) -> None:
        deploy_mod = _load_module("deploy/robodojo_xpolicylab/deploy.py", "xpl_rui_deploy_prompt")

        raw_short_only = {"instruction": "Stack the three bowls together."}
        with self.assertRaises(RuntimeError):
            deploy_mod._resolve_official_prompt(raw_short_only, "stack_bowls")

        raw_extra = {
            "instruction": "UNSANCTIONED EXTRA HINT",
            "extra_info": {"detailed_instruction": "FULL OFFICIAL DETAILED DESCRIPTION"},
        }
        prompt2 = deploy_mod._resolve_official_prompt(raw_extra, "stack_blocks")
        self.assertEqual(prompt2, "FULL OFFICIAL DETAILED DESCRIPTION")
        self.assertNotIn("UNSANCTIONED EXTRA HINT", prompt2)

        raw_extra_short = {"extra_info": {"instruction": "ONLY A SHORT GOAL"}}
        with self.assertRaises(RuntimeError):
            deploy_mod._resolve_official_prompt(raw_extra_short, "stack_bowls")

    def test_xpolicylab_transport_resilience_and_debug_mode_contract(self) -> None:
        model_mod = _load_module("deploy/robodojo_xpolicylab/model.py", "xpl_rui_model_dbg")
        deploy_mod = _load_module("deploy/robodojo_xpolicylab/deploy.py", "xpl_rui_deploy_dbg")

        cfg = deploy_mod.load_deploy_config()
        self.assertEqual(cfg["mcp_tool_timeout_sec"], 600)

        # Verify packaging completeness
        pkg_dir = REPO_ROOT / "deploy" / "robodojo_xpolicylab"
        for fname in (
            "__init__.py",
            "deploy.py",
            "deploy.yml",
            "model.py",
            "eval.sh",
            "setup_eval_policy_server.sh",
            "setup_eval_env_client.sh",
            "install.sh",
        ):
            self.assertTrue((pkg_dir / fname).is_file(), f"Missing {fname}")

        # Verify EVAL_ENV_TYPE=debug closed loop (happy path + fail-closed negative cases)
        with mock.patch.dict(os.environ, {"EVAL_ENV_TYPE": "debug"}, clear=False):
            m = model_mod.Model(cfg)
            m.reset()
            m.update_obs({"state": {"left_arm_joint_state": [0.0] * 6, "left_ee_joint_state": [1.0]}})
            acts = m.get_action()
            self.assertEqual(len(acts), 1)
            self.assertEqual(acts[0]["left_arm_joint_state"], [0.0] * 6)

            class _FakeDebugEnv:
                episode_step_limit = 5

                def __init__(self):
                    self.steps = 0

                def is_episode_end(self):
                    return self.steps >= 2

                def get_obs(self):
                    return {"state": {"left_arm_joint_state": [0.0] * 6}}

                def take_action(self, action):
                    self.steps += 1

            class _FakeClient:
                def __init__(self, model_obj):
                    self.m = model_obj
                    self.calls = []

                def call(self, func_name, obs=None):
                    self.calls.append(func_name)
                    if func_name == "reset":
                        return self.m.reset()
                    if func_name == "update_obs":
                        return self.m.update_obs(obs)
                    if func_name == "get_action":
                        return self.m.get_action()
                    return None

            dbg_env = _FakeDebugEnv()
            dbg_cli = _FakeClient(m)
            out = deploy_mod.eval_one_episode(dbg_env, dbg_cli)
            self.assertEqual(out["mode"], "debug")
            self.assertEqual(out["steps"], 2)
            self.assertIsNone(out["error"])

            # Negative 1: missing client MUST fail
            with self.assertRaises(RuntimeError):
                deploy_mod.eval_one_episode(_FakeDebugEnv(), None)

            # Negative 2: empty action chunk MUST fail (never silently return error=None)
            empty_cli = types.SimpleNamespace(
                call=lambda func_name, obs=None: [] if func_name == "get_action" else None
            )
            with self.assertRaises(RuntimeError):
                deploy_mod.eval_one_episode(_FakeDebugEnv(), empty_cli)

            # Negative 3: non-terminating env MUST hit step bound and fail
            stuck_env = _FakeDebugEnv()
            stuck_env.is_episode_end = lambda: False
            with self.assertRaises(RuntimeError):
                deploy_mod.eval_one_episode(stuck_env, _FakeClient(m))

            # Negative 4: empty dict, NaN, string, and dim-mismatch actions MUST fail
            for bad_action in (
                {},
                {"left_arm_joint_state": [float("nan")] * 6},
                {"left_arm_joint_state": ["0.0"] * 6},
                {"left_arm_joint_state": [0.0] * 3},
            ):
                bad_cli = types.SimpleNamespace(
                    call=lambda func_name, obs=None, ba=bad_action: [ba] if func_name == "get_action" else None
                )
                with self.assertRaises(RuntimeError, msg=f"Should reject {bad_action!r}"):
                    deploy_mod.eval_one_episode(_FakeDebugEnv(), bad_cli)

    def test_pure_public_api_delta_dispatch_and_branch_flip_rejection(self) -> None:
        from ari.adapters.robodojo.ari_guardrails import execute_ari_delta
        from ari.adapters.robodojo.episode_api import EpisodeAPI
        from ari.adapters.robodojo.kinematics import matrix_to_pose
        from ari.adapters.robodojo.x5_embodiment import fk_link6

        class _StrictStockEnv:
            _ALLOWED = frozenset({"get_obs", "take_action", "is_episode_end"})

            def __init__(self):
                self._q = {"left": np.zeros(6, dtype=float), "right": np.zeros(6, dtype=float)}
                self._g = {"left": 1.0, "right": 1.0}
                self._rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
                self._dispatched: list[dict] = []

            def __getattribute__(self, name: str):
                if name.startswith("_") or name in object.__getattribute__(self, "_ALLOWED"):
                    return object.__getattribute__(self, name)
                raise AssertionError(f"Non-public TASK_ENV attribute accessed: {name!r}")

            def is_episode_end(self) -> bool:
                return False

            def get_obs(self) -> dict:
                return {
                    "instruction": "Move smoothly.",
                    "extra_info": {"detailed_instruction": "Move smoothly."},
                    "vision": {
                        "cam_head": {"color": self._rgb},
                        "cam_left_wrist": {"color": self._rgb},
                        "cam_right_wrist": {"color": self._rgb},
                    },
                    "state": {
                        "left_arm_joint_state": self._q["left"].tolist(),
                        "right_arm_joint_state": self._q["right"].tolist(),
                        "left_ee_pose": matrix_to_pose(fk_link6("left", self._q["left"])),
                        "right_ee_pose": matrix_to_pose(fk_link6("right", self._q["right"])),
                        "left_ee_joint_state": [self._g["left"]],
                        "right_ee_joint_state": [self._g["right"]],
                    },
                    "action": {
                        "left_arm_joint_state": self._q["left"].tolist(),
                        "right_arm_joint_state": self._q["right"].tolist(),
                        "left_ee_joint_state": [self._g["left"]],
                        "right_ee_joint_state": [self._g["right"]],
                    },
                }

            def take_action(self, cmd: dict) -> None:
                self._dispatched.append(dict(cmd))
                for side in ("left", "right"):
                    k = f"{side}_arm_joint_state"
                    if k in cmd:
                        self._q[side] = np.asarray(cmd[k], dtype=float)
                    gk = f"{side}_ee_joint_state"
                    if gk in cmd:
                        self._g[side] = float(cmd[gk][0])

        with tempfile.TemporaryDirectory() as td:
            env = _StrictStockEnv()
            api = EpisodeAPI(env, Path(td))
            try:
                # 1) Smooth small Cartesian delta dispatches pure public joint command
                row_ok = [0.005, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                res1 = execute_ari_delta(api, [row_ok], guardrails="on")
                self.assertEqual(res1["stopped_reason"], "completed")
                self.assertEqual(len(env._dispatched), 1)
                self.assertIn("left_arm_joint_state", env._dispatched[0])
                self.assertNotIn("left_ee_pose", env._dispatched[0])

                # 2) Simulated branch flip (> pi/2 rad) rejects at 0 extra sim steps
                steps_before = len(env._dispatched)
                orig_solve = api.arm("left")._planner.solve_ik_to_joint
                api.arm("left")._planner.solve_ik_to_joint = lambda seed, pose, real_robot_pose=None: {
                    "status": "Success",
                    "joint_value": [2.8, 0.0, 0.0, 0.0, 0.0, 0.0],
                }
                res2 = execute_ari_delta(api, [row_ok], guardrails="on")
                api.arm("left")._planner.solve_ik_to_joint = orig_solve
                self.assertEqual(res2["stopped_reason"], "ik_rejected")
                self.assertEqual(len(env._dispatched), steps_before)
                self.assertEqual(res2["rejected"]["failure_mode"], "IK_BRANCH_FLIP")
            finally:
                api.close()

    def test_deploy_propagates_physx_errors(self) -> None:
        deploy_mod = _load_module("deploy/robodojo_xpolicylab/deploy.py", "xpl_rui_deploy_physx")

        class PhysXBrokenError(RuntimeError):
            pass

        class PhysXFatalError(RuntimeError):
            pass

        self.assertTrue(deploy_mod._is_native_physx_recovery_error(PhysXBrokenError("broken")))
        self.assertTrue(deploy_mod._is_native_physx_recovery_error(PhysXFatalError("fatal")))
        self.assertFalse(deploy_mod._is_native_physx_recovery_error(RuntimeError("ordinary")))

        with mock.patch.object(deploy_mod, "execute_ari_delta", return_value={"ok": True}) as mock_delta:
            res, code = deploy_mod._dispatch_request(object(), {"actions": [[0.0] * 14] * 48}, "off")
            self.assertEqual(code, 0)
            self.assertEqual(res, {"ok": True})
            mock_delta.assert_called_once_with(mock.ANY, [[0.0] * 14] * 48, guardrails="off", max_rows=48)

    def test_deploy_mcp_subprocess_isolation_from_kit_and_secrets(self) -> None:
        import subprocess
        import sys

        deploy_mod = _load_module("deploy/robodojo_xpolicylab/deploy.py", "xpl_rui_deploy_iso")

        # 1) Importing deploy.py MUST NOT eagerly import mcp/uvicorn/pydantic/starlette/anyio
        #    (prevents IsaacSim Kit private extension collisions on unmodified RoboDojo main.py).
        probe = (
            "import importlib.util, sys; "
            f"spec = importlib.util.spec_from_file_location('d', {str(REPO_ROOT / 'deploy/robodojo_xpolicylab/deploy.py')!r}); "
            "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
            "bad = [m for m in ('mcp', 'uvicorn', 'starlette', 'pydantic', 'anyio') if m in sys.modules]; "
            "assert not bad, f'Unexpected ASGI/MCP top-level imports: {bad}'"
        )
        env_probe = dict(os.environ)
        env_probe["PYTHONPATH"] = str(REPO_ROOT) + (
            os.pathsep + env_probe["PYTHONPATH"] if env_probe.get("PYTHONPATH") else ""
        )
        proc = subprocess.run([sys.executable, "-c", probe], env=env_probe, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

        # 2) _build_mcp_subprocess_env strips API secrets and IsaacSim Kit extscache paths
        fake_env = {
            "OPENAI_API_KEY": "sk-secret",
            "SPACETIMEAI_API_KEY": "sk-st-secret",
            "CUSTOM_LLM_KEY": "sk-custom",
            "PYTHONPATH": os.pathsep.join([
                "/opt/isaacsim/extscache/omni.kit.pip_archive/pip_prebundle",
                "/opt/isaacsim/exts/isaacsim.core/pip",
                "/opt/custom/libs",
            ]),
        }
        with mock.patch.dict(os.environ, fake_env, clear=True):
            clean = deploy_mod._build_mcp_subprocess_env(api_key_env="CUSTOM_LLM_KEY")
        for secret in ("OPENAI_API_KEY", "SPACETIMEAI_API_KEY", "CUSTOM_LLM_KEY"):
            self.assertNotIn(secret, clean)
        pp_entries = clean["PYTHONPATH"].split(os.pathsep)
        self.assertIn("/opt/custom/libs", pp_entries)
        self.assertFalse(any("extscache" in p or "/isaacsim/exts/" in p for p in pp_entries))

        # 3) _start_mcp_server defaults to subprocess with exact flags & clean shutdown
        with tempfile.TemporaryDirectory() as td:
            ws_dir = Path(td) / "ws"
            ep_dir = Path(td) / "ep"
            ws_dir.mkdir()
            ep_dir.mkdir()
            fake_popen_proc = types.SimpleNamespace(
                _code=None,
                poll=lambda: fake_popen_proc._code,
                terminate=lambda: setattr(fake_popen_proc, "_code", 0),
                wait=lambda timeout=None: 0,
                kill=lambda: setattr(fake_popen_proc, "_code", -9),
            )
            with mock.patch.object(deploy_mod.subprocess, "Popen", return_value=fake_popen_proc) as m_popen:
                alive, stop = deploy_mod._start_mcp_server(
                    ws_dir=ws_dir,
                    ep_dir=ep_dir,
                    task_name="stack_bowls",
                    port=19999,
                    guardrails="on",
                    obs_reuse="on",
                    require_plan="off",
                    api_key_env="OPENAI_API_KEY",
                )
                self.assertTrue(alive())
                cmd = m_popen.call_args.args[0]
                self.assertIn("ari.adapters.robodojo.mcp.server", cmd)
                self.assertIn("--ari-mode", cmd)
                self.assertIn("ari_v2", cmd)
                self.assertIn("--guardrails", cmd)
                self.assertIn("on", cmd)
                stop()
                self.assertFalse(alive())


if __name__ == "__main__":
    unittest.main()
