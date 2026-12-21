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
from ari.runner.pure_api_runner import (
    DEFAULT_IMAGE_PRUNE_TRIGGER,
    DEFAULT_KEEP_RECENT_IMAGES,
    _call_chat_completions,
    _parse_sse_chat_completion,
    run_pure_api_episode,
)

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
        self.assertEqual(cfg["max_images_in_context"], DEFAULT_KEEP_RECENT_IMAGES)
        self.assertEqual(cfg["image_prune_trigger"], DEFAULT_IMAGE_PRUNE_TRIGGER)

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

    def test_sse_truncation_preserves_partial_chunks_and_socket_hard_deadline(self) -> None:
        truncated = [b'data: {"id":"1","choices":[{"delta":{"content":"partial"}}]}\n']
        with self.assertRaises(OSError) as ctx:
            _parse_sse_chat_completion(truncated)
        partial = getattr(ctx.exception, "partial_response", None)
        self.assertIsNotNone(partial)
        self.assertTrue(partial["truncated"])
        self.assertEqual(partial["choices"][0]["message"]["content"], "partial")
        self.assertEqual(len(partial["_stream_chunks"]), 1)

        # Verify _call_chat_completions passes partial chunks to on_attempt (never response=None)
        class _FakeSSEResp:
            status = 200
            headers = {"Content-Type": "text/event-stream"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return iter(truncated)

        attempts: list[dict] = []
        with mock.patch("urllib.request.urlopen", return_value=_FakeSSEResp()):
            with self.assertRaises(RuntimeError):
                _call_chat_completions(
                    base_url="https://example.invalid/v1",
                    api_key="test-key",
                    payload={"model": "m", "messages": []},
                    timeout=5.0,
                    max_retries=0,
                    on_attempt=lambda **kw: attempts.append(kw),
                )
        self.assertEqual(len(attempts), 1)
        self.assertIsNotNone(attempts[0]["response"])
        self.assertTrue(attempts[0]["response"]["truncated"])

        # Verify socket timeout is tightened before blocking read
        timeouts: list[float] = []

        class _FakeSock:
            def settimeout(self, t: float) -> None:
                timeouts.append(t)

        class _SlowSSEResp:
            def __init__(self):
                self._sock = _FakeSock()

            def __iter__(self):
                return self

            def __next__(self):
                raise TimeoutError("socket read timed out")

        with self.assertRaises(TimeoutError):
            _parse_sse_chat_completion(_SlowSSEResp(), deadline_monotonic=time.monotonic() + 2.0)
        self.assertTrue(timeouts and timeouts[0] <= 2.1)

        # Verify ConnectionResetError mid-stream preserves partial chunks into on_attempt
        class _ResetSSEResp:
            status = 200
            headers = {"Content-Type": "text/event-stream"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                yield truncated[0]
                raise ConnectionResetError("peer reset connection")

        reset_attempts: list[dict] = []
        with mock.patch("urllib.request.urlopen", return_value=_ResetSSEResp()):
            with self.assertRaises(RuntimeError):
                _call_chat_completions(
                    base_url="https://example.invalid/v1",
                    api_key="test-key",
                    payload={"model": "m", "messages": []},
                    timeout=5.0,
                    max_retries=0,
                    on_attempt=lambda **kw: reset_attempts.append(kw),
                )
        self.assertEqual(len(reset_attempts), 1)
        self.assertIsNotNone(reset_attempts[0]["response"])
        self.assertEqual(reset_attempts[0]["response"]["choices"][0]["message"]["content"], "partial")

        # Verify watchdog interruption through a real blocking HTTPResponse /
        # BufferedReader stream, including sandboxes that forbid socket I/O.
        import http.client
        import threading as _threading

        srv_sock, cli_sock = _blocking_stream_pair()
        stop_trickle = _threading.Event()

        def _trickle_server() -> None:
            try:
                srv_sock.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                )
                first = b'data: {"id":"tr","choices":[{"delta":{"content":"hi"}}]}\n'
                srv_sock.sendall(f"{len(first):x}\r\n".encode() + first + b"\r\n")
                # Trickle single bytes without newline indefinitely
                while not stop_trickle.is_set():
                    srv_sock.sendall(b"1\r\nx\r\n")
                    time.sleep(0.05)
            except OSError:
                pass
            finally:
                try:
                    srv_sock.close()
                except OSError:
                    pass

        t_srv = _threading.Thread(target=_trickle_server, daemon=True)
        t_srv.start()
        try:
            http_resp = http.client.HTTPResponse(cli_sock)
            http_resp.begin()
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError) as ctx:
                _parse_sse_chat_completion(http_resp, deadline_monotonic=t0 + 0.25)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.55)
            partial = getattr(ctx.exception, "partial_response", None)
            self.assertIsNotNone(partial)
            self.assertEqual(partial["choices"][0]["message"]["content"], "hi")
        finally:
            stop_trickle.set()
            try:
                cli_sock.close()
            except OSError:
                pass
            t_srv.join(timeout=2.0)

    def test_explicit_api_key_env_resolves_dotenv_base_url(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_path = Path(td) / ".env"
            env_path.write_text("OPENAI_BASE_URL=https://custom-endpoint.example/v1\n", encoding="utf-8")
            out_dir = Path(td) / "ep"
            seen: dict[str, str] = {}

            def _fake_chat(**kwargs):
                seen["base_url"] = kwargs["base_url"]
                seen["api_key"] = kwargs["api_key"]
                return (
                    {
                        "id": "chat-1",
                        "model": "m",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                    },
                    200,
                    0,
                )

            with mock.patch.dict(os.environ, {"TEST_CUSTOM_API_KEY": "sk-test-123"}, clear=True):
                with mock.patch("ari.runner.pure_api_runner.StreamableHTTPMCPClient.initialize", return_value={}), \
                        mock.patch("ari.runner.pure_api_runner.StreamableHTTPMCPClient.list_tools", return_value=[]), \
                        mock.patch("ari.runner.pure_api_runner._call_chat_completions", side_effect=_fake_chat):
                    summary = run_pure_api_episode(
                        mcp_url="http://127.0.0.1:1/mcp",
                        prompt="test",
                        output_dir=out_dir,
                        api_key_env="TEST_CUSTOM_API_KEY",
                        env_file=env_path,
                    )
            self.assertEqual(seen["base_url"], "https://custom-endpoint.example/v1")
            self.assertEqual(seen["api_key"], "sk-test-123")
            self.assertEqual(summary["base_url"], "https://custom-endpoint.example/v1")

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
                with mock.patch.object(deploy_mod, "run_pure_api_episode", _fake_runner):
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
            self.assertEqual(summary["effective_config"]["request_timeout"], 300.0)
            self.assertEqual(summary["effective_config"]["max_retries"], 8)

            # 2) Runner error records error in summary without mutating evaluator internal state
            env_err = _PublicOnlyTaskEnv()

            def _failing_runner(**kwargs):
                raise RuntimeError("boom")

            with mock.patch.dict(os.environ, {"RUI_RESULT_DIR": td}, clear=False):
                with mock.patch.object(deploy_mod, "run_pure_api_episode", _failing_runner):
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
                with mock.patch.object(deploy_mod, "run_pure_api_episode", _solving_runner):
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
            with mock.patch.object(deploy_mod, "run_pure_api_episode", _slow_runner):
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
        self.assertEqual(cfg["request_timeout"], 300)
        self.assertEqual(cfg["max_retries"], 8)

        # Verify packaging completeness
        pkg_dir = REPO_ROOT / "deploy" / "robodojo_xpolicylab"
        for fname in (
            "__init__.py",
            "deploy.py",
            "deploy.yml",
            "model.py",
            "codex_broker_client.py",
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

    def test_sse_read_timeout_never_expands_to_episode_deadline_and_retries(self) -> None:
        from ari.runner.pure_api_runner import _SSEStreamError

        seen_timeouts: list[float] = []

        class _TimeoutOnceResp:
            status = 200
            headers = {"Content-Type": "text/event-stream"}

            def __init__(self, should_timeout: bool):
                self._should_timeout = should_timeout

            def settimeout(self, val: float):
                seen_timeouts.append(val)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __iter__(self):
                return self

            def __next__(self):
                if self._should_timeout:
                    raise TimeoutError("simulated per-read socket stall")
                self._done = getattr(self, "_done", 0) + 1
                if self._done == 1:
                    return b'data: {"id":"ok","choices":[{"delta":{"content":"recovered"},"finish_reason":"stop"}]}\n'
                if self._done == 2:
                    return b"data: [DONE]\n"
                raise StopIteration

        # 1) Per-read TimeoutError while episode deadline is far away MUST raise retryable _SSEStreamError
        #    and settimeout MUST be clamped to read_timeout (12.0), NOT expanded to rem (~2400s).
        far_deadline = time.monotonic() + 2400.0
        with self.assertRaises(_SSEStreamError):
            _parse_sse_chat_completion(
                _TimeoutOnceResp(should_timeout=True),
                deadline_monotonic=far_deadline,
                read_timeout=12.0,
            )
        self.assertTrue(seen_timeouts)
        self.assertLessEqual(max(seen_timeouts), 12.05)

        # 2) _call_chat_completions MUST retry after per-read SSE TimeoutError and succeed on attempt 2
        seen_timeouts.clear()
        calls = {"n": 0}

        def _fake_urlopen(req, timeout=None):
            calls["n"] += 1
            return _TimeoutOnceResp(should_timeout=(calls["n"] == 1))

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen), mock.patch("time.sleep"):
            data, status, retries = _call_chat_completions(
                base_url="https://example.invalid/v1",
                api_key="test-key",
                payload={"model": "m", "messages": []},
                timeout=12.0,
                max_retries=2,
                deadline_monotonic=far_deadline,
            )
        self.assertEqual(status, 200)
        self.assertEqual(retries, 1)
        self.assertEqual(data["choices"][0]["message"]["content"], "recovered")
        self.assertLessEqual(max(seen_timeouts), 12.05)


if __name__ == "__main__":
    unittest.main()
