"""Public-interface boundary & failure-injection regressions; no GPU, TCP listener, SSH, or paid API calls."""
from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
import threading
import types

import numpy as np
import pytest

from ari.adapters.robodojo.episode_api import EpisodeAPI
from ari.adapters.robodojo.x5_embodiment import fk_link6
from ari.adapters.robodojo.kinematics import matrix_to_pose
from deploy.robodojo_xpolicylab import deploy as adapter


class StrictPublicTaskEnv:
    """Strict proxy exposing ONLY RoboDojo's 3 public methods: get_obs, take_action, is_episode_end."""

    _ALLOWED = frozenset({"get_obs", "take_action", "is_episode_end"})

    def __init__(self, *, max_steps_internal: int = 50) -> None:
        self._internal_success = [True]
        self._internal_end_flag = [False]
        self._fail_is_episode_end = False
        self._internal_steps = 0
        self._internal_limit = max_steps_internal
        self._q = {"left": np.zeros(6, dtype=float), "right": np.zeros(6, dtype=float)}
        self._g = {"left": 1.0, "right": 1.0}
        self._rgb = np.full((480, 640, 3), 128, dtype=np.uint8)

    def __getattribute__(self, name: str):
        if name.startswith("_") or name in object.__getattribute__(self, "_ALLOWED"):
            return object.__getattribute__(self, name)
        raise AssertionError(f"Policy accessed non-public TASK_ENV attribute: {name!r}")

    def __setattr__(self, name: str, value) -> None:
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        raise AssertionError(f"Policy mutated non-public TASK_ENV attribute: {name!r}")

    def is_episode_end(self) -> bool:
        if self._fail_is_episode_end:
            raise RuntimeError("native_query")
        return bool(self._internal_end_flag[0])

    def get_obs(self) -> dict:
        return {
            "instruction": "Stack the bowls.",
            "extra_info": {"detailed_instruction": "official instruction"},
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

    def take_action(self, action: dict) -> None:
        for side in ("left", "right"):
            if f"{side}_arm_joint_state" in action:
                self._q[side] = np.asarray(action[f"{side}_arm_joint_state"], dtype=float)
            if f"{side}_ee_joint_state" in action:
                self._g[side] = float(action[f"{side}_ee_joint_state"][0])
        self._internal_steps += 1
        if self._internal_steps >= self._internal_limit:
            self._internal_end_flag[0] = True


class FakeAPI:
    def __init__(self, env, output):
        self.env, self.output = env, output
        self.step = 0
        self.closed = False
        self.snapshots = 0
        self.stop_reason = None

    @property
    def over(self):
        return self.stop_reason is not None or self.env.is_episode_end()

    def raw_obs(self):
        return self.env.get_obs()

    def save_observation(self, path):
        self.snapshots += 1

    def stop(self, reason):
        self.stop_reason = reason

    def close(self):
        self.closed = True


@pytest.fixture
def episode(tmp_path, monkeypatch):
    env = StrictPublicTaskEnv()
    api = FakeAPI(env, tmp_path)
    seen = {}
    monkeypatch.setenv("RUI_RESULT_DIR", str(tmp_path))
    monkeypatch.setattr(adapter, "_XPolicyLabAPI", lambda *a: api)
    monkeypatch.setattr(adapter, "_pick_free_port", lambda: 18888)
    monkeypatch.setattr(adapter.socket, "create_connection", lambda *a, **k: nullcontext())

    def _fake_start_mcp(*, ws_dir, **k):
        seen.update(workspace=ws_dir)
        return (lambda: True), (lambda: None)

    monkeypatch.setattr(adapter, "_start_mcp_server", _fake_start_mcp)
    monkeypatch.setattr(adapter, "run_codex_episode", lambda **k: {})
    return env, api, seen, {"guardrails": "off"}


def test_episode_api_strictly_uses_public_interface(tmp_path):
    """EpisodeAPI must interact with TASK_ENV exclusively via get_obs / take_action / is_episode_end."""
    env = StrictPublicTaskEnv()
    api = EpisodeAPI(env, tmp_path)
    try:
        st = api.state()
        assert "step" in st and "sim_time_left_s" not in st and "step_limit" not in st
        assert "head" in st["cameras"] and "wrist_l" in st["cameras"] and "wrist_r" in st["cameras"]
        assert api.hold(2) is True
        assert api.step == 2
        api.stop("agent_exit")
        # Evaluator internal flags must remain untouched.
        assert env._internal_success == [True]
        assert env._internal_end_flag == [False]
    finally:
        api.close()


@pytest.mark.parametrize("failure", ["config", "constructor", "log_creation", "initial_snapshot", "stop", "native_query"])
def test_initialization_and_finalization_never_mutate_evaluator(episode, monkeypatch, failure):
    env, api, seen, cfg = episode

    def fail(*a, **k):
        raise RuntimeError(failure)

    if failure == "config":
        cfg["max_wall_seconds"] = "invalid"
    elif failure == "constructor":
        monkeypatch.setattr(adapter, "_XPolicyLabAPI", fail)
    elif failure == "log_creation":
        monkeypatch.setattr(Path, "touch", fail)
    elif failure == "initial_snapshot":
        monkeypatch.setattr(api, "save_observation", fail)
    elif failure == "stop":
        monkeypatch.setattr(api, "stop", fail)
    else:
        env._fail_is_episode_end = True
    with pytest.raises((RuntimeError, ValueError)):
        adapter.eval_one_episode(env, None, deploy_cfg=cfg)
    # Policy must never mutate evaluator internal success or end_flag.
    assert env._internal_success == [True]
    assert env._internal_end_flag == [False]
    if failure not in ("config", "constructor"):
        assert api.closed


@pytest.mark.parametrize("failure", ["observation", "dispatch_interrupt", "outbox", "result_log"])
def test_command_is_logged_before_physics_and_survives_later_failures(episode, monkeypatch, failure):
    env, api, seen, cfg = episode
    original_append = adapter._append_command
    request = {"actions": [[0] * 14]}

    def runner(**kwargs):
        workspace = seen["workspace"]
        (workspace / "inbox" / "001.json").write_text(json.dumps(request))
        done.wait(0.5)
        return {}

    def dispatch(*args):
        records = [json.loads(line) for line in (api.output / "commands.jsonl").read_text().splitlines()]
        assert records == [{"event": "request", "cmd": 1, "request": request, "step_before": 0}]
        if failure == "dispatch_interrupt":
            done.set()
            raise KeyboardInterrupt("interrupted physics")
        api.step = 1
        return {"ok": True}, 0

    def snapshot(path):
        api.snapshots += 1
        if api.snapshots > 3 and failure == "observation":
            raise OSError("snapshot failed after physics")

    def append(path, record):
        if record["event"] == "result" and failure == "result_log":
            done.set()
            raise OSError("result log unavailable")
        original_append(path, record)

    def write(path, record):
        if path.parent.name == "outbox":
            done.set()
            if failure == "outbox":
                raise OSError("outbox unavailable")

    done = threading.Event()

    def construct(task_env, output):
        api.output = output
        return api

    monkeypatch.setattr(adapter, "_XPolicyLabAPI", construct)
    monkeypatch.setattr(adapter, "run_codex_episode", runner)
    monkeypatch.setattr(adapter, "_dispatch_request", dispatch)
    monkeypatch.setattr(api, "save_observation", snapshot)
    monkeypatch.setattr(adapter, "_append_command", append)
    monkeypatch.setattr(adapter, "write_json", write)
    if failure == "observation":
        result = adapter.eval_one_episode(env, None, deploy_cfg=cfg)
        assert "ObservationError" in result["error"]
    else:
        with pytest.raises((OSError, KeyboardInterrupt)):
            adapter.eval_one_episode(env, None, deploy_cfg=cfg)
    records = [json.loads(line) for line in (api.output / "commands.jsonl").read_text().splitlines()]
    assert records[0]["event"] == "request"
    assert records[0]["request"] == request
    if failure in ("observation", "outbox"):
        assert records[1]["event"] == "result"
        assert records[1]["step_after"] == 1
    if failure == "observation":
        assert records[1]["observation"] is None
        assert "snapshot failed" in records[1]["obs_error"]
    assert api.closed
    assert env._internal_success == [True] and env._internal_end_flag == [False]
