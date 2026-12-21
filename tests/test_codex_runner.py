"""Offline unit tests for the self-contained local Codex CLI MCP runner."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from ari.runner.codex_runner import (
    DISABLED_FEATURES,
    _build_codex_command,
    _compact_images,
    run_codex_episode,
)


class _FakeCodexProc:
    def __init__(self, stdout_lines: list[str], *, returncode: int = 0) -> None:
        self.pid = 99999
        self.stdin = io.StringIO()
        self.stdout = iter(stdout_lines)
        self._rc = returncode
        self._done = False

    def poll(self):
        return self._rc if self._done else None

    def wait(self, timeout=None):
        self._done = True
        return self._rc

    def terminate(self):
        self._done = True

    def kill(self):
        self._done = True


class TestCodexRunner(unittest.TestCase):
    def test_build_command_disables_builtin_tools_and_supports_custom_base_url(self) -> None:
        cmd = _build_codex_command(
            codex_bin="/usr/bin/codex",
            ws_dir=Path("/tmp/ws"),
            ans_path=Path("/tmp/ans.txt"),
            mcp_url="http://127.0.0.1:19999/mcp",
            model="gpt-6.3-astra",
            reasoning_effort="xhigh",
            mcp_tool_timeout_sec=600,
            base_url="https://api.example.test/v1",
            api_key_env="OPENAI_API_KEY",
            use_api_key_auth=True,
        )
        joined = " ".join(cmd)
        self.assertIn("--ignore-user-config", cmd)
        self.assertIn("--ignore-rules", cmd)
        self.assertIn("--ephemeral", cmd)
        self.assertIn("--sandbox", cmd)
        self.assertIn("read-only", cmd)
        self.assertIn('model_provider="custom"', joined)
        self.assertIn('model_providers.custom.base_url="https://api.example.test/v1"', joined)
        self.assertIn('model_providers.custom.wire_api="responses"', joined)
        self.assertIn("model_providers.custom.supports_websockets=false", joined)
        self.assertIn('model_providers.custom.env_key="OPENAI_API_KEY"', joined)
        self.assertIn('mcp_servers.rui.url="http://127.0.0.1:19999/mcp"', joined)
        for feat in DISABLED_FEATURES:
            self.assertIn(f"features.{feat}=false", joined)

    def test_compact_images_replaces_base64_with_metadata(self) -> None:
        b64_blob = "iVBORw0KGgo" + ("A" * 400)
        ev = {
            "type": "item.completed",
            "item": {
                "type": "mcp_tool_call",
                "result": {"content": [{"type": "image", "mimeType": "image/png", "data": b64_blob}]},
            },
        }
        out = _compact_images(ev, include_b64=False)
        img = out["item"]["result"]["content"][0]
        self.assertTrue(img["omitted_b64"])
        self.assertIn("sha256", img)
        self.assertNotIn("data", img)

    def test_run_codex_episode_persists_sanitized_logs_without_secrets(self) -> None:
        b64_blob = "iVBORw0KGgo" + ("B" * 400)
        stdout_lines = [
            json.dumps({
                "type": "item.completed",
                "item": {
                    "type": "mcp_tool_call",
                    "tool": "observe",
                    "result": {"content": [{"type": "image", "mimeType": "image/png", "data": b64_blob}]},
                },
            }) + "\n",
            json.dumps({
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "Task complete."},
            }) + "\n",
            json.dumps({
                "type": "turn.completed",
                "usage": {"input_tokens": 100, "cached_input_tokens": 80, "output_tokens": 20},
            }) + "\n",
        ]
        seen: dict[str, object] = {}

        def _fake_popen(cmd, **kwargs):
            seen["cmd"] = cmd
            seen["env"] = kwargs["env"]
            return _FakeCodexProc(stdout_lines, returncode=0)

        secret = "sk-test-secret-never-write"
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ep"
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": secret}, clear=True), \
                    mock.patch("ari.runner.codex_runner.resolve_codex_bin", return_value="/usr/bin/codex"), \
                    mock.patch("ari.runner.codex_runner.subprocess.Popen", side_effect=_fake_popen):
                summary = run_codex_episode(
                    mcp_url="http://127.0.0.1:18888/mcp",
                    prompt="Stack bowls.",
                    system_prompt="System.",
                    output_dir=out_dir,
                    model="gpt-6.3-astra",
                    reasoning_effort="xhigh",
                    base_url="https://api.example.test/v1",
                    api_key_env="OPENAI_API_KEY",
                    task_name="stack_bowls",
                    stop_event=threading.Event(),
                )
            self.assertEqual(summary["status"], "done")
            self.assertEqual(summary["turns"], 1)
            self.assertEqual(summary["tool_calls"], 1)
            self.assertEqual(summary["final_text"], "Task complete.")
            self.assertEqual(summary["usage"]["cached_input_tokens"], 80)
            self.assertIn("CODEX_HOME", seen["env"])
            for fname in ("codex-events.jsonl", "api-raw-qa.jsonl", "messages.json"):
                text = (out_dir / fname).read_text(encoding="utf-8")
                self.assertNotIn(secret, text)
                self.assertNotIn(b64_blob, text)
            qa = json.loads((out_dir / "api-raw-qa.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(qa["schema"], "raw_api_qa.v1")
            self.assertEqual(qa["transport"], "codex_cli_mcp")

    def test_run_codex_episode_raises_on_turn_failed(self) -> None:
        stdout_lines = [
            json.dumps({"type": "turn.failed", "error": {"message": "upstream failure"}}) + "\n",
        ]
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "ep"
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True), \
                    mock.patch("ari.runner.codex_runner.resolve_codex_bin", return_value="/usr/bin/codex"), \
                    mock.patch("ari.runner.codex_runner.subprocess.Popen", return_value=_FakeCodexProc(stdout_lines, returncode=1)):
                with self.assertRaises(RuntimeError) as ctx:
                    run_codex_episode(
                        mcp_url="http://127.0.0.1:18888/mcp",
                        prompt="Stack bowls.",
                        system_prompt="System.",
                        output_dir=out_dir,
                    )
            self.assertIn("upstream failure", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
