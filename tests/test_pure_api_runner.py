#!/usr/bin/env python3
"""Unit tests for harness_free/pure_api_runner.py."""
from __future__ import annotations

import base64
import copy
from email.message import Message
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse
import zlib

HARNESS_FREE_DIR = Path(__file__).resolve().parent
if str(HARNESS_FREE_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_FREE_DIR))

from ari.runner import pure_api_runner as par


class InProcessHTTPServer:
    """Run the actual mock HTTP handlers without binding sandbox-blocked sockets."""

    servers: dict[str, 'InProcessHTTPServer'] = {}
    next_port = 20000
    opener_patch = None

    def __init__(self, address, handler):
        type(self).next_port += 1
        self.server_address = (address[0], type(self).next_port)
        self.server_port = self.server_address[1]
        self.handler = handler
        self.netloc = f"{address[0]}:{self.server_address[1]}"
        if not self.servers:
            type(self).opener_patch = patch.object(par.urllib.request, "urlopen", self.urlopen)
            type(self).opener_patch.start()
        self.servers[self.netloc] = self

    @classmethod
    def urlopen(cls, request, timeout=None):
        server = cls.servers[urllib.parse.urlsplit(request.full_url).netloc]
        handler = server.handler.__new__(server.handler)
        handler.path = urllib.parse.urlsplit(request.full_url).path
        handler.rfile = io.BytesIO(request.data or b"")
        handler.wfile = io.BytesIO()
        handler.headers = Message()
        for key, value in request.header_items():
            handler.headers[key] = value
        handler.headers["Content-Length"] = str(len(request.data or b""))
        headers = Message()
        status = 200

        def send_response(value):
            nonlocal status
            status = value

        handler.send_response = send_response
        handler.send_header = lambda key, value: headers.__setitem__(key, value)
        handler.end_headers = lambda: None
        getattr(handler, "do_" + request.get_method())()
        body = handler.wfile.getvalue()
        if status >= 400:
            raise urllib.error.HTTPError(request.full_url, status, "fixture", headers, io.BytesIO(body))
        response = io.BytesIO(body)
        response.status = status
        response.headers = headers
        return response

    def serve_forever(self):
        pass

    def shutdown(self):
        pass

    def server_close(self):
        self.servers.pop(self.netloc)
        if not self.servers:
            type(self).opener_patch.stop()


def _mock_http_server(address, handler):
    try:
        return ThreadingHTTPServer(address, handler)
    except PermissionError:
        return InProcessHTTPServer(address, handler)


def _make_tiny_png_b64(rgb: tuple[int, int, int] = (255, 0, 0)) -> str:
    w, h = 4, 4
    raw = b"".join(b"\x00" + bytes(list(rgb) * w) for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


class MockMCPServer:
    """Local mock Streamable HTTP MCP server supporting JSON and SSE modes."""

    def __init__(self, *, sse_mode: bool = False, has_observe: bool = True, tool_result=None) -> None:
        self.sse_mode = sse_mode
        self.session_id = "test-session-abc123"
        self.received_methods: list[str] = []
        self.received_session_ids: list[str | None] = []
        self.call_count = 0
        self.calls: list[dict] = []
        self.png_b64 = _make_tiny_png_b64()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_DELETE(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"closed": true}')

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                msg = json.loads(self.rfile.read(length).decode("utf-8"))
                method = msg.get("method")
                req_id = msg.get("id")
                parent.received_methods.append(str(method))
                parent.received_session_ids.append(self.headers.get("Mcp-Session-Id"))

                if req_id is None:
                    self.send_response(202)
                    self.send_header("Mcp-Session-Id", parent.session_id)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if method == "initialize":
                    result = {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "mock-ari", "version": "0.1"},
                        "instructions": "Call observe first.",
                    }
                elif method == "tools/list":
                    result = {
                        "tools": [
                            {
                                "name": "observe",
                                "description": "Return RGB frames and state.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"cameras": {"type": "array", "items": {"type": "string"}}},
                                },
                            },
                            {
                                "name": "execute_chunk",
                                "description": "Execute action chunk.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"subgoal": {"type": "string"}},
                                    "required": ["subgoal"],
                                },
                            },
                        ]
                    }
                elif method == "tools/call":
                    parent.call_count += 1
                    params = msg.get("params") or {}
                    tname = params.get("name")
                    parent.calls.append(copy.deepcopy(params))
                    ep_over = bool((params.get("arguments") or {}).get("finish", False))
                    result = {
                        "isError": False,
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {"observation": {"step": parent.call_count * 10, "episode_over": ep_over}}
                                ),
                            },
                            {"type": "text", "text": f"CURRENT agentview, step {parent.call_count * 10}"},
                            {"type": "image", "mimeType": "image/png", "data": parent.png_b64},
                            {"type": "text", "text": f"CURRENT wrist, step {parent.call_count * 10}"},
                            {"type": "image", "mimeType": "image/png", "data": parent.png_b64},
                        ],
                    }
                    if tname == "unknown_tool":
                        result = {"isError": True, "content": [{"type": "text", "text": "Unknown tool"}]}
                    if tool_result is not None:
                        result = tool_result(tname, params.get("arguments") or {}, parent.call_count)
                else:
                    result = {}

                if method == "tools/list" and not has_observe:
                    result["tools"] = [t for t in result["tools"] if t["name"] != "observe"]
                rpc = {"jsonrpc": "2.0", "id": req_id, "result": result}
                if parent.sse_mode:
                    body = f"event: message\ndata: {json.dumps(rpc)}\n\n".encode("utf-8")
                    ctype = "text/event-stream"
                else:
                    body = json.dumps(rpc).encode("utf-8")
                    ctype = "application/json"

                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Mcp-Session-Id", parent.session_id)
                self.end_headers()
                self.wfile.write(body)

        self.server = _mock_http_server(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class MockOpenAIServer:
    """Local mock OpenAI /v1/chat/completions server with programmable responses."""

    def __init__(self, script: list[tuple[int, dict | str]], *, delay_s: float = 0.0,
                 simulate_prefix_cache: bool = False) -> None:
        self.script = list(script)
        self.delay_s = delay_s
        self.requests: list[dict] = []
        self.auth_headers: list[str | None] = []
        self._idx = 0
        self.previous_prefix = b""
        self.simulate_prefix_cache = simulate_prefix_cache
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.requests.append(body)
                parent.auth_headers.append(self.headers.get("Authorization"))
                idx = min(parent._idx, len(parent.script) - 1)
                parent._idx += 1
                status, payload = parent.script[idx]
                if parent.simulate_prefix_cache and isinstance(payload, dict) and status == 200:
                    payload = copy.deepcopy(payload)
                    # Deterministic proxy: 4 UTF-8 bytes/token, 1,024 tokens/image,
                    # exact longest shared prefix, 1,024 minimum, 128-token blocks.
                    # This models prefix invalidation, not provider tokenization/TTFT.
                    weighted = copy.deepcopy(body["messages"])
                    for message in weighted:
                        if isinstance(message.get("content"), list):
                            for block in message["content"]:
                                if block.get("type") == "image_url":
                                    block["image_url"]["url"] += "X" * 4096
                    prefix = json.dumps(body["tools"], sort_keys=True).encode() + b"\n" + b"\n".join(
                        json.dumps(m, sort_keys=True).encode() for m in weighted
                    )
                    shared = 0
                    for left, right in zip(parent.previous_prefix, prefix):
                        if left != right:
                            break
                        shared += 1
                    cached = (shared // 4 // 128) * 128
                    if cached < 1024:
                        cached = 0
                    payload["usage"] = {"prompt_tokens": len(prefix) // 4,
                                        "prompt_tokens_details": {"cached_tokens": cached}}
                    parent.previous_prefix = prefix
                raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = _mock_http_server(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _count_images(messages: list[dict]) -> int:
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get("type") == "image_url":
                    n += 1
    return n


class TestPureAPIRunner(unittest.TestCase):
    @staticmethod
    def completion(*, tool: bool = False, usage: dict | None = None, reasoning: bool = False) -> dict:
        message = {"role": "assistant", "content": None if tool else "Done."}
        if tool:
            message["tool_calls"] = [{"id": "call_test", "type": "function",
                                      "function": {"name": "observe", "arguments": '{ "cameras": [] }'}}]
        if reasoning:
            message["reasoning_content"] = "  Inspect current RGB.\n"
        return {"choices": [{"finish_reason": "tool_calls" if tool else "stop", "message": message}],
                "usage": usage or {}}

    @classmethod
    def tool_completion(cls, name: str, arguments: dict, *, text=None, usage=None) -> dict:
        result = cls.completion(usage=usage)
        result["choices"][0].update(finish_reason="tool_calls", message={
            "role": "assistant", "content": text, "tool_calls": [{
                "id": "call_fixture", "type": "function", "function": {
                    "name": name, "arguments": json.dumps(arguments)}}]})
        return result

    def test_two_phases_isolate_history_share_prefix_and_aggregate_telemetry(self) -> None:
        usage = {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80},
                 "completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 3}}
        def phase(goal, **kwargs):
            return 200, self.tool_completion("run_phase_subagent", {"phase_goal": goal, **kwargs}, usage=usage)
        mcp = MockMCPServer()
        server = MockOpenAIServer([
            phase("Complete one object", verify_cameras=["wrist_r"]),
            (200, self.tool_completion("execute_chunk", {"subgoal": "NOISY_PHASE_ONE_PIXEL_RETRY"}, usage=usage)),
            (200, self.completion(usage=usage)),
            phase("Complete the next object", handoff_notes="One slot is occupied."),
            (200, self.tool_completion("execute_chunk", {"subgoal": "next"}, usage=usage)),
            (200, self.completion(usage=usage)),
            (200, self.completion(usage=usage)),
        ])
        try:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td)
                summary = par.run_pure_api_episode(
                    mcp_url=mcp.url, prompt="The official task.", system_prompt="Stable generic controller.",
                    output_dir=out, phase_subagent=True, max_turns=20,
                    base_url=server.base_url, api_key="fixture-secret", prompt_cache_key="fixed",
                )
                requests = server.requests
                self.assertEqual(len(requests), 7)
                first, second = requests[1], requests[4]
                self.assertEqual(first["messages"][:2], second["messages"][:2])
                self.assertEqual(first["tools"], second["tools"])
                self.assertEqual(first["tools"], requests[0]["tools"][:-1])
                self.assertEqual(requests[0]["tools"][-1]["function"]["name"], "run_phase_subagent")
                self.assertEqual(first["prompt_cache_key"], "fixed-phase_worker")
                self.assertEqual(second["prompt_cache_key"], first["prompt_cache_key"])
                self.assertEqual(requests[0]["prompt_cache_key"], "fixed-coordinator")
                self.assertTrue(requests[0]["messages"][0]["content"].startswith(first["messages"][0]["content"]))
                self.assertNotIn(par.PHASE_COORDINATOR_ADDENDUM, first["messages"][0]["content"])
                self.assertNotIn("NOISY_PHASE_ONE_PIXEL_RETRY", json.dumps(second))
                self.assertNotIn("run_phase_subagent", json.dumps(first["tools"]))
                self.assertIn("Do NOT call return_home", first["messages"][2]["content"])
                self.assertEqual([c["arguments"] for c in mcp.calls if c["name"] == "observe"], [
                    {"cameras": ["head", "wrist_l", "wrist_r"], "calibration": True, "overlay_grid": True},
                    {"cameras": ["wrist_r"]},
                    {"cameras": ["head", "wrist_l", "wrist_r"], "calibration": True, "overlay_grid": True},
                    {"cameras": ["head"]},
                ])
                for request in (requests[3], requests[6]):
                    tool_index = max(i for i, m in enumerate(request["messages"]) if m["role"] == "tool")
                    self.assertGreater(_count_images([request["messages"][tool_index + 1]]), 0)
                transcript = json.loads((out / "transcript.json").read_text())
                receipts = [p["receipt"] for p in transcript["phases"]]
                self.assertEqual([r["worker_turns"] for r in receipts], [2, 2])
                self.assertEqual([(r["steps_before"], r["steps_after"]) for r in receipts], [(0, 30), (30, 60)])
                self.assertEqual([r["phase_index"] for r in receipts], [1, 2])
                self.assertTrue(all(r["worker_usage"]["cache_hit_pct"] == 80 for r in receipts))
                self.assertTrue(all(not r["episode_over"] for r in receipts))
                self.assertEqual(summary["completed_turns"], 7)
                self.assertEqual(summary["coordinator_turns"], 3)
                self.assertEqual(summary["worker_turns"], 4)
                self.assertEqual(summary["phases_executed"], 2)
                self.assertEqual(summary["usage"], {"prompt_tokens": 700, "cached_tokens": 560,
                    "completion_tokens": 70, "reasoning_tokens": 21, "total_tokens": 770, "cache_hit_pct": 80.0})
                self.assertEqual(json.loads((out / "api-summary.json").read_text()), summary)
                raw = [json.loads(s) for s in (out / "api-raw-qa.jsonl").read_text().splitlines()]
                self.assertEqual([r["call_id"] for r in raw], list(range(1, 8)))
                self.assertEqual([(r["agent_role"], r["phase_index"]) for r in raw], [
                    ("coordinator", 0), ("phase_worker", 1), ("phase_worker", 1), ("coordinator", 0),
                    ("phase_worker", 2), ("phase_worker", 2), ("coordinator", 0)])
                events = [json.loads(s) for s in (out / "api-events.jsonl").read_text().splitlines()]
                api_events = {e["turn"]: e for e in events if "turn" in e}
                for record in raw:
                    event = api_events[record["call_id"]]
                    self.assertEqual(record["schema"], "raw_api_qa.v1")
                    self.assertEqual((event["agent_role"], event["phase_index"]),
                                     (record["agent_role"], record["phase_index"]))
                    self.assertEqual(record["cache_hit_pct"], event["cache_hit_pct"])
                for path in out.iterdir():
                    self.assertNotIn("fixture-secret", path.read_text())
                    self.assertNotIn(mcp.png_b64, path.read_text())
        finally:
            server.close()
            mcp.close()

    def test_worker_episode_over_reaches_coordinator_and_blocks_later_actions(self) -> None:
        mcp = MockMCPServer()
        finish = self.tool_completion("execute_chunk", {"subgoal": "finish", "finish": True})
        finish["choices"][0]["message"]["tool_calls"].append({
            "id": "late", "type": "function", "function": {"name": "execute_chunk", "arguments": "{}"}})
        server = MockOpenAIServer([
            (200, self.tool_completion("run_phase_subagent", {"phase_goal": "Finish the episode"})),
            (200, finish),
        ])
        try:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td)
                summary = par.run_pure_api_episode(mcp_url=mcp.url, prompt="Finish.", output_dir=out,
                    phase_subagent=True, base_url=server.base_url, api_key="test-key")
                self.assertEqual(len(server.requests), 2)
                self.assertEqual([c["name"] for c in mcp.calls], ["observe", "execute_chunk"])
                self.assertEqual(summary["stopped_reason"], "episode_over")
                messages = json.loads((out / "messages.json").read_text())
                receipt = json.loads(next(m["content"] for m in messages if m["role"] == "tool"))
                self.assertTrue(receipt["episode_over"])
                self.assertEqual(receipt["stop_reason"], "episode_over")
                self.assertEqual(receipt["worker_turns"], 1)
                self.assertGreater(_count_images([messages[-1]]), 0)
        finally:
            server.close()
            mcp.close()

    def test_phase_missing_observe_and_recursion_refused(self) -> None:
        mcp = MockMCPServer(has_observe=False)
        server = MockOpenAIServer([
            (200, self.tool_completion("run_phase_subagent", {"phase_goal": "One stage"})),
            (200, self.tool_completion("run_phase_subagent", {"phase_goal": "Forbidden recursive phase"})),
            (200, self.completion()), (200, self.completion()),
        ])
        try:
            with tempfile.TemporaryDirectory() as td:
                summary = par.run_pure_api_episode(mcp_url=mcp.url, prompt="Task.", output_dir=Path(td),
                    phase_subagent=True, base_url=server.base_url, api_key="test-key")
                self.assertEqual(summary["phases_executed"], 1)
                self.assertFalse(mcp.calls)
                worker_retry = server.requests[2]
                self.assertIn("unavailable tool run_phase_subagent", json.dumps(worker_retry["messages"]))
                self.assertEqual([t["function"]["name"] for t in worker_retry["tools"]], ["execute_chunk"])
        finally:
            server.close()
            mcp.close()

    def test_phase_turn_limits_clamp_and_share_episode_budget(self) -> None:
        for requested, episode_limit, expected_worker in ((1, 20, 4), (1000, 100, 60), (28, 4, 3)):
            with self.subTest(requested=requested, episode_limit=episode_limit):
                mcp = MockMCPServer()
                server = MockOpenAIServer([
                    (200, self.tool_completion("run_phase_subagent", {"phase_goal": "One stage", "max_turns": requested})),
                    *[(200, self.tool_completion("execute_chunk", {"subgoal": "continue"}))
                      for _ in range(expected_worker)], (200, self.completion()),
                ])
                try:
                    with tempfile.TemporaryDirectory() as td:
                        summary = par.run_pure_api_episode(mcp_url=mcp.url, prompt="Task.", output_dir=Path(td),
                            phase_subagent=True, max_turns=episode_limit, max_wall_seconds=60,
                            base_url=server.base_url, api_key="test-key")
                        phase = json.loads((Path(td) / "transcript.json").read_text())["phases"][0]
                        self.assertEqual(phase["receipt"]["worker_turns"], expected_worker)
                        self.assertEqual(phase["receipt"]["stop_reason"], "max_turns")
                        self.assertLessEqual(len(server.requests), episode_limit)
                        self.assertEqual(summary["worker_turns"], expected_worker)
                        self.assertEqual(summary["completed_turns"], len(server.requests))
                finally:
                    server.close()
                    mcp.close()

    def test_phase_workers_prune_in_batches_without_mutating_other_prefixes(self) -> None:
        mcp = MockMCPServer()
        server = MockOpenAIServer([
            (200, self.tool_completion("run_phase_subagent", {"phase_goal": "Stage one"})),
            *[(200, self.tool_completion("execute_chunk", {"subgoal": "continue"})) for _ in range(5)],
            (200, self.completion()),
            (200, self.tool_completion("run_phase_subagent", {"phase_goal": "Stage two"})),
            (200, self.completion()), (200, self.completion()),
        ])
        try:
            with tempfile.TemporaryDirectory() as td:
                summary = par.run_pure_api_episode(mcp_url=mcp.url, prompt="Task.", output_dir=Path(td),
                    phase_subagent=True, max_images_in_context=2, image_prune_trigger=6,
                    base_url=server.base_url, api_key="test-key", upfront_images=[{
                        "label": "reference", "data": mcp.png_b64, "mime_type": "image/png"}])
                self.assertGreater(summary["images_pruned_total"], 0)
                self.assertEqual(server.requests[1]["messages"][:2], server.requests[8]["messages"][:2])
                # Before the watermark is crossed, the entire worker prefix is append-only.
                first = server.requests[1]["messages"]
                self.assertEqual(first, server.requests[2]["messages"][:len(first)])
                for request in server.requests:
                    self.assertLessEqual(_count_images(request["messages"]), 6)
        finally:
            server.close()
            mcp.close()

    def test_reasoning_effort_and_cache_key_400_fallback_across_roles(self) -> None:
        for rejection in (
                [(400, {"error": {"message": "Unknown parameter prompt_cache_key"}}),
                 (400, {"error": {"message": "reasoning_effort is not supported"}})],
                [(400, {"error": {"message": "Unsupported parameters: reasoning_effort, prompt_cache_key"}})]):
            mcp = MockMCPServer()
            server = MockOpenAIServer([
                *rejection,
                (200, self.tool_completion("run_phase_subagent", {"phase_goal": "One stage"})),
                (200, self.completion()), (200, self.completion()),
            ])
            try:
                with tempfile.TemporaryDirectory() as td:
                    out = Path(td)
                    summary = par.run_pure_api_episode(mcp_url=mcp.url, prompt="Task.", output_dir=out,
                        phase_subagent=True, reasoning_effort="high", max_retries=0,
                        base_url=server.base_url, api_key="test-key")
                    self.assertTrue(summary["prompt_cache_key_rejected"])
                    self.assertTrue(summary["reasoning_effort_rejected"])
                    self.assertEqual(summary["failed_turns"], 0)
                    for request in server.requests[len(rejection):]:
                        self.assertNotIn("prompt_cache_key", request)
                        self.assertNotIn("reasoning_effort", request)
                    raw = [json.loads(s) for s in (out / "api-raw-qa.jsonl").read_text().splitlines()]
                    self.assertEqual(len(raw), len(rejection) + 3)
                    self.assertEqual(raw[-2]["agent_role"], "phase_worker")
                    events = [json.loads(s) for s in (out / "api-events.jsonl").read_text().splitlines()]
                    rejected = [e for e in events if e.get("event") == "api_attempt"]
                    self.assertEqual(len(rejected), len(rejection))
                    self.assertTrue(all(e["agent_role"] == "coordinator" and e["phase_index"] == 0 for e in rejected))
            finally:
                server.close()
                mcp.close()

    def test_named_api_key_environment_and_no_protected_secret_reads(self) -> None:
        mcp = MockMCPServer()
        server = MockOpenAIServer([(200, self.completion())])
        try:
            with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"FIXTURE_GEMINI_KEY": "provider-test-key"}):
                summary = par.run_pure_api_episode(mcp_url=mcp.url, prompt="Task.", output_dir=Path(td),
                    base_url=server.base_url, api_key_env="FIXTURE_GEMINI_KEY")
                self.assertEqual(summary["failed_turns"], 0)
                self.assertEqual(server.auth_headers, ["Bearer provider-test-key"])
                for path in Path(td).iterdir():
                    self.assertNotIn("provider-test-key", path.read_text())
            with patch.dict(os.environ, {"OPENAI_BASE_URL": "", "OPENAI_API_KEY": "", "SPACETIMEAI_BASE_URL": "", "SPACETIMEAI_API_KEY": "", "SPACETIME_API_KEY": ""}), \
                    patch.object(Path, "read_text", side_effect=AssertionError("Must not read protected secrets")):
                with self.assertRaisesRegex(RuntimeError, "environment variables"):
                    par.load_spacetimeai_credentials(Path.home() / ".config/secrets.env")
        finally:
            server.close()
            mcp.close()

    def test_phase_wall_deadline_is_shared_and_prevents_late_robot_calls(self) -> None:
        mcp = MockMCPServer()
        server = MockOpenAIServer([
            (200, self.tool_completion("run_phase_subagent", {"phase_goal": "One stage"})),
            (200, self.tool_completion("execute_chunk", {"subgoal": "late"})),
        ])
        clock = [100.0]
        deadlines = []
        original = par._call_chat_completions
        def complete(**kwargs):
            deadlines.append(kwargs["deadline_monotonic"])
            result = original(**kwargs)
            if kwargs["payload"]["prompt_cache_key"].endswith("-phase_worker"):
                clock[0] += 11  # The worker response arrives after the shared deadline.
            return result
        try:
            with tempfile.TemporaryDirectory() as td, \
                    patch.object(par.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(par, "_call_chat_completions", side_effect=complete):
                out = Path(td)
                summary = par.run_pure_api_episode(mcp_url=mcp.url, prompt="Task.", output_dir=out,
                    phase_subagent=True, max_wall_seconds=10,
                    base_url=server.base_url, api_key="test-key")
                self.assertEqual(deadlines, [110.0, 110.0])
                self.assertEqual([c["name"] for c in mcp.calls], ["observe"])
                self.assertEqual(len(server.requests), 2)
                self.assertEqual(summary["stopped_reason"], "max_wall_seconds")
                receipt = json.loads((out / "transcript.json").read_text())["phases"][0]["receipt"]
                self.assertEqual(receipt["stop_reason"], "max_wall_seconds")
        finally:
            server.close()
            mcp.close()

    def test_pruning_backwards_compatibility_and_watermarks(self) -> None:
        def image(i):
            return {"role": "user", "content": [{"type": "text", "text": f"camera {i}"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{i}"}}]}

        original = [{"role": "system", "content": "stable"}] + [image(i) for i in range(5)]
        for limit in (-1, 0, 2, 5):
            messages = copy.deepcopy(original)
            kept, pruned = par.prune_images_in_messages(messages, limit)
            self.assertEqual((kept, pruned), (5, 0) if limit < 0 else (min(5, limit), max(0, 5-limit)))
            self.assertEqual(messages[0], original[0])
            self.assertEqual(par.prune_images_in_messages(messages, limit), (kept, 0))
            if pruned:
                self.assertEqual(messages[1]["content"][1]["text"],
                                 f"[image omitted: outside last-{limit} image sliding window (camera 0)]")

        messages = copy.deepcopy(original)
        before = json.dumps(messages).encode()
        self.assertEqual(par.prune_images_in_messages(messages, 2, prune_trigger=5), (5, 0))
        self.assertEqual(json.dumps(messages).encode(), before)
        messages += [image(5), image(6)]  # Parallel tools can overshoot by several images.
        self.assertEqual(par.prune_images_in_messages(messages, 2, prune_trigger=5), (2, 5))
        placeholders = [m["content"][1]["text"] for m in messages[1:6]]
        self.assertEqual(len(set(placeholders)), 1)
        archived = copy.deepcopy(messages)
        for i in range(7, 10):
            messages.append(image(i))
            self.assertEqual(par.prune_images_in_messages(messages, 2, prune_trigger=5)[1], 0)
            self.assertEqual(messages[:len(archived)], archived)
        messages.append(image(10))
        self.assertEqual(par.prune_images_in_messages(messages, 2, prune_trigger=5), (2, 4))
        self.assertEqual(messages[:len(archived)-2], archived[:-2])
        self.assertEqual(par.resolve_image_policy(None, None), (6, 18))
        self.assertEqual(par.resolve_image_policy(2, None), (2, 2))
        with self.assertRaises(ValueError):
            par.prune_images_in_messages([], 5, prune_trigger=4)
        with self.assertRaises(ValueError):
            par.resolve_image_policy(None, 4)
        self.assertEqual(par.prune_images_in_messages(original, -1, prune_trigger=-2), (5, 0))

    def test_40_turn_multimodal_prefix_immutability_and_cache_efficiency(self) -> None:
        mcp = MockMCPServer()
        script = [(200, self.completion(tool=True, reasoning=True)) for _ in range(39)]
        script.append((200, self.completion()))
        summaries = []
        try:
            for policy in ({"max_images_in_context": 6}, {"max_images_in_context": 8, "image_prune_trigger": 96}):
                server = MockOpenAIServer(script, simulate_prefix_cache=True)
                try:
                    with tempfile.TemporaryDirectory() as td:
                        summary = par.run_pure_api_episode(
                            mcp_url=mcp.url, prompt="Manipulate using live RGB. " * 350,
                            output_dir=Path(td), max_turns=40, max_wall_seconds=60,
                            base_url=server.base_url, api_key="test-key", **policy,
                        )
                        summaries.append(summary)
                        requests = server.requests
                        self.assertEqual(len(requests), 40)
                        if policy.get("image_prune_trigger") == 96:
                            self.assertEqual(summary["prefix_mutation_turns"], 0)
                            self.assertEqual(_count_images(requests[-1]["messages"]), 78)
                            self.assertEqual(len({r["prompt_cache_key"] for r in requests}), 1)
                            self.assertEqual([t["function"]["name"] for t in requests[0]["tools"]],
                                             ["execute_chunk", "observe"])
                            for prev, current in zip(requests, requests[1:]):
                                n = len(prev["messages"])
                                self.assertEqual(json.dumps(prev["messages"], sort_keys=True).encode(),
                                                 json.dumps(current["messages"][:n], sort_keys=True).encode())
                                self.assertEqual(current["tools"], prev["tools"])
                            assistant = requests[1]["messages"][2]
                            self.assertEqual(assistant["reasoning_content"], "  Inspect current RGB.\n")
                            self.assertEqual(assistant["tool_calls"][0]["function"]["arguments"], '{ "cameras": [] }')
                            raw = [json.loads(s) for s in (Path(td)/"api-raw-qa.jsonl").read_text().splitlines()]
                            events = [json.loads(s) for s in (Path(td)/"api-events.jsonl").read_text().splitlines()]
                            self.assertEqual(len(raw), 40)
                            for record, event in zip(raw, events):
                                self.assertEqual(record["schema"], "raw_api_qa.v1")
                                self.assertEqual(record["cache_hit_pct"], event["cache_hit_pct"])
                                self.assertEqual(record["episode_cache_hit_pct"], event["episode_cache_hit_pct"])
                                self.assertTrue(record["request"]["stream"])
                                self.assertNotIn(mcp.png_b64, json.dumps(record))
                            self.assertEqual(events[-1]["episode_cache_hit_pct"], summary["cache_hit_pct"])
                            self.assertEqual(events[0]["messages_in_request"], 2)
                finally:
                    server.close()
        finally:
            mcp.close()
        self.assertLess(summaries[0]["cache_hit_pct"], 55)
        self.assertGreaterEqual(summaries[1]["cache_hit_pct"], 88)
        self.assertGreater(summaries[1]["cache_hit_pct"] - summaries[0]["cache_hit_pct"], 35)

    def test_batch_pruning_mutates_few_turns_in_long_episode(self) -> None:
        messages = []
        keep, trigger = par.resolve_image_policy(8, 96)
        mutated = 0
        for turn in range(200):
            previous = json.dumps(messages).encode()
            n = len(messages)
            messages.append({"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"camera-{camera}-turn-{turn}"}}
                for camera in range(2)
            ]})
            kept, pruned = par.prune_images_in_messages(messages, keep, prune_trigger=trigger)
            self.assertLessEqual(kept, trigger)
            if pruned:
                mutated += 1
                self.assertEqual(kept, keep)
            else:
                self.assertEqual(previous, json.dumps(messages[:n]).encode())
        self.assertEqual(mutated, 4)
        self.assertGreaterEqual(100 * (200-mutated) / 200, 95)

    def test_cache_key_fallback_and_attempt_logging(self) -> None:
        mcp = MockMCPServer()
        secret = "test-secret"
        rejected = {"error": {"message": f"Unknown parameter: prompt_cache_key ({secret})"}}
        server = MockOpenAIServer([(400, rejected), (200, self.completion(tool=True)),
                                  (200, self.completion())])
        try:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td)
                summary = par.run_pure_api_episode(
                    mcp_url=mcp.url, prompt="Observe.", output_dir=out,
                    base_url=server.base_url, api_key=secret, max_retries=0,
                    prompt_cache_key="episode-fixed",
                )
                self.assertEqual(summary["failed_turns"], 0)
                self.assertTrue(summary["prompt_cache_key_rejected"])
                self.assertEqual(server.requests[0]["prompt_cache_key"], "episode-fixed")
                self.assertNotIn("prompt_cache_key", server.requests[1])
                self.assertNotIn("prompt_cache_key", server.requests[2])
                first = dict(server.requests[0])
                first.pop("prompt_cache_key")
                self.assertEqual(first, server.requests[1])
                raw = [json.loads(s) for s in (out/"api-raw-qa.jsonl").read_text().splitlines()]
                self.assertEqual([r["http_status"] for r in raw], [400, 200, 200])
                self.assertEqual([r["call_id"] for r in raw], [1, 1, 2])
                self.assertEqual(raw[0]["response"]["error"]["message"],
                                 "Unknown parameter: prompt_cache_key ([REDACTED])")
                for path in out.iterdir():
                    self.assertNotIn(secret, path.read_text())
                    self.assertNotIn("Authorization", path.read_text())
        finally:
            server.close()
            mcp.close()

    def test_cache_key_opt_out_and_unrelated_400_does_not_fallback(self) -> None:
        mcp = MockMCPServer()
        try:
            for enabled, script in (
                (False, [(200, self.completion())]),
                (True, [(400, {"error": {"message": "Invalid image format"}})]),
                (True, [(400, {"error": {"message": "prompt_cache_key must be a string"}})]),
            ):
                server = MockOpenAIServer(script)
                try:
                    with tempfile.TemporaryDirectory() as td:
                        summary = par.run_pure_api_episode(
                            mcp_url=mcp.url, prompt="Observe.", output_dir=Path(td),
                            base_url=server.base_url, api_key="test-key", use_prompt_cache_key=enabled,
                        )
                        self.assertEqual(len(server.requests), 1)
                        self.assertEqual("prompt_cache_key" in server.requests[0], enabled)
                        self.assertEqual(summary["failed_turns"], int(enabled))
                        self.assertFalse(summary["prompt_cache_key_rejected"])
                        self.assertEqual(summary["cache_hit_pct"], 0.0)
                finally:
                    server.close()
        finally:
            mcp.close()

    def test_tool_schema_canonicalization_and_sse_reasoning(self) -> None:
        tool = {"name": "observe", "inputSchema": {"properties": {"z": {}, "a": {}},
                "required": ["z", "a"], "type": "object"}}
        reordered = {"inputSchema": {"type": "object", "required": ["z", "a"],
                     "properties": {"a": {}, "z": {}}}, "name": "observe"}
        self.assertEqual(json.dumps(par.mcp_tool_to_openai(tool)), json.dumps(par.mcp_tool_to_openai(reordered)))
        self.assertEqual(par.mcp_tool_to_openai(tool)["function"]["parameters"]["required"], ["z", "a"])
        chunks = [
            {"id": "sse", "choices": [{"delta": {"reasoning_content": "  Think"}}]},
            {"choices": [{"delta": {"reasoning_content": " carefully.\n", "tool_calls": [
                {"index": 0, "id": "tc", "function": {"name": "observe", "arguments": "{"}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]},
                          "finish_reason": "tool_calls"}],
             "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80}}},
        ]
        parsed = par._parse_sse_chat_completion(
            [("data: " + json.dumps(c) + "\n").encode() for c in chunks] + [b"data: [DONE]\n"])
        message = parsed["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "  Think carefully.\n")
        self.assertIsNone(message["content"])
        self.assertEqual(message["tool_calls"][0]["function"]["arguments"], "{}")
        self.assertEqual(parsed["_stream_chunks"], chunks)

    def test_wire_ordering_retries_and_cache_key_stability(self) -> None:
        def response(body):
            result = io.BytesIO(body)
            result.status = 200
            result.headers = {"Content-Type": "application/json"}
            return result

        attempts = []
        def record(**attempt):
            attempts.append(copy.deepcopy(attempt))

        payload = {"model": "gpt-6.2-astra", "prompt_cache_key": "fixed",
                   "messages": [{"role": "user", "content": "stable"}], "tools": []}
        with patch.object(par.urllib.request, "urlopen", side_effect=[
            response(b"invalid json"), response(json.dumps(self.completion()).encode()),
        ]) as post, patch.object(par.time, "sleep") as sleep:
            _, status, retries = par._call_chat_completions(
                base_url="http://fixture/v1", api_key="test-key", payload=payload,
                timeout=5, max_retries=1, on_attempt=record,
            )
        self.assertEqual((status, retries), (200, 1))
        self.assertEqual(post.call_args_list[0].args[0].data, post.call_args_list[1].args[0].data)
        wire = post.call_args_list[1].args[0].data
        self.assertEqual(wire, json.dumps(json.loads(wire), ensure_ascii=False, sort_keys=True).encode())
        self.assertEqual([a["request"]["prompt_cache_key"] for a in attempts], ["fixed", "fixed"])
        self.assertIsNotNone(attempts[0]["error"])
        self.assertIsNone(attempts[1]["error"])
        sleep.assert_called_once_with(2.0)
        self.assertNotIn("stream", payload)  # Caller history/parameters were not rewritten.

    def test_cache_hit_percentage_is_token_weighted(self) -> None:
        self.assertEqual(par.cache_hit_pct(0, 0), 0.0)
        self.assertEqual(par.cache_hit_pct(240, 550), 43.64)
        self.assertEqual(par.parse_usage({"prompt_tokens": 9, "cached_tokens": 6})["cached_tokens"], 6)

    def test_credentials_loader_env_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_file = Path(td) / ".env.test"
            env_file.write_text(
                '# comment\nexport SPACETIMEAI_BASE_URL="https://example.test/v1/"\n'
                "export SPACETIMEAI_API_KEY='sk-secret-value-123'\n",
                encoding="utf-8",
            )
            old_b = os.environ.pop("SPACETIMEAI_BASE_URL", None)
            old_k = os.environ.pop("SPACETIMEAI_API_KEY", None)
            try:
                base, key = par.load_spacetimeai_credentials(env_file=env_file)
                self.assertEqual(base, "https://example.test/v1")
                self.assertEqual(key, "sk-secret-value-123")

                os.environ["SPACETIMEAI_BASE_URL"] = "https://override.test/v1"
                os.environ["SPACETIMEAI_API_KEY"] = "sk-override-999"
                base2, key2 = par.load_spacetimeai_credentials(env_file=env_file)
                self.assertEqual(base2, "https://override.test/v1")
                self.assertEqual(key2, "sk-override-999")
            finally:
                if old_b is not None:
                    os.environ["SPACETIMEAI_BASE_URL"] = old_b
                else:
                    os.environ.pop("SPACETIMEAI_BASE_URL", None)
                if old_k is not None:
                    os.environ["SPACETIMEAI_API_KEY"] = old_k
                else:
                    os.environ.pop("SPACETIMEAI_API_KEY", None)

    def test_mcp_client_json_and_sse(self) -> None:
        for sse in (False, True):
            mcp_srv = MockMCPServer(sse_mode=sse)
            try:
                client = par.StreamableHTTPMCPClient(mcp_srv.url)
                init_res = client.initialize()
                self.assertEqual(init_res["serverInfo"]["name"], "mock-ari")
                self.assertEqual(client.session_id, "test-session-abc123")

                tools = client.list_tools()
                self.assertEqual([t["name"] for t in tools], ["observe", "execute_chunk"])
                oai_tools = [par.mcp_tool_to_openai(t) for t in tools]
                self.assertEqual(oai_tools[0]["type"], "function")
                self.assertEqual(oai_tools[0]["function"]["name"], "observe")

                call_res = client.call_tool("observe", {"cameras": ["agentview", "wrist"]})
                text, imgs, ep_over = par.extract_tool_result_parts("observe", call_res)
                self.assertFalse(ep_over)
                self.assertEqual(len(imgs), 2)
                self.assertIn("CURRENT agentview", imgs[0]["label"])
                self.assertIn("2 image(s) attached", text)

                # Verify session ID was propagated after initialize
                self.assertEqual(mcp_srv.received_methods[0], "initialize")
                self.assertIn("notifications/initialized", mcp_srv.received_methods)
                self.assertEqual(mcp_srv.received_session_ids[-1], "test-session-abc123")
                client.close()
            finally:
                mcp_srv.close()

    def test_multimodal_parallel_tools_sliding_window_and_tokens(self) -> None:
        mcp_srv = MockMCPServer()
        secret_key = "sk-never-log-this-key-xyz"
        script = [
            # Turn 1: transient 429 then success with 2 parallel tool calls (4 images returned!)
            (429, {"error": {"message": f"rate limited for {secret_key}"}}),
            (
                200,
                {
                    "model": "gpt-5.6-sol",
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 25,
                        "total_tokens": 125,
                        "prompt_tokens_details": {"cached_tokens": 40},
                        "completion_tokens_details": {"reasoning_tokens": 10},
                    },
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "observe", "arguments": "{}"},
                                    },
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {"name": "execute_chunk", "arguments": '{"subgoal":"approach"}'},
                                    },
                                ],
                            },
                        }
                    ],
                },
            ),
            # Turn 2: one more tool call returning 2 images (total 6 attached; window=2 -> pruned to 2!)
            (
                200,
                {
                    "model": "gpt-5.6-sol",
                    "usage": {
                        "prompt_tokens": 200,
                        "completion_tokens": 30,
                        "total_tokens": 230,
                        "prompt_tokens_details": {"cached_tokens": 80},
                        "completion_tokens_details": {"reasoning_tokens": 5},
                    },
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "Grasping now.",
                                "tool_calls": [
                                    {
                                        "id": "call_3",
                                        "type": "function",
                                        "function": {"name": "execute_chunk", "arguments": '{"subgoal":"grasp"}'},
                                    }
                                ],
                            },
                        }
                    ],
                },
            ),
            # Turn 3: final assistant stop
            (
                200,
                {
                    "model": "gpt-5.6-sol",
                    "usage": {
                        "prompt_tokens": 250,
                        "completion_tokens": 15,
                        "total_tokens": 265,
                        "prompt_tokens_details": {"cached_tokens": 120},
                    },
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Task completed cleanly."},
                        }
                    ],
                },
            ),
        ]
        oai_srv = MockOpenAIServer(script)
        try:
            with tempfile.TemporaryDirectory() as td:
                out = Path(td)
                summary = par.run_pure_api_episode(
                    mcp_url=mcp_srv.url,
                    prompt="Pick up the bowl.",
                    output_dir=out,
                    model="gpt-5.6-sol",
                    reasoning_effort="medium",
                    max_turns=10,
                    max_wall_seconds=60.0,
                    max_images_in_context=2,
                    max_retries=2,
                    base_url=oai_srv.base_url,
                    api_key=secret_key,
                )

                self.assertEqual(summary["harness"], "pure_openai_chat_completions")
                self.assertEqual(summary["completed_turns"], 3)
                self.assertEqual(summary["failed_turns"], 0)
                self.assertEqual(summary["input_tokens"], 550)
                self.assertEqual(summary["cached_input_tokens"], 240)
                self.assertEqual(summary["cache_hit_pct"], 43.64)
                self.assertEqual(summary["output_tokens"], 70)
                self.assertEqual(summary["reasoning_tokens"], 15)
                self.assertEqual(summary["total_tokens"], 620)
                self.assertEqual(summary["total_tool_calls"], 3)
                self.assertEqual(summary["images_attached_total"], 6)
                self.assertEqual(summary["images_pruned_total"], 4)
                self.assertEqual(summary["stopped_reason"], "assistant_stop")
                self.assertEqual(summary["final_assistant_text"], "Task completed cleanly.")

                # Verify parallel tool_calls message ordering on Turn 2 request (index 2 due to 429 retry)
                turn2_msgs = oai_srv.requests[2]["messages"]
                roles = [m["role"] for m in turn2_msgs]
                # system, user, assistant(2 calls), tool, tool, user(images)
                self.assertEqual(roles, ["system", "user", "assistant", "tool", "tool", "user"])
                # Verify sliding window capped images at <= 2 on every outgoing request!
                for req in oai_srv.requests:
                    self.assertLessEqual(_count_images(req["messages"]), 2)
                # Verify full text/tool history is preserved on Turn 3
                turn3_msgs = oai_srv.requests[3]["messages"]
                self.assertEqual([m["role"] for m in turn3_msgs], ["system", "user", "assistant", "tool", "tool", "user", "assistant", "tool", "user"])
                self.assertEqual(_count_images(turn3_msgs), 2)

                # Verify secret key NEVER appears in any output file
                for fpath in (out / "api-events.jsonl", out / "api-summary.json", out / "agent-final.txt"):
                    self.assertTrue(fpath.is_file())
                    raw_txt = fpath.read_text(encoding="utf-8")
                    self.assertNotIn(secret_key, raw_txt)
                    self.assertNotIn(mcp_srv.png_b64, raw_txt)
        finally:
            mcp_srv.close()
            oai_srv.close()

    def test_episode_over_and_wall_time_cutoff(self) -> None:
        # 1) episode_over early stop
        mcp_srv = MockMCPServer()
        oai_srv = MockOpenAIServer(
            [
                (
                    200,
                    {
                        "model": "gpt-5.6-sol",
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_done",
                                            "type": "function",
                                            "function": {"name": "execute_chunk", "arguments": '{"subgoal":"place","finish":true}'},
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            ]
        )
        try:
            with tempfile.TemporaryDirectory() as td:
                summary = par.run_pure_api_episode(
                    mcp_url=mcp_srv.url,
                    prompt="Finish quickly.",
                    output_dir=Path(td),
                    max_turns=10,
                    max_wall_seconds=30.0,
                    base_url=oai_srv.base_url,
                    api_key="sk-dummy",
                )
                self.assertEqual(summary["stopped_reason"], "episode_over")
                self.assertEqual(summary["completed_turns"], 1)
        finally:
            mcp_srv.close()
            oai_srv.close()

        # 2) max_wall_seconds cutoff
        mcp_srv2 = MockMCPServer()
        oai_srv2 = MockOpenAIServer(
            [
                (
                    200,
                    {
                        "model": "gpt-5.6-sol",
                        "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_loop",
                                            "type": "function",
                                            "function": {"name": "observe", "arguments": "{}"},
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            ],
            delay_s=0.4,
        )
        try:
            with tempfile.TemporaryDirectory() as td:
                summary2 = par.run_pure_api_episode(
                    mcp_url=mcp_srv2.url,
                    prompt="Loop until timeout.",
                    output_dir=Path(td),
                    max_turns=20,
                    max_wall_seconds=2.5,
                    base_url=oai_srv2.base_url,
                    api_key="sk-dummy",
                )
                self.assertEqual(summary2["stopped_reason"], "max_wall_seconds")
                self.assertLess(summary2["wall_seconds"], 5.0)
        finally:
            mcp_srv2.close()
            oai_srv2.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
