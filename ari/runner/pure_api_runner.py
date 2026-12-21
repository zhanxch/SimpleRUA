#!/usr/bin/env python3
"""Minimal, zero-harness OpenAI Chat Completions + Streamable HTTP MCP runner.

Connects directly to any Streamable HTTP MCP server (JSON-RPC 2.0 over HTTP POST),
lists available MCP tools, exposes them as OpenAI Chat Completions function tools,
and runs a transparent closed-loop multimodal tool-calling loop with zero external
CLI harness, zero shell tools, and complete per-turn telemetry.

Security:
  - Reads credentials from the selected environment variable (SpaceTimeAI by default),
    with an optional legacy .env fallback. Never opens the protected lab secrets file.
  - Never prints, logs, or writes the API key anywhere.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import uuid


def _sanitize_payload_for_log(obj: Any, *, include_image_b64: bool = False) -> Any:
    """Deep-copy JSON-like data while compacting inline base64 images unless requested."""
    if isinstance(obj, dict):
        return {k: _sanitize_payload_for_log(v, include_image_b64=include_image_b64) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_payload_for_log(v, include_image_b64=include_image_b64) for v in obj]
    if isinstance(obj, str) and not include_image_b64 and obj.startswith("data:image/") and ";base64," in obj:
        header, b64_part = obj.split(";base64,", 1)
        mime = header[len("data:"):]
        sha = hashlib.sha256(b64_part.encode("ascii", errors="ignore")).hexdigest()[:16]
        return f"<omitted_b64:mime={mime},b64_chars={len(b64_part)},sha256={sha}>"
    return obj


DEFAULT_ENV_FILE = Path(os.environ.get("RUI_ENV_FILE", ".env"))
DEFAULT_MODEL = "gpt-6.3-astra"
USER_AGENT = "RUI-ARI/1.2.7"
HARNESS_NAME = "pure_openai_chat_completions"
DEFAULT_KEEP_RECENT_IMAGES = 6
DEFAULT_IMAGE_PRUNE_TRIGGER = 18

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous robot manipulation controller interacting with a robot environment "
    "strictly through the provided MCP tools. Inspect returned RGB images carefully, ground every "
    "target in current observations, execute short closed-loop action chunks, verify grasp/placement "
    "outcomes from live feedback, and stop once the task succeeds or episode_over is true."
)

PHASE_COORDINATOR_ADDENDUM = (
    "PHASE COORDINATION: You may inspect the initial scene with observe. For multi-stage or "
    "multi-object tasks, call run_phase_subagent with one self-contained physical phase_goal and "
    "brief factual handoff_notes. Each worker starts with fresh live observations and no previous "
    "worker history. Inspect the returned post-phase observation to verify each milestone before "
    "starting the next sequential phase. Handle short tasks or final return_home directly or via "
    "a phase worker. All workers share your episode turn and wall-time budgets."
)
PHASE_WORKER_INSTRUCTIONS = (
    "You are a phase worker. Execute ONLY the phase_goal below using the MCP robot tools. "
    "Ground coordinates in the fresh live snapshot; handoff notes are factual context, not current "
    "pixel measurements. Verify the physical outcome visually before finishing. Do NOT call "
    "return_home unless phase_goal explicitly asks to return home or finish the episode. "
    "Stop on episode_over. Once the goal succeeds or you cannot progress further, reply with a "
    "concise factual status summary, including verification evidence and any unresolved issue."
)
PHASE_SUBAGENT_TOOL = {
    "name": "run_phase_subagent",
    "description": "Execute and visually verify one self-contained physical subgoal in a fresh sequential worker.",
    "inputSchema": {
        "type": "object",
        "properties": {
            "phase_goal": {"type": "string", "minLength": 1},
            "handoff_notes": {"type": "string", "default": ""},
            "max_turns": {"type": "integer", "default": 28,
                          "description": "Worker turn budget, clamped to [4, 60] and the remaining episode budget."},
            "verify_cameras": {"type": "array", "items": {"type": "string"}, "default": ["head"]},
        },
        "required": ["phase_goal"],
        "additionalProperties": False,
    },
}


DEFAULT_SPACETIMEAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"


def load_spacetimeai_credentials(
    env_file: Path | str | None = None,
    *,
    default_base_url: str | None = None,
) -> tuple[str, str]:
    """Load (base_url, api_key) from env vars, falling back to env_file (supports OPENAI_* and SPACETIMEAI_*)."""
    base_url = (
        os.environ.get("OPENAI_BASE_URL", "").strip()
        or os.environ.get("SPACETIMEAI_BASE_URL", "").strip()
    )
    api_key = (
        os.environ.get("OPENAI_API_KEY", "").strip()
        or os.environ.get("SPACETIMEAI_API_KEY", "").strip()
        or os.environ.get("SPACETIME_API_KEY", "").strip()
    )

    if not base_url or not api_key:
        candidate = Path(
            env_file
            or os.environ.get("RUI_ENV_FILE", "")
            or os.environ.get("SPACETIMEAI_ENV_FILE", "")
            or DEFAULT_ENV_FILE
        )
        protected_paths = {
            (Path.home() / ".config/secrets.env").expanduser().resolve(),
            (Path.home() / ".config/lab-secrets.env").expanduser().resolve(),
        }
        extra_protected = os.environ.get("RUI_PROTECTED_ENV_FILE", "").strip()
        if extra_protected:
            protected_paths.add(Path(extra_protected).expanduser().resolve())
        if candidate.expanduser().resolve() in protected_paths:
            raise RuntimeError("Load credentials into environment variables before starting the runner.")
        if candidate.is_file():
            for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                if "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k in ("OPENAI_BASE_URL", "SPACETIMEAI_BASE_URL") and not base_url:
                    base_url = v
                elif k in ("OPENAI_API_KEY", "SPACETIMEAI_API_KEY", "SPACETIME_API_KEY") and not api_key:
                    api_key = v

    if not base_url:
        base_url = (default_base_url or "").strip()
    if not base_url:
        raise RuntimeError("Missing OPENAI_BASE_URL / SPACETIMEAI_BASE_URL (not set in environment or env file).")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY / SPACETIMEAI_API_KEY (not set in environment or env file).")
    return base_url.rstrip("/"), api_key


def _redact_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


class StreamableHTTPMCPClient:
    """Zero-dependency Streamable HTTP MCP JSON-RPC 2.0 client."""

    def __init__(self, url: str, *, timeout: float = 120.0) -> None:
        self.url = url
        self.timeout = timeout
        self.session_id: str | None = None
        self._req_id = 0
        self.server_info: dict[str, Any] = {}
        self.instructions: str = ""

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _post_jsonrpc(self, payload: dict[str, Any], *, expect_response: bool = True, timeout: float | None = None) -> dict[str, Any] | None:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": USER_AGENT,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        eff_timeout = self.timeout if timeout is None else max(1.0, float(timeout))
        with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
            if sid:
                self.session_id = sid.strip()
            status = getattr(resp, "status", 200)
            raw = resp.read()
            if not expect_response or status == 202 or not raw.strip():
                return None

            content_type = (resp.headers.get("Content-Type") or "").lower()
            text = raw.decode("utf-8", errors="replace")
            if "text/event-stream" in content_type:
                # Parse last JSON-RPC data payload in SSE stream
                last_obj: dict[str, Any] | None = None
                for line in text.splitlines():
                    if line.startswith("data:"):
                        chunk = line[5:].strip()
                        if chunk:
                            try:
                                last_obj = json.loads(chunk)
                            except json.JSONDecodeError:
                                continue
                if last_obj is None:
                    raise RuntimeError(f"Empty SSE response from MCP server: {text[:300]}")
                return last_obj
            return json.loads(text)

    def initialize(self, *, timeout: float | None = None) -> dict[str, Any]:
        resp = self._post_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "ari-pure-api", "version": "1.0.0"},
                },
            },
            expect_response=True,
            timeout=timeout,
        )
        if not resp or "error" in resp:
            raise RuntimeError(f"MCP initialize failed: {resp}")
        result = resp.get("result") or {}
        self.server_info = result.get("serverInfo") or {}
        self.instructions = str(result.get("instructions") or "")
        # Send notifications/initialized (best-effort; ignore non-fatal errors)
        try:
            self._post_jsonrpc(
                {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                expect_response=False,
                timeout=min(10.0, timeout or self.timeout),
            )
        except Exception:
            pass
        return result

    def list_tools(self, *, timeout: float | None = None) -> list[dict[str, Any]]:
        resp = self._post_jsonrpc(
            {"jsonrpc": "2.0", "id": self._next_id(), "method": "tools/list", "params": {}},
            expect_response=True,
            timeout=timeout,
        )
        if not resp or "error" in resp:
            raise RuntimeError(f"MCP tools/list failed: {resp}")
        return list((resp.get("result") or {}).get("tools") or [])

    def call_tool(self, name: str, arguments: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        resp = self._post_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
            expect_response=True,
            timeout=timeout,
        )
        if not resp:
            raise RuntimeError(f"Empty response from MCP tools/call({name})")
        if "error" in resp:
            err = resp["error"]
            return {
                "content": [{"type": "text", "text": f"MCP_RPC_ERROR: {err}"}],
                "isError": True,
            }
        return dict(resp.get("result") or {})

    def close(self) -> None:
        if not self.session_id:
            return
        try:
            req = urllib.request.Request(
                self.url,
                headers={"Mcp-Session-Id": self.session_id, "User-Agent": USER_AGENT},
                method="DELETE",
            )
            with urllib.request.urlopen(req, timeout=5.0):
                pass
        except Exception:
            pass


def mcp_tool_to_openai(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert one MCP tool definition to an OpenAI Chat Completions tool schema."""
    schema = tool.get("inputSchema")
    if not isinstance(schema, dict):
        schema = {"type": "object", "properties": {}}
    if "type" not in schema:
        schema = {"type": "object", **schema}
    converted = {
        "type": "function",
        "function": {
            "name": str(tool["name"]),
            "description": str(tool.get("description") or ""),
            "parameters": schema,
        },
    }
    # Freeze nested schema key order without changing semantically ordered arrays.
    return json.loads(json.dumps(converted, ensure_ascii=False, sort_keys=True))


def extract_tool_result_parts(tool_name: str, result: dict[str, Any]) -> tuple[str, list[dict[str, str]], bool]:
    """Split an MCP tool result into (tool_text, images, episode_over).

    Each item in `images` has keys: `label`, `mime_type`, `data` (base64).
    """
    content = result.get("content") or []
    text_parts: list[str] = []
    images: list[dict[str, str]] = []
    episode_over = False
    last_label = ""

    for item in content:
        if not isinstance(item, dict):
            text_parts.append(str(item))
            continue
        itype = item.get("type")
        if itype == "text":
            txt = str(item.get("text") or "")
            text_parts.append(txt)
            # Track concise image captions like "CURRENT agentview..., step 12" or "HISTORICAL_REFERENCE ..."
            stripped = txt.strip()
            if stripped and not stripped.startswith("{") and len(stripped) <= 200:
                last_label = stripped
            if stripped.startswith("{"):
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        for obs_key in ("observation", "current_observation", "ari_receipt", "execution"):
                            obs = parsed.get(obs_key)
                            if isinstance(obs, dict) and obs.get("episode_over") is True:
                                episode_over = True
                        if parsed.get("episode_over") is True:
                            episode_over = True
                except Exception:
                    pass
        elif itype == "image":
            b64_data = str(item.get("data") or "")
            mime = str(item.get("mimeType") or "image/png")
            if b64_data:
                label = last_label or f"{tool_name} image #{len(images) + 1}"
                images.append({"label": label, "mime_type": mime, "data": b64_data})
                last_label = ""
        else:
            text_parts.append(json.dumps(item, ensure_ascii=False))

    if images:
        labels = ", ".join(img["label"] for img in images)
        text_parts.append(f"[{len(images)} image(s) attached in following user message: {labels}]")

    tool_text = "\n".join(p for p in text_parts if p) or "{}"
    return tool_text, images, episode_over


def prune_images_in_messages(
    messages: list[dict[str, Any]], max_images: int, *, prune_trigger: int | None = None,
) -> tuple[int, int]:
    """Keep only the most recent `max_images` image_url blocks across `messages` (in-place).

    Replaces older image_url blocks with compact text placeholders while preserving ALL
    text, JSON observations, tool calls, and tool responses.

    Returns (images_kept, images_pruned_this_call).

    With `prune_trigger`, leave history untouched until the image count exceeds
    that high watermark, then prune once down to `max_images` (the low watermark).
    Omitting it retains the legacy strict cap and placeholder format; negative
    `max_images` still disables pruning.
    """
    trigger = max_images if prune_trigger is None else prune_trigger
    if max_images >= 0 and trigger < max_images:
        raise ValueError("prune_trigger must be >= max_images")
    positions: list[tuple[int, int, str]] = []
    for m_idx, msg in enumerate(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        prev_text = ""
        for b_idx, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                prev_text = str(block.get("text") or "").strip()
            elif btype == "image_url":
                positions.append((m_idx, b_idx, prev_text))
                prev_text = ""

    total = len(positions)
    if max_images < 0:
        return total, 0
    if total <= trigger:
        return total, 0

    to_prune = total - max_images
    for m_idx, b_idx, label in positions[:to_prune]:
        desc = f" ({label[:120]})" if label else ""
        messages[m_idx]["content"][b_idx] = {
            "type": "text",
            "text": (
                "[image omitted: archived by image retention policy]"
                if trigger > max_images
                else f"[image omitted: outside last-{max_images} image sliding window{desc}]"
            ),
        }
    return max_images, to_prune


def resolve_image_policy(max_images: int | None, prune_trigger: int | None) -> tuple[int, int]:
    """Use batch defaults; an explicit old-style cap keeps its strict semantics."""
    keep = DEFAULT_KEEP_RECENT_IMAGES if max_images is None else max_images
    trigger = (
        DEFAULT_IMAGE_PRUNE_TRIGGER if max_images is None else keep
    ) if prune_trigger is None else prune_trigger
    if keep >= 0 and trigger < keep:
        raise ValueError("image_prune_trigger must be >= max_images_in_context")
    return keep, trigger


def cache_hit_pct(cached_tokens: int, prompt_tokens: int) -> float:
    """Token-weighted percentage, with zero for empty/missing usage."""
    return round(100.0 * cached_tokens / prompt_tokens, 2) if prompt_tokens > 0 else 0.0


def parse_usage(usage: dict[str, Any] | None) -> dict[str, int]:
    """Normalize OpenAI Chat Completions usage payload into integer token counters."""
    u = usage or {}
    prompt_details = u.get("prompt_tokens_details") or {}
    comp_details = u.get("completion_tokens_details") or {}
    prompt_tokens = int(u.get("prompt_tokens") or 0)
    cached_tokens = int(
        u.get("cached_tokens")
        if u.get("cached_tokens") is not None
        else (prompt_details.get("cached_tokens") or 0)
    )
    completion_tokens = int(u.get("completion_tokens") or 0)
    reasoning_tokens = int(comp_details.get("reasoning_tokens") or 0)
    total_tokens = int(u.get("total_tokens") or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
    }


class _SSEStreamError(OSError):
    """Raised on truncated or timed-out SSE streams while preserving received chunks for logging."""

    def __init__(self, message: str, partial_response: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.partial_response = partial_response


class _SSEStreamTimeoutError(TimeoutError):
    """Raised when hard wall-clock deadline expires during SSE streaming, preserving received chunks."""

    def __init__(self, message: str, partial_response: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.partial_response = partial_response


class _SSEStreamReadTimeoutError(TimeoutError, _SSEStreamError):
    """Raised when a per-request SSE socket read times out before the episode deadline (retryable)."""

    def __init__(self, message: str, partial_response: dict[str, Any] | None = None) -> None:
        TimeoutError.__init__(self, message)
        self.partial_response = partial_response


def _collect_stream_objects(resp: Any) -> list[Any]:
    """Traverse urllib / http.client / io wrapper chains to find underlying sockets and readers."""
    seen: set[int] = set()
    queue: list[Any] = [resp]
    out: list[Any] = []
    while queue:
        obj = queue.pop(0)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        out.append(obj)
        for attr in ("fp", "raw", "_fp", "_sock", "sock"):
            sub = getattr(obj, attr, None)
            if sub is not None and id(sub) not in seen:
                queue.append(sub)
    return out


def _apply_stream_socket_timeout(
    resp: Any,
    deadline_monotonic: float | None,
    read_timeout: float | None = None,
) -> None:
    """Tighten underlying socket timeout before each blocking read without expanding past read_timeout."""
    target: float | None = None
    if deadline_monotonic is not None:
        rem = deadline_monotonic - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError("Episode wall-clock deadline exceeded during SSE stream.")
        target = rem
    if read_timeout is not None and read_timeout > 0.0:
        target = read_timeout if target is None else min(target, read_timeout)
    if target is None:
        return
    for obj in _collect_stream_objects(resp):
        settimeout = getattr(obj, "settimeout", None)
        if callable(settimeout):
            try:
                settimeout(max(0.05, target))
            except Exception:
                pass


def _force_close_stream(resp: Any) -> None:
    """Abort blocking socket recv() immediately via shutdown(SHUT_RDWR) on deadline."""
    objs = _collect_stream_objects(resp)
    # 1. Immediately wake any thread blocked in recv()/readline() on POSIX sockets
    shut_any = False
    for obj in reversed(objs):
        shutdown_fn = getattr(obj, "shutdown", None)
        if callable(shutdown_fn):
            shut_any = True
            try:
                shutdown_fn(socket.SHUT_RDWR)
            except Exception:
                pass
    # 2. Only fall back to close() for non-socket mock streams; avoid reentrant BufferedReader.close()
    if not shut_any:
        for obj in reversed(objs):
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


def _parse_sse_chat_completion(
    resp: Any,
    *,
    deadline_monotonic: float | None = None,
    read_timeout: float | None = None,
) -> dict[str, Any]:
    """Assemble an OpenAI Chat Completions JSON response from an SSE text/event-stream."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    raw_chunks: list[dict[str, Any]] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    saw_done = False
    usage: dict[str, Any] = {}
    resp_id = ""
    resp_model = ""
    deadline_fired = threading.Event()
    watchdog: threading.Timer | None = None

    def _assemble(*, truncated: bool = False) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts) or None}
        if reasoning_parts:
            msg["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls_by_idx:
            msg["tool_calls"] = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]
        out = {
            "id": resp_id,
            "model": resp_model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason or ("truncated" if truncated else "stop")}],
            "usage": usage,
            "_stream_chunks": raw_chunks,
        }
        if truncated:
            out["truncated"] = True
        return out

    if deadline_monotonic is not None:
        rem0 = deadline_monotonic - time.monotonic()
        if rem0 <= 0.0:
            raise _SSEStreamTimeoutError(
                "Episode wall-clock deadline exceeded during SSE stream.",
                partial_response=_assemble(truncated=True),
            )

        def _on_deadline() -> None:
            deadline_fired.set()
            _force_close_stream(resp)

        watchdog = threading.Timer(max(0.05, rem0), _on_deadline)
        watchdog.daemon = True
        watchdog.start()

    it = iter(resp)
    try:
        while True:
            if deadline_fired.is_set() or (deadline_monotonic is not None and time.monotonic() >= deadline_monotonic):
                raise _SSEStreamTimeoutError(
                    "Episode wall-clock deadline exceeded during SSE stream.",
                    partial_response=_assemble(truncated=True),
                )
            try:
                _apply_stream_socket_timeout(resp, deadline_monotonic, read_timeout=read_timeout)
                raw_line = next(it)
            except StopIteration:
                break
            except TimeoutError as exc:
                if deadline_fired.is_set() or (deadline_monotonic is not None and time.monotonic() >= deadline_monotonic):
                    raise _SSEStreamTimeoutError(
                        f"Episode wall-clock deadline exceeded during SSE stream: {exc}",
                        partial_response=_assemble(truncated=True),
                    ) from exc
                raise _SSEStreamReadTimeoutError(
                    f"SSE read timeout: {exc}",
                    partial_response=_assemble(truncated=True),
                ) from exc
            except (OSError, http.client.HTTPException, ValueError) as exc:
                if deadline_fired.is_set() or (deadline_monotonic is not None and time.monotonic() >= deadline_monotonic):
                    raise _SSEStreamTimeoutError(
                        f"Episode wall-clock deadline exceeded during SSE stream: {exc}",
                        partial_response=_assemble(truncated=True),
                    ) from exc
                raise _SSEStreamError(
                    f"Interrupted SSE stream: {type(exc).__name__}: {exc}",
                    partial_response=_assemble(truncated=True),
                ) from exc
            if deadline_fired.is_set() or (deadline_monotonic is not None and time.monotonic() >= deadline_monotonic):
                raise _SSEStreamTimeoutError(
                    "Episode wall-clock deadline exceeded during SSE stream.",
                    partial_response=_assemble(truncated=True),
                )
            line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, (bytes, bytearray)) else str(raw_line).strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            raw_chunks.append(chunk)
            if not resp_id and chunk.get("id"):
                resp_id = str(chunk["id"])
            if not resp_model and chunk.get("model"):
                resp_model = str(chunk["model"])
            if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                usage = chunk["usage"]
            for ch in chunk.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))
                if delta.get("reasoning_content") is not None:
                    reasoning_parts.append(str(delta["reasoning_content"]))
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    slot = tool_calls_by_idx.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    if tc.get("type"):
                        slot["type"] = str(tc["type"])
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += str(fn["arguments"])
    finally:
        if watchdog is not None:
            watchdog.cancel()

    if deadline_fired.is_set() or (deadline_monotonic is not None and time.monotonic() >= deadline_monotonic):
        raise _SSEStreamTimeoutError(
            "Episode wall-clock deadline exceeded during SSE stream.",
            partial_response=_assemble(truncated=True),
        )
    if not saw_done and not finish_reason:
        raise _SSEStreamError(
            "Truncated SSE stream: missing [DONE] terminator and finish_reason",
            partial_response=_assemble(truncated=True),
        )

    return _assemble(truncated=False)


def _call_chat_completions(
    *,
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
    max_retries: int = 5,
    deadline_monotonic: float | None = None,
    use_stream: bool = True,
    unsupported_parameters: set[str] | None = None,
    on_attempt: Callable[..., None] | None = None,
) -> tuple[dict[str, Any], int, int]:
    """POST /chat/completions with SSE streaming keepalive & exponential backoff on 429/5xx/network errors.

    Returns (response_json, http_status, retries_used).
    """
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    req_payload = dict(payload)
    unsupported = unsupported_parameters if unsupported_parameters is not None else set()
    for parameter in unsupported:
        req_payload.pop(parameter, None)
    if use_stream and "stream" not in req_payload:
        req_payload["stream"] = True
        req_payload["stream_options"] = {"include_usage": True}
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
        "User-Agent": USER_AGENT,
        "Authorization": f"Bearer {api_key}",
    }

    last_err: Exception | None = None
    last_status = 0
    attempt = 0
    http_attempt = 0
    while True:
        if deadline_monotonic is not None:
            rem = deadline_monotonic - time.monotonic()
            if rem <= 1.0:
                raise TimeoutError("Wall-time budget exhausted before API request")
            eff_timeout = min(timeout, rem)
        else:
            eff_timeout = timeout

        body_bytes = json.dumps(req_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body_bytes, headers=headers, method="POST")
        attempt_t0 = time.monotonic()
        http_attempt += 1
        response: Any = None
        raw_response: str | None = None
        status: int | None = None
        error: str | None = None
        retryable = True
        try:
            with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                status = int(getattr(resp, "status", 200))
                ctype = str(resp.headers.get("Content-Type", "")).lower()
                if "text/event-stream" in ctype:
                    data = _parse_sse_chat_completion(
                        resp,
                        deadline_monotonic=deadline_monotonic,
                        read_timeout=eff_timeout,
                    )
                else:
                    raw = resp.read().decode("utf-8")
                    raw_response = raw
                    if raw.lstrip().startswith("data:"):
                        data = _parse_sse_chat_completion(
                            raw.encode("utf-8").splitlines(keepends=True),
                            deadline_monotonic=deadline_monotonic,
                        )
                    else:
                        data = json.loads(raw)
                response = data
        except urllib.error.HTTPError as exc:
            last_status = int(exc.code)
            status = last_status
            retryable = last_status == 429 or 500 <= last_status < 600
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            err_body = _redact_secret(err_body, api_key)
            try:
                response = json.loads(err_body)
            except json.JSONDecodeError:
                response = {"body": err_body}
            last_err = RuntimeError(f"HTTP {last_status}: {err_body[:600]}")
            error = str(last_err)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_err = RuntimeError(_redact_secret(f"{type(exc).__name__}: {exc}", api_key))
            error = str(last_err)
            partial = getattr(exc, "partial_response", None)
            if partial is not None:
                response = partial
            elif raw_response is not None:
                response = {"body": raw_response}
            if isinstance(exc, _SSEStreamTimeoutError) or (
                deadline_monotonic is not None and time.monotonic() >= deadline_monotonic
            ):
                retryable = False

        if on_attempt is not None:
            on_attempt(
                request=req_payload, response=response, http_status=status,
                retries=attempt, http_attempt=http_attempt,
                latency_s=time.monotonic() - attempt_t0, error=error,
            )
        if error is None:
            return data, status, attempt

        # A compatibility retry is immediate and does not consume transient retries.
        # Do not mask unrelated 400s or silently discard arbitrary parameters.
        if (status == 400 and any(word in err_body.lower() for word in (
                    "unsupported", "unknown", "unrecognized", "unexpected", "not supported",
                    "not allowed", "extra", "not permitted",
                ))):
            rejected = {p for p in ("prompt_cache_key", "reasoning_effort")
                        if p in req_payload and p in err_body.lower()}
            if rejected:
                unsupported.update(rejected)
                for parameter in rejected:
                    req_payload.pop(parameter)
                continue

        if not retryable or attempt >= max_retries:
            raise last_err

        backoff = min(20.0, 2.0 * (2 ** attempt))
        if deadline_monotonic is not None:
            rem = deadline_monotonic - time.monotonic()
            if rem <= backoff + 1.0:
                raise TimeoutError("Wall-time budget exhausted during API retry backoff")
        time.sleep(backoff)
        attempt += 1


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_raw_api_attempt(
    path: Path, *, turn: int, base_url: str, model: str, api_key: str,
    include_b64: bool, prior_input_tokens: int, prior_cached_tokens: int,
    request: dict[str, Any], response: Any, http_status: int | None,
    retries: int, http_attempt: int, latency_s: float, error: str | None,
    agent_role: str = "coordinator", phase_index: int = 0,
) -> None:
    """Persist every HTTP attempt, including rejected cache keys and retries."""
    usage = parse_usage(response.get("usage")) if isinstance(response, dict) else parse_usage(None)
    choices = (response.get("choices") or []) if isinstance(response, dict) else []
    assistant_text = (choices[0].get("message") or {}).get("content") if choices else None
    record = {
        "schema": "raw_api_qa.v1", "call_id": turn,
        "agent_role": agent_role, "phase_index": phase_index,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project": os.environ.get("ARI_PROJECT_TAG", "p007-ari"),
        "endpoint": f"{base_url.rstrip('/')}/chat/completions", "method": "pure_api_runner",
        "model": (response.get("model") or model) if isinstance(response, dict) else model,
        "ok": error is None and bool(choices),
        "http_status": http_status, "retries": retries, "http_attempt": http_attempt,
        "latency_s": round(latency_s, 4),
        "request": request, "response": response,
        "assistant_text": assistant_text if isinstance(assistant_text, str) else None,
        "usage": usage, "cache_hit_pct": cache_hit_pct(usage["cached_tokens"], usage["prompt_tokens"]),
        "episode_cache_hit_pct": cache_hit_pct(
            prior_cached_tokens + usage["cached_tokens"], prior_input_tokens + usage["prompt_tokens"],
        ),
        "error": error if error is not None else (None if choices else "No choices in Chat Completions response"),
    }
    safe = _sanitize_payload_for_log(record, include_image_b64=include_b64)
    # A provider may echo credentials in an error or even a successful response.
    safe = json.loads(_redact_secret(json.dumps(safe, ensure_ascii=False), api_key))
    _append_jsonl(path, safe)


def run_pure_api_episode(
    *,
    mcp_url: str,
    prompt: str,
    output_dir: Path,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str | None = None,
    system_prompt: str | None = None,
    upfront_images: list[dict[str, str]] | None = None,
    max_turns: int = 45,
    max_wall_seconds: float = 480.0,
    max_images_in_context: int | None = None,
    image_prune_trigger: int | None = None,
    prompt_cache_key: str | None = None,
    use_prompt_cache_key: bool = True,
    request_timeout: float = 120.0,
    max_retries: int = 3,
    stop_on_episode_over: bool = True,
    phase_subagent: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    api_key_env: str | None = None,
    env_file: Path | str | None = None,
) -> dict[str, Any]:
    """Run one complete harness-free OpenAI Chat Completions + MCP episode.

    Default image retention batches 18 -> 6 images. Explicit old-style image
    limits retain strict-cap behavior unless `image_prune_trigger` is also set.
    Cache keys are generated once per episode and disabled after a targeted 400.
    Opt-in phase workers fork the immutable initial prompt, share the MCP session
    and episode budgets, and persist their histories in transcript.json.
    """
    keep_recent, prune_trigger = resolve_image_policy(max_images_in_context, image_prune_trigger)
    episode_cache_key = (prompt_cache_key or f"ari-{uuid.uuid4().hex}") if use_prompt_cache_key else None
    unsupported_parameters: set[str] = set()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    events_path = output_dir / "api-events.jsonl"
    raw_qa_path = output_dir / "api-raw-qa.jsonl"
    messages_path = output_dir / "messages.json"
    summary_path = output_dir / "api-summary.json"
    final_txt_path = output_dir / "agent-final.txt"
    include_b64 = os.environ.get("RAW_API_LOG_INCLUDE_IMAGES", "").strip() == "1"
    messages: list[dict[str, Any]] = []

    if not api_key and api_key_env:
        api_key = os.environ.get(api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(f"Missing API key environment variable: {api_key_env}")
    if not base_url:
        base_url = (
            os.environ.get("OPENAI_BASE_URL", "").strip()
            or os.environ.get("SPACETIMEAI_BASE_URL", "").strip()
            or None
        )
    if not base_url or not api_key:
        if api_key and not base_url:
            # Resolve base_url from env_file when an explicit api_key_env is provided, without requiring a key in .env
            try:
                env_base, _ = load_spacetimeai_credentials(
                    env_file=env_file,
                    default_base_url=DEFAULT_OPENAI_BASE_URL,
                )
                base_url = env_base
            except RuntimeError:
                # Re-check env_file strictly for base_url if .env omits API key
                candidate = Path(
                    env_file
                    or os.environ.get("RUI_ENV_FILE", "")
                    or os.environ.get("SPACETIMEAI_ENV_FILE", "")
                    or DEFAULT_ENV_FILE
                )
                protected_paths = {
                    (Path.home() / ".config/secrets.env").expanduser().resolve(),
                    (Path.home() / ".config/lab-secrets.env").expanduser().resolve(),
                }
                extra_protected = os.environ.get("RUI_PROTECTED_ENV_FILE", "").strip()
                if extra_protected:
                    protected_paths.add(Path(extra_protected).expanduser().resolve())
                if candidate.expanduser().resolve() in protected_paths:
                    raise RuntimeError("Load credentials into environment variables before starting the runner.")
                resolved_base = ""
                if candidate.is_file():
                    for raw_line in candidate.read_text(encoding="utf-8").splitlines():
                        line = raw_line.strip()
                        if not line or line.startswith("#"):
                            continue
                        if line.startswith("export "):
                            line = line[len("export "):].strip()
                        if "=" not in line:
                            continue
                        k, v = line.split("=", 1)
                        if k.strip() in ("OPENAI_BASE_URL", "SPACETIMEAI_BASE_URL"):
                            resolved_base = v.strip().strip('"').strip("'")
                            break
                base_url = resolved_base or DEFAULT_OPENAI_BASE_URL
            base_url = base_url.rstrip("/")
        else:
            env_base, env_key = load_spacetimeai_credentials(
                env_file=env_file,
                default_base_url=base_url or DEFAULT_SPACETIMEAI_BASE_URL,
            )
            base_url = (base_url or env_base).rstrip("/")
            api_key = api_key or env_key
    else:
        base_url = base_url.rstrip("/")

    started = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    deadline = started + float(max_wall_seconds)

    mcp = StreamableHTTPMCPClient(mcp_url, timeout=min(120.0, max_wall_seconds))
    completed_turns = 0
    failed_turns = 0
    total_input_tokens = 0
    total_cached_tokens = 0
    total_output_tokens = 0
    total_reasoning_tokens = 0
    total_tokens = 0
    total_tool_calls = 0
    max_observed_step = 0
    zero_step_nudges = 0
    saw_step_field = False
    tool_call_counts: dict[str, int] = {}
    images_attached_total = 0
    images_pruned_total = 0
    prefix_mutation_turns = 0
    stopped_reason = "unknown"
    final_assistant_text = ""
    mcp_tool_names: list[str] = []
    api_turns_started = 0
    coordinator_turns = 0
    worker_turns = 0
    episode_over = False
    phase_transcripts: list[dict[str, Any]] = []

    def write_json(path: Path, value: Any) -> None:
        safe = _sanitize_payload_for_log(value, include_image_b64=include_b64)
        path.write_text(_redact_secret(json.dumps(safe, ensure_ascii=False, indent=2), api_key) + "\n",
                        encoding="utf-8")

    def usage_totals() -> dict[str, Any]:
        return {
            "prompt_tokens": total_input_tokens, "cached_tokens": total_cached_tokens,
            "completion_tokens": total_output_tokens, "reasoning_tokens": total_reasoning_tokens,
            "total_tokens": total_tokens,
        }

    def append_images(history: list[dict[str, Any]], images: list[dict[str, str]], name: str) -> None:
        nonlocal images_attached_total
        if images:
            blocks: list[dict[str, Any]] = []
            for img in images:
                blocks.extend([
                    {"type": "text", "text": f"[{name}] {img['label']}"},
                    {"type": "image_url", "image_url": {"url": f"data:{img['mime_type']};base64,{img['data']}"}},
                ])
            history.append({"role": "user", "content": blocks})
            images_attached_total += len(images)

    def call_mcp(name: str, arguments: dict[str, Any]) -> tuple[str, list[dict[str, str]], bool, bool]:
        nonlocal total_tool_calls, max_observed_step, saw_step_field, episode_over
        remaining = deadline - time.monotonic()
        if episode_over and (phase_subagent or stop_on_episode_over):
            return 'TOOL_ERROR: episode_over; no further robot calls allowed', [], True, True
        if remaining <= 1.0:
            return 'TOOL_ERROR: max_wall_seconds; no robot call dispatched', [], False, True
        total_tool_calls += 1
        tool_call_counts[name] = tool_call_counts.get(name, 0) + 1
        try:
            result = mcp.call_tool(name, arguments, timeout=min(120.0, remaining))
            is_error = bool(result.get("isError", False))
            text, images, over = extract_tool_result_parts(name, result)
            episode_over = episode_over or over
            # Only public MCP receipts/observations contribute to step telemetry.
            if not is_error:
                for item in result.get("content") or []:
                    if not isinstance(item, dict) or item.get("type") != "text":
                        continue
                    try:
                        packet = json.loads(item.get("text") or "")
                    except (ValueError, TypeError):
                        continue
                    if not isinstance(packet, dict):
                        continue
                    for source in [packet] + [packet.get(k) for k in (
                            "current_observation", "observation", "ari_receipt", "execution")]:
                        if isinstance(source, dict):
                            for key in ("step", "step_after"):
                                if isinstance(source.get(key), int):
                                    saw_step_field = True
                                    max_observed_step = max(max_observed_step, source[key])
            return text, images, over, is_error
        except Exception as exc:
            return f"TOOL_ERROR: MCP call failed: {_redact_secret(str(exc), api_key)}", [], False, True

    try:
        mcp.initialize(timeout=min(30.0, max(5.0, deadline - time.monotonic())))
        mcp_tools = mcp.list_tools(timeout=min(30.0, max(5.0, deadline - time.monotonic())))
        # Reserve the meta-tool name; it can never enter a worker's MCP toolset.
        if phase_subagent and any(t["name"] == "run_phase_subagent" for t in mcp_tools):
            raise ValueError("MCP tool name run_phase_subagent is reserved by the runner")
        openai_tools = [mcp_tool_to_openai(t) for t in sorted(mcp_tools, key=lambda t: str(t["name"]))]
        mcp_tool_names = [t["function"]["name"] for t in openai_tools]

        sys_parts = [system_prompt or DEFAULT_SYSTEM_PROMPT]
        if mcp.instructions:
            sys_parts.append("MCP SERVER INSTRUCTIONS:\n" + mcp.instructions)
        full_system_prompt = "\n\n".join(sys_parts)

        messages: list[dict[str, Any]] = [{"role": "system", "content": full_system_prompt}]
        if upfront_images:
            user_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img in upfront_images:
                label = str(img.get("label") or "upfront_reference")
                mime = str(img.get("mime_type") or "image/jpeg")
                b64 = str(img.get("b64") or img.get("data") or "")
                if b64:
                    user_blocks.append({"type": "text", "text": f"UPFRONT REFERENCE IMAGE: {label}"})
                    user_blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                    images_attached_total += 1
            messages.append({"role": "user", "content": user_blocks})
        else:
            messages.append({"role": "user", "content": prompt})

        # Preserve the immutable base pair even when pruning later mutates histories.
        base_messages = copy.deepcopy(messages)
        if phase_subagent:
            messages[0]["content"] += "\n\n" + PHASE_COORDINATOR_ADDENDUM
        coordinator_tools = openai_tools + ([mcp_tool_to_openai(PHASE_SUBAGENT_TOOL)] if phase_subagent else [])

        def run_agent(history: list[dict[str, Any]], agent_tools: list[dict[str, Any]],
                      agent_role: str, phase_index: int, turn_limit: int) -> dict[str, Any]:
            nonlocal completed_turns, failed_turns, total_input_tokens, total_cached_tokens
            nonlocal total_output_tokens, total_reasoning_tokens, total_tokens, total_tool_calls
            nonlocal images_attached_total, images_pruned_total, prefix_mutation_turns, zero_step_nudges
            nonlocal api_turns_started, coordinator_turns, worker_turns
            messages = history
            stopped_reason = "unknown"
            final_assistant_text = ""
            latest_images: list[dict[str, str]] = []
            agent_usage = parse_usage(None)

            def append_event(record: dict[str, Any]) -> None:
                record.update(agent_role=agent_role, phase_index=phase_index)
                safe = _sanitize_payload_for_log(record)
                _append_jsonl(events_path, json.loads(_redact_secret(json.dumps(safe, ensure_ascii=False), api_key)))

            for _ in range(turn_limit):
                if api_turns_started >= max_turns:
                    stopped_reason = "max_turns"
                    break
                if episode_over and (phase_subagent or stop_on_episode_over):
                    stopped_reason = "episode_over"
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 2.0:
                    stopped_reason = "max_wall_seconds"
                    break

                api_turns_started += 1
                turn = api_turns_started
                images_in_req, newly_pruned = prune_images_in_messages(
                    messages, keep_recent, prune_trigger=prune_trigger,
                )
                images_pruned_total += newly_pruned
                prefix_mutation_turns += int(newly_pruned > 0)
                messages_in_request = len(messages)

                req_payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "tools": agent_tools,
                    "tool_choice": "auto",
                }
                if reasoning_effort and "reasoning_effort" not in unsupported_parameters:
                    req_payload["reasoning_effort"] = reasoning_effort
                if episode_cache_key and "prompt_cache_key" not in unsupported_parameters:
                    req_payload["prompt_cache_key"] = episode_cache_key + (
                        f"-{agent_role}" if phase_subagent else "")

                def log_attempt(**attempt: Any) -> None:
                    _write_raw_api_attempt(
                        raw_qa_path, turn=turn, base_url=base_url, model=model, api_key=api_key,
                        include_b64=include_b64, agent_role=agent_role, phase_index=phase_index,
                        prior_input_tokens=total_input_tokens,
                        prior_cached_tokens=total_cached_tokens, **attempt,
                    )
                    if attempt["error"] is not None:
                        append_event({"event": "api_attempt", "turn": turn, "ok": False, **attempt,
                                      "request": None, "response": None})

                turn_t0 = time.monotonic()
                try:
                    resp, http_status, retries_used = _call_chat_completions(
                        base_url=base_url,
                        api_key=api_key,
                        payload=req_payload,
                        timeout=request_timeout,
                        max_retries=max_retries,
                        deadline_monotonic=deadline,
                        unsupported_parameters=unsupported_parameters,
                        on_attempt=log_attempt,
                    )
                except TimeoutError as exc:
                    failed_turns += 1
                    stopped_reason = "max_wall_seconds"
                    safe_err = _redact_secret(str(exc), api_key)
                    append_event(
                        {
                            "turn": turn,
                            "ts": round(time.time(), 4),
                            "elapsed_s": round(time.monotonic() - started, 3),
                            "latency_s": round(time.monotonic() - turn_t0, 3),
                            "ok": False,
                            "error": safe_err,
                            "cache_hit_pct": 0.0,
                            "episode_cache_hit_pct": cache_hit_pct(total_cached_tokens, total_input_tokens),
                            "prefix_mutated": bool(newly_pruned),
                            "images_in_request": images_in_req,
                            "messages_in_request": len(messages),
                        },
                    )
                    break
                except Exception as exc:
                    failed_turns += 1
                    stopped_reason = "api_error"
                    safe_err = _redact_secret(str(exc), api_key)
                    append_event(
                        {
                            "turn": turn,
                            "ts": round(time.time(), 4),
                            "elapsed_s": round(time.monotonic() - started, 3),
                            "latency_s": round(time.monotonic() - turn_t0, 3),
                            "ok": False,
                            "error": safe_err,
                            "cache_hit_pct": 0.0,
                            "episode_cache_hit_pct": cache_hit_pct(total_cached_tokens, total_input_tokens),
                            "prefix_mutated": bool(newly_pruned),
                            "images_in_request": images_in_req,
                            "messages_in_request": len(messages),
                        },
                    )
                    break

                latency_s = time.monotonic() - turn_t0
                usage = parse_usage(resp.get("usage"))
                completed_turns += 1
                if agent_role == "coordinator":
                    coordinator_turns += 1
                else:
                    worker_turns += 1
                for key, value in usage.items():
                    agent_usage[key] += value
                total_input_tokens += usage["prompt_tokens"]
                total_cached_tokens += usage["cached_tokens"]
                total_output_tokens += usage["completion_tokens"]
                total_reasoning_tokens += usage["reasoning_tokens"]
                total_tokens += usage["total_tokens"]

                choices = resp.get("choices") or []
                if not choices:
                    failed_turns += 1
                    stopped_reason = "empty_choices"
                    append_event(
                        {
                            "turn": turn,
                            "ts": round(time.time(), 4),
                            "elapsed_s": round(time.monotonic() - started, 3),
                            "latency_s": round(latency_s, 3),
                            "ok": False,
                            "http_status": http_status,
                            "retries": retries_used,
                            "usage": usage,
                            "cache_hit_pct": cache_hit_pct(usage["cached_tokens"], usage["prompt_tokens"]),
                            "episode_cache_hit_pct": cache_hit_pct(total_cached_tokens, total_input_tokens),
                            "error": "No choices in Chat Completions response",
                        },
                    )
                    break

                choice = choices[0]
                finish_reason = choice.get("finish_reason")
                msg = choice.get("message") or {}
                assistant_text = msg.get("content")
                if isinstance(assistant_text, list):
                    assistant_text = "\n".join(
                        str(b.get("text") or "") for b in assistant_text if isinstance(b, dict)
                    ).strip()
                if isinstance(assistant_text, str) and assistant_text.strip():
                    final_assistant_text = assistant_text.strip()

                tool_calls = msg.get("tool_calls") or []
                # Append clean assistant message to history
                assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content")}
                if tool_calls:
                    assistant_entry["tool_calls"] = tool_calls
                if "reasoning_content" in msg:
                    assistant_entry["reasoning_content"] = msg["reasoning_content"]
                messages.append(assistant_entry)

                tool_records: list[dict[str, Any]] = []
                pending_images: list[tuple[str, dict[str, str]]] = []
                saw_episode_over = False

                if tool_calls:
                    # 1) Execute every tool call and append ALL role="tool" responses contiguously
                    for tc in tool_calls:
                        tc_id = str(tc.get("id") or f"call_{turn}_{total_tool_calls}")
                        fn = tc.get("function") or {}
                        t_name = str(fn.get("name") or "")
                        raw_args = fn.get("arguments")
                        parse_err = None
                        if isinstance(raw_args, dict):
                            parsed_args = raw_args
                        elif isinstance(raw_args, str) and raw_args.strip():
                            try:
                                parsed_args = json.loads(raw_args)
                                if not isinstance(parsed_args, dict):
                                    parse_err = f"Tool arguments must decode to JSON object, got {type(parsed_args).__name__}"
                                    parsed_args = {}
                            except json.JSONDecodeError as exc:
                                parse_err = f"Invalid JSON arguments for {t_name}: {exc}"
                                parsed_args = {}
                        else:
                            parsed_args = {}

                        t_call_t0 = time.monotonic()
                        if episode_over and phase_subagent:
                            tool_text, imgs, ep_over, is_err = "TOOL_ERROR: episode_over", [], True, True
                        elif parse_err:
                            tool_text, imgs, ep_over, is_err = f"TOOL_ERROR: {parse_err}", [], False, True
                        elif t_name == "run_phase_subagent" and phase_subagent and agent_role == "coordinator":
                            total_tool_calls += 1
                            tool_call_counts[t_name] = tool_call_counts.get(t_name, 0) + 1
                            try:
                                receipt, imgs = run_phase(parsed_args)
                                tool_text, ep_over, is_err = json.dumps(receipt, ensure_ascii=False), receipt["episode_over"], False
                            except (ValueError, TypeError) as exc:
                                tool_text, imgs, ep_over, is_err = f"TOOL_ERROR: {exc}", [], False, True
                        elif phase_subagent and t_name not in mcp_tool_names:
                            tool_text, imgs, ep_over, is_err = f"TOOL_ERROR: unavailable tool {t_name}", [], False, True
                        else:
                            tool_text, imgs, ep_over, is_err = call_mcp(t_name, parsed_args)
                        if imgs:
                            latest_images = imgs
                        if ep_over:
                            saw_episode_over = True
                        for img in imgs:
                            pending_images.append((t_name, img))
                            images_attached_total += 1

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc_id,
                                "content": tool_text,
                            }
                        )
                        args_preview = json.dumps(parsed_args, ensure_ascii=False)
                        if len(args_preview) > 400:
                            args_preview = args_preview[:400] + "..."
                        tool_records.append(
                            {
                                "id": tc_id,
                                "name": t_name,
                                "arguments_preview": args_preview,
                                "ok": not is_err,
                                "is_error": is_err,
                                "latency_s": round(time.monotonic() - t_call_t0, 3),
                                "num_images": len(imgs),
                                "text_chars": len(tool_text),
                                "episode_over": ep_over,
                            }
                        )

                    # 2) Immediately follow all role="tool" messages with one compact multimodal role="user" message
                    if pending_images:
                        img_blocks: list[dict[str, Any]] = []
                        for t_name, img in pending_images:
                            img_blocks.append({"type": "text", "text": f"[{t_name}] {img['label']}"})
                            img_blocks.append(
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:{img['mime_type']};base64,{img['data']}"},
                                }
                            )
                        messages.append({"role": "user", "content": img_blocks})

                append_event(
                    {
                        "turn": turn,
                        "ts": round(time.time(), 4),
                        "elapsed_s": round(time.monotonic() - started, 3),
                        "latency_s": round(latency_s, 3),
                        "ok": True,
                        "http_status": http_status,
                        "retries": retries_used,
                        "model": resp.get("model") or model,
                        "finish_reason": finish_reason,
                        "images_in_request": images_in_req,
                        "images_pruned": newly_pruned,
                        "messages_in_request": messages_in_request,
                        "usage": usage,
                        "cache_hit_pct": cache_hit_pct(usage["cached_tokens"], usage["prompt_tokens"]),
                        "episode_cache_hit_pct": cache_hit_pct(total_cached_tokens, total_input_tokens),
                        "prefix_mutated": bool(newly_pruned),
                        "assistant_text": assistant_text,
                        "tool_calls": tool_records,
                    },
                )

                if not tool_calls:
                    if agent_role == "coordinator" and saw_step_field and max_observed_step == 0 and not saw_episode_over and zero_step_nudges < 2:
                        zero_step_nudges += 1
                        messages.append(
                            {
                                "role": "user",
                                "content": (
                                    "The episode is still active at step 0 and no robot motion has been executed yet. "
                                    "Continue immediately by calling the next ARI tool to measure and execute the task."
                                ),
                            }
                        )
                        continue
                    stopped_reason = f"assistant_{finish_reason or 'stop'}"
                    break
                if (phase_subagent or stop_on_episode_over) and saw_episode_over:
                    stopped_reason = "episode_over"
                    break
            else:
                stopped_reason = "max_turns"
            agent_usage["cache_hit_pct"] = cache_hit_pct(agent_usage["cached_tokens"], agent_usage["prompt_tokens"])
            return {"stop_reason": stopped_reason, "summary": final_assistant_text,
                    "usage": agent_usage,
                    "latest_images": latest_images}

        def run_phase(arguments: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]]]:
            goal = arguments.get("phase_goal")
            notes = arguments.get("handoff_notes", "")
            limit = arguments.get("max_turns", 28)
            cameras = arguments.get("verify_cameras", ["head"])
            if not isinstance(goal, str) or not goal.strip():
                raise ValueError("phase_goal must be a non-empty string")
            if not isinstance(notes, str) or type(limit) is not int:
                raise ValueError("handoff_notes must be a string and max_turns must be an integer")
            if not isinstance(cameras, list) or not all(isinstance(c, str) for c in cameras):
                raise ValueError("verify_cameras must be a list of camera names")
            phase_index = len(phase_transcripts) + 1
            history = copy.deepcopy(base_messages)
            history.append({"role": "user", "content": PHASE_WORKER_INSTRUCTIONS + "\n" + json.dumps({
                "phase_goal": goal, "handoff_notes": notes,
            }, ensure_ascii=False, sort_keys=True)})
            phase = {"phase_index": phase_index, "messages": history}
            phase_transcripts.append(phase)
            steps_before = max_observed_step
            before_turns = worker_turns
            latest_images: list[dict[str, str]] = []

            def observe(cameras: list[str], *, calibration: bool = False) -> None:
                nonlocal latest_images
                if "observe" not in mcp_tool_names or episode_over or deadline - time.monotonic() <= 1.0:
                    return
                arguments: dict[str, Any] = {"cameras": cameras}
                if calibration:
                    arguments.update(calibration=True, overlay_grid=True)
                text, images, over, error = call_mcp("observe", arguments)
                call_id = f"phase_{phase_index}_snapshot_{len(history)}"
                history.append({"role": "assistant", "content": None, "tool_calls": [{
                    "id": call_id, "type": "function", "function": {
                        "name": "observe", "arguments": json.dumps(arguments, sort_keys=True)}}]})
                history.append({"role": "tool", "tool_call_id": call_id, "content": text})
                append_images(history, images, "observe")
                if images:
                    latest_images = images
                _append_jsonl(events_path, {"event": "phase_observation", "agent_role": "phase_worker",
                    "phase_index": phase_index, "ok": not error, "episode_over": over,
                    "cameras": cameras, "step": max_observed_step})

            if api_turns_started < max_turns:
                observe(["head", "wrist_l", "wrist_r"], calibration=True)
            outcome = run_agent(history, openai_tools, "phase_worker", phase_index, max(4, min(60, limit)))
            latest_images = outcome["latest_images"] or latest_images
            # Request the selected verification views after the worker's last action.
            if worker_turns > before_turns:
                observe(cameras)
            receipt = {
                "phase_index": phase_index, "phase_goal": goal,
                "worker_turns": worker_turns - before_turns,
                "steps_before": steps_before, "steps_after": max_observed_step,
                "episode_over": episode_over,
                "stop_reason": "episode_over" if episode_over else outcome["stop_reason"],
                "worker_summary": outcome["summary"], "worker_usage": outcome["usage"],
            }
            phase["receipt"] = receipt
            return receipt, latest_images

        outcome = run_agent(messages, coordinator_tools, "coordinator", 0, max_turns)
        stopped_reason, final_assistant_text = outcome["stop_reason"], outcome["summary"]
    finally:
        if messages:
            write_json(messages_path, messages)
        if phase_subagent:
            write_json(output_dir / "transcript.json", {"coordinator": messages, "phases": phase_transcripts})
        mcp.close()

    wall_seconds = round(time.monotonic() - started, 3)
    summary = {
        "harness": HARNESS_NAME,
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "base_url": base_url,
        "mcp_url": mcp_url,
        "mcp_server_info": mcp.server_info,
        "mcp_tools": mcp_tool_names,
        "completed_turns": completed_turns,
        "coordinator_turns": coordinator_turns,
        "worker_turns": worker_turns,
        "phases_executed": len(phase_transcripts),
        "phase_subagent": phase_subagent,
        "usage": {**usage_totals(), "cache_hit_pct": cache_hit_pct(total_cached_tokens, total_input_tokens)},
        "reasoning_effort_rejected": "reasoning_effort" in unsupported_parameters,
        "failed_turns": failed_turns,
        "wall_seconds": wall_seconds,
        "input_tokens": total_input_tokens,
        "cached_input_tokens": total_cached_tokens,
        "cache_hit_pct": cache_hit_pct(total_cached_tokens, total_input_tokens),
        "prompt_cache_key": episode_cache_key,
        "prompt_cache_key_rejected": "prompt_cache_key" in unsupported_parameters,
        "output_tokens": total_output_tokens,
        "reasoning_tokens": total_reasoning_tokens,
        "total_tokens": total_tokens,
        "total_tool_calls": total_tool_calls,
        "tool_call_counts": tool_call_counts,
        "images_attached_total": images_attached_total,
        "images_pruned_total": images_pruned_total,
        "prefix_mutation_turns": prefix_mutation_turns,
        "image_window_policy": {
            "policy": "batch_prune_preserve_all_text_and_tool_history" if prune_trigger > keep_recent >= 0
                else "keep_last_n_images_preserve_all_text_and_tool_history",
            "max_images_in_context": keep_recent,
            "prune_trigger": prune_trigger,
        },
        "max_turns": max_turns,
        "max_wall_seconds": max_wall_seconds,
        "stopped_reason": stopped_reason,
        "final_assistant_text": final_assistant_text,
        "raw_qa_log": str(raw_qa_path),
        "messages_log": str(messages_path),
    }
    write_json(summary_path, summary)
    final_txt_path.write_text(_redact_secret(final_assistant_text, api_key) + ("\n" if final_assistant_text else ""), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mcp-url", required=True, help="Streamable HTTP MCP server endpoint (e.g. http://127.0.0.1:19504/mcp)")
    p.add_argument("--prompt", default="", help="Inline user prompt text")
    p.add_argument("--prompt-file", type=Path, default=None, help="Path to UTF-8 user prompt file")
    p.add_argument("--upfront-images-json", type=Path, default=None, help="Optional JSON file listing upfront images [{label,mime_type,b64}]")
    p.add_argument("--output", type=Path, required=True, help="Output directory for api-events.jsonl and api-summary.json")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--reasoning-effort", default=None, help="Optional OpenAI reasoning_effort (e.g. low, medium, high)")
    p.add_argument("--max-turns", type=int, default=45)
    p.add_argument("--phase-subagent", action="store_true", help="Fork clean sequential phase workers within the episode budget")
    p.add_argument("--max-wall-seconds", type=float, default=480.0)
    p.add_argument("--max-images-in-context", type=int, default=None,
                   help="Explicit strict image cap (negative disables); with --image-prune-trigger, keep this many after pruning. Default: batch 96 -> 8")
    p.add_argument("--image-prune-trigger", type=int, default=None, help="Prune only above this image count")
    p.add_argument("--prompt-cache-key", default=None, help="Override the generated stable episode cache key")
    p.add_argument("--no-prompt-cache-key", action="store_true", help="Disable prompt_cache_key for incompatible providers")
    p.add_argument("--request-timeout", type=float, default=120.0)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--no-stop-on-episode-over", action="store_true")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--base-url", default=None, help="OpenAI-compatible API endpoint base URL")
    p.add_argument("--api-key-env", default=None, help="Environment variable holding the API key")
    args = p.parse_args(argv)

    prompt = args.prompt
    if args.prompt_file is not None:
        prompt = args.prompt_file.read_text(encoding="utf-8")
    if not prompt.strip():
        raise SystemExit("Either --prompt or --prompt-file must be provided and non-empty.")

    upfront_images = None
    if args.upfront_images_json is not None and args.upfront_images_json.is_file():
        upfront_images = json.loads(args.upfront_images_json.read_text(encoding="utf-8"))

    summary = run_pure_api_episode(
        mcp_url=args.mcp_url,
        prompt=prompt,
        output_dir=args.output,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        upfront_images=upfront_images,
        max_turns=args.max_turns,
        phase_subagent=args.phase_subagent,
        max_wall_seconds=args.max_wall_seconds,
        max_images_in_context=args.max_images_in_context,
        image_prune_trigger=args.image_prune_trigger,
        prompt_cache_key=args.prompt_cache_key,
        use_prompt_cache_key=not args.no_prompt_cache_key,
        request_timeout=args.request_timeout,
        max_retries=args.max_retries,
        stop_on_episode_over=not args.no_stop_on_episode_over,
        env_file=args.env_file,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
