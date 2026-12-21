"""Self-contained local Codex CLI MCP runner for SimpleRUA.

Spawns one isolated, ephemeral `codex exec` process per episode with all built-in
non-MCP tools disabled (no shell, web search, browser, plugins, memories, or
multi-agent tools) and mounts only the local SimpleRUA 8-tool Streamable HTTP
MCP server (`http://127.0.0.1:<port>/mcp`).

Authentication modes (zero secrets written to disk or logs):
  1. API key in environment (`OPENAI_API_KEY` or configured `api_key_env`), with
     optional custom endpoint (`OPENAI_BASE_URL` or configured `api_base_url_env`).
  2. Existing authenticated Codex CLI home (`RUI_CODEX_HOME`, `CODEX_HOME`, or
     `~/.codex`).
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any


DISABLED_FEATURES: tuple[str, ...] = (
    "shell_tool",
    "unified_exec",
    "multi_agent",
    "multi_agent_v2",
    "apps",
    "plugins",
    "browser_use",
    "in_app_browser",
    "computer_use",
    "image_generation",
    "memories",
    "goals",
    "view_image",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_codex_bin(codex_bin: str | None = None) -> str:
    """Resolve the Codex CLI executable path."""
    candidates = [
        codex_bin,
        os.environ.get("RUI_CODEX_BIN"),
        os.environ.get("CODEX_BIN"),
        "codex",
        str(Path.home() / ".local" / "bin" / "codex"),
    ]
    for raw in candidates:
        if not raw:
            continue
        text = str(raw).strip()
        if not text:
            continue
        resolved = shutil.which(text)
        if resolved:
            return resolved
        path = Path(text).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    raise FileNotFoundError(
        "Codex CLI executable not found. Install `@openai/codex` "
        "(e.g. `npm install -g @openai/codex`) or set `RUI_CODEX_BIN`."
    )


def _compact_images(obj: Any, *, include_b64: bool = False) -> Any:
    """Compact inline base64 image blobs into deterministic metadata placeholders."""
    if include_b64:
        return obj
    if isinstance(obj, dict):
        if obj.get("type") == "image" and isinstance(obj.get("data"), str) and len(obj["data"]) > 256:
            raw_b64 = obj["data"]
            try:
                raw_bytes = base64.b64decode(raw_b64, validate=False)
                n_bytes = len(raw_bytes)
                sha = hashlib.sha256(raw_bytes).hexdigest()
            except Exception:
                n_bytes = len(raw_b64)
                sha = hashlib.sha256(raw_b64.encode("utf-8", errors="ignore")).hexdigest()
            return {
                "type": "image",
                "mimeType": obj.get("mimeType", "image/png"),
                "omitted_b64": True,
                "bytes": n_bytes,
                "sha256": sha,
            }
        return {k: _compact_images(v, include_b64=include_b64) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_compact_images(x, include_b64=include_b64) for x in obj]
    if isinstance(obj, str):
        if obj.startswith("data:image/") and ";base64," in obj:
            header, b64_part = obj.split(";base64,", 1)
            mime = header[len("data:") :]
            sha = hashlib.sha256(b64_part.encode("ascii", errors="ignore")).hexdigest()[:16]
            return f"<omitted_b64:mime={mime},b64_chars={len(b64_part)},sha256={sha}>"
        if len(obj) > 2048 and ("iVBORw0KGgo" in obj or "/9j/" in obj or "data:image/" in obj):
            s_strip = obj.strip()
            if s_strip.startswith(("{", "[")):
                try:
                    parsed = json.loads(s_strip)
                    compacted = _compact_images(parsed, include_b64=include_b64)
                    return json.dumps(compacted, ensure_ascii=False, separators=(",", ":"))
                except Exception:
                    pass
    return obj


def _build_codex_command(
    *,
    codex_bin: str,
    ws_dir: Path,
    ans_path: Path,
    mcp_url: str,
    model: str,
    reasoning_effort: str,
    mcp_tool_timeout_sec: int,
    base_url: str | None,
    api_key_env: str | None,
    use_api_key_auth: bool,
) -> list[str]:
    cmd = [
        codex_bin,
        "--no-daemon",
        "exec",
        "--ignore-user-config",
        "--ignore-rules",
        "--ephemeral",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "--model",
        model,
        "--cd",
        str(ws_dir),
        "-c",
        f"model_reasoning_effort={json.dumps(reasoning_effort)}",
        "-c",
        'approval_policy="never"',
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        "skills.max_context_tokens=1",
        "-c",
        'web_search="disabled"',
        "-c",
        "suppress_unstable_features_warning=true",
        "-c",
        "features.respect_system_proxy=true",
        "-c",
        "features.code_mode=true",
        "-c",
        "features.code_mode_host=true",
    ]
    if base_url:
        key_env_name = api_key_env or "OPENAI_API_KEY"
        cmd += [
            "-c",
            'model_provider="custom"',
            "-c",
            'model_providers.custom.name="custom"',
            "-c",
            f"model_providers.custom.base_url={json.dumps(base_url)}",
            "-c",
            'model_providers.custom.wire_api="responses"',
            "-c",
            "model_providers.custom.supports_websockets=false",
            "-c",
            f"model_providers.custom.env_key={json.dumps(key_env_name)}",
        ]
    elif use_api_key_auth and api_key_env and api_key_env != "OPENAI_API_KEY":
        cmd += [
            "-c",
            'model_provider="openai"',
            "-c",
            f"model_providers.openai.env_key={json.dumps(api_key_env)}",
        ]
    for feat in DISABLED_FEATURES:
        cmd += ["-c", f"features.{feat}=false"]
    cmd += [
        "-c",
        f"mcp_servers.rui.url={json.dumps(mcp_url)}",
        "-c",
        f"mcp_servers.rui.tool_timeout_sec={int(mcp_tool_timeout_sec)}",
        "-c",
        'mcp_servers.rui.default_tools_approval_mode="approve"',
        "--output-last-message",
        str(ans_path),
        "--json",
        "-",
    ]
    return cmd


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.terminate()
        except Exception:
            return
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=3.0)
        except Exception:
            pass


def run_codex_episode(
    *,
    mcp_url: str,
    prompt: str,
    system_prompt: str,
    output_dir: Path,
    model: str = "gpt-6.3-astra",
    reasoning_effort: str = "xhigh",
    max_wall_seconds: float = 7200.0,
    mcp_tool_timeout_sec: int = 600,
    codex_bin: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = "OPENAI_API_KEY",
    task_name: str = "episode",
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Run one SimpleRUA episode locally via isolated `codex exec` over Streamable HTTP MCP."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_bin = resolve_codex_bin(codex_bin)
    include_b64 = os.environ.get("RAW_API_LOG_INCLUDE_IMAGES", "").strip() == "1"

    key_env_name = str(api_key_env).strip() if api_key_env else "OPENAI_API_KEY"
    has_api_key = bool(os.environ.get(key_env_name, "").strip())
    clean_base_url = str(base_url).strip() if base_url else None
    if clean_base_url and not has_api_key:
        raise RuntimeError(
            f"{key_env_name} is required when a custom API base URL ({clean_base_url}) is configured."
        )

    codex_home_override = (os.environ.get("RUI_CODEX_HOME") or os.environ.get("CODEX_HOME") or "").strip()
    ws_dir = Path(tempfile.mkdtemp(prefix="simplerua_codex_ws_"))
    ephemeral_home: Path | None = None
    ans_path = output_dir / "last_message.txt"
    stderr_path = output_dir / "codex-stderr.log"
    events_path = output_dir / "codex-events.jsonl"

    env = dict(os.environ)
    env["NO_PROXY"] = (
        f"127.0.0.1,localhost,{env['NO_PROXY']}" if env.get("NO_PROXY") else "127.0.0.1,localhost"
    )
    env["no_proxy"] = env["NO_PROXY"]
    if has_api_key:
        # Isolate ephemeral CODEX_HOME so API-key runs do not read host auth.json/config.toml.
        ephemeral_home = Path(tempfile.mkdtemp(prefix="simplerua_codex_home_"))
        env["CODEX_HOME"] = str(ephemeral_home)
    elif codex_home_override:
        env["CODEX_HOME"] = codex_home_override

    cmd = _build_codex_command(
        codex_bin=resolved_bin,
        ws_dir=ws_dir,
        ans_path=ans_path,
        mcp_url=mcp_url,
        model=model,
        reasoning_effort=reasoning_effort,
        mcp_tool_timeout_sec=mcp_tool_timeout_sec,
        base_url=clean_base_url,
        api_key_env=key_env_name,
        use_api_key_auth=has_api_key,
    )

    combined_prompt = f"{system_prompt.strip()}\n\n{prompt.strip()}\n" if system_prompt.strip() else f"{prompt.strip()}\n"
    t0 = time.monotonic()
    events: list[dict[str, Any]] = []
    usage: dict[str, int] = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
    }
    turns = 0
    tool_calls = 0
    final_text = ""
    turn_error: str | None = None
    returncode: int | None = None
    status = "done"

    proc: subprocess.Popen[str] | None = None
    stop_watcher_done = threading.Event()

    def _watch_limits(p: subprocess.Popen[str]) -> None:
        stop_seen_at: float | None = None
        while not stop_watcher_done.wait(0.5):
            if p.poll() is not None:
                return
            if stop_event is not None and stop_event.is_set():
                if stop_seen_at is None:
                    stop_seen_at = time.monotonic()
                elif time.monotonic() - stop_seen_at >= 15.0:
                    _terminate_process_group(p)
                    return
            elif time.monotonic() - t0 > max_wall_seconds + 30.0:
                _terminate_process_group(p)
                return

    try:
        with stderr_path.open("w", encoding="utf-8") as stderr_f, events_path.open("w", encoding="utf-8") as ev_f:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_f,
                text=True,
                bufsize=1,
                env=env,
                start_new_session=True,
            )
            watcher = threading.Thread(target=_watch_limits, args=(proc,), daemon=True)
            watcher.start()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(combined_prompt)
                proc.stdin.close()
            except BrokenPipeError:
                pass

            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    ev = {"type": "raw_stdout", "text": line[:1000]}
                sanitized = _compact_images(ev, include_b64=include_b64)
                events.append(sanitized)
                ev_f.write(json.dumps(sanitized, ensure_ascii=False) + "\n")
                ev_f.flush()

                ev_type = str(ev.get("type") or "")
                if ev_type == "turn.completed":
                    turns += 1
                    u = ev.get("usage")
                    if isinstance(u, dict):
                        for k in usage:
                            if isinstance(u.get(k), (int, float)):
                                usage[k] += int(u[k])
                elif ev_type == "item.completed":
                    item = ev.get("item") or {}
                    item_type = str(item.get("type") or "")
                    if item_type == "mcp_tool_call":
                        tool_calls += 1
                    elif item_type == "agent_message":
                        txt = str(item.get("text") or "").strip()
                        if txt:
                            final_text = txt
                elif ev_type == "turn.failed":
                    err_obj = ev.get("error") or ev.get("message") or "turn.failed"
                    turn_error = f"CodexTurnFailed: {err_obj}"

            returncode = proc.wait()
            stop_watcher_done.set()
            watcher.join(timeout=2.0)

        if ans_path.is_file():
            disk_text = ans_path.read_text(encoding="utf-8", errors="replace").strip()
            if disk_text:
                final_text = disk_text

        elapsed = time.monotonic() - t0
        cancelled = stop_event is not None and stop_event.is_set()
        if cancelled:
            status = "cancelled"
        elif turn_error is not None:
            status = "error"
        elif returncode not in (0, None):
            stderr_tail = ""
            if stderr_path.is_file():
                stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1200:].strip()
            turn_error = f"CodexExited(rc={returncode}): {stderr_tail}".strip()
            status = "error"

        qa_record = {
            "schema": "raw_api_qa.v1",
            "timestamp_utc": _utc_now(),
            "transport": "codex_cli_mcp",
            "task_name": task_name,
            "ok": status in ("done", "cancelled"),
            "status": status,
            "latency_s": round(elapsed, 3),
            "request": {
                "model": model,
                "reasoning_effort": reasoning_effort,
                "mcp_url": mcp_url,
                "base_url": clean_base_url,
                "system_prompt": system_prompt,
                "user_prompt": prompt,
            },
            "response": {
                "final_text": final_text,
                "turns": turns,
                "tool_calls": tool_calls,
                "usage": usage,
                "returncode": returncode,
                "events_count": len(events),
            },
            "error": turn_error,
        }
        with (output_dir / "api-raw-qa.jsonl").open("a", encoding="utf-8") as qf:
            qf.write(json.dumps(qa_record, ensure_ascii=False) + "\n")

        (output_dir / "messages.json").write_text(
            json.dumps(
                {
                    "transport": "codex_cli_mcp",
                    "model": model,
                    "reasoning_effort": reasoning_effort,
                    "system_prompt": system_prompt,
                    "user_prompt": prompt,
                    "final_text": final_text,
                    "events": events,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        if status == "error" and not cancelled:
            raise RuntimeError(turn_error or f"Codex CLI failed (rc={returncode})")

        return {
            "harness": "codex_cli_mcp",
            "model": model,
            "reasoning_effort": reasoning_effort,
            "turns": turns,
            "tool_calls": tool_calls,
            "usage": usage,
            "wall_seconds": round(elapsed, 3),
            "final_text": final_text,
            "status": status,
        }
    finally:
        stop_watcher_done.set()
        if proc is not None and proc.poll() is None:
            _terminate_process_group(proc)
        shutil.rmtree(ws_dir, ignore_errors=True)
        if ephemeral_home is not None:
            shutil.rmtree(ephemeral_home, ignore_errors=True)
