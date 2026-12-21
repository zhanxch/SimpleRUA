"""Pure ARI RoboDojo MCP server composition (observations + motion + guardrails)."""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path

try:
    from mcp.server import MCPServer as _MCPServerClass
except ImportError:  # PyPI mcp>=1.2 (v1 SDK) exposes FastMCP
    from mcp.server.fastmcp import FastMCP as _MCPServerClass
from mcp.types import ToolAnnotations

from ari.adapters.robodojo.ari_mcp import RoboDojoARIConfig, V3ARIConfig, add_v3_ari_arguments, attach_ari_runtime
from ari.adapters.robodojo.mcp import motion, observations
from ari.adapters.robodojo.mcp.session import EpisodeMemory


def build_streamable_http_app(server, *, json_response: bool = True):
    """Build the ASGI streamable HTTP app across both MCP v1 (FastMCP) and v2 (MCPServer)."""
    sig = inspect.signature(server.streamable_http_app)
    if "json_response" in sig.parameters:
        return server.streamable_http_app(json_response=json_response)
    settings = getattr(server, "settings", None)
    if settings is not None and hasattr(settings, "json_response"):
        settings.json_response = json_response
    return server.streamable_http_app()


def create_server(memory: EpisodeMemory, ari_config: RoboDojoARIConfig | None = None):
    cfg = ari_config if ari_config is not None else RoboDojoARIConfig.from_flags(ari_mode="ari_v2", no_rag=True)
    attach_ari_runtime(memory, cfg)
    init_kwargs: dict[str, object] = {
        "instructions": (
            f"ARI RoboDojo interface (ari_mode={cfg.ari_mode}, "
            f"require_plan={cfg.require_plan}, guardrails={cfg.guardrails}, "
            f"obs_reuse={cfg.obs_reuse}, compliant={cfg.agent_track_compliant}). "
            "Observe first (step-0 returns ari.manifest.v1), use measure_geometry for calibrated RGB 3D grounding, "
            "and execute short verifiable chunks returning standardized ari.receipt.v1 causal receipts."
        ),
    }
    init_sig = inspect.signature(_MCPServerClass.__init__)
    if "json_response" in init_sig.parameters:
        init_kwargs["json_response"] = True
    server = _MCPServerClass("ARI-RoboDojo", **init_kwargs)
    read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    observations.register_tools(server, memory, read_only)
    motion.register_tools(server, memory, read_only)
    return server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", default="stack_blocks")
    parser.add_argument("--port", type=int, default=8773)
    parser.add_argument("--controller", choices=["tcp", "delta"], default="delta")
    add_v3_ari_arguments(parser)
    args = parser.parse_args()
    ari_cfg = RoboDojoARIConfig.from_flags(
        ari_mode=args.ari_mode,
        require_plan=args.require_plan,
        guardrails=args.guardrails,
        obs_reuse=args.obs_reuse,
        no_rag=True,
    )
    memory = EpisodeMemory(
        bank=None,
        data=None,
        workspace=args.workspace,
        output=args.output,
        task=args.task,
        no_rag=True,
        controller=args.controller,
    )
    import uvicorn
    app = build_streamable_http_app(create_server(memory, ari_config=ari_cfg), json_response=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
