"""Task-agnostic live observation MCP tool registration."""

from typing import Literal

from mcp.types import CallToolResult


def register_tools(server, memory, read_only):
    if getattr(memory, "ari_config", None) is not None and memory.ari_config.is_ari_active():
        from ari.adapters.robodojo.ari_mcp import register_ari_observation_tools
        register_ari_observation_tools(server, memory, read_only)
        return
    @server.tool(annotations=read_only)
    def observe(cameras: list[Literal["head", "wrist_l", "wrist_r"]] = ["head"],
                calibration: bool = False) -> CallToolResult:
        """Current RGB and measured fingertip TCP state; no simulation step or object ground truth.

        Set calibration=true initially for camera ray/plane calculations. World z is height in meters.
        Reuse fixed head calibration; moving wrist extrinsics need refreshing after movement.
        """
        memory.audit("observe", dict(cameras=cameras, calibration=calibration), dict(step=memory.state()["step"]))
        return memory.observation(cameras, calibration=calibration)
