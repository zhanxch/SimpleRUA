"""Authoritative ARI protocol schemas, enums, and GT-free compliance auditors.

Shared across all ARI adapters (LIBERO, RoboDojo, RoboCasa365, Mind2Act, RUIBench)
and all upper-layer research projects (RoboPraxis, CaV, Exp2Model).
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

ARI_CONTRACT_VERSION = "1.0"
ARI_MANIFEST_SCHEMA = "ari.manifest.v1"
ARI_RECEIPT_SCHEMA = "ari.receipt.v1"
ARI_PROFILE_CORE = "ari.profile.core"
ARI_PROFILE_EXTENSION = "ari.profile.extension"

STOPPED_REASONS: frozenset[str] = frozenset(
    {
        "converged",
        "completed",
        "released",
        "holding_verified",
        "holding_no_lift",
        "closed_empty_aborted",
        "slipped_during_lift",
        "contact_stall",
        "workspace_boundary",
        "tracking_error_abort",
        "ik_rejected",
        "validation_error",
        "max_steps",
        "step_limit_reached",
        "episode_success",
        "episode_over",
    }
)

GRIPPER_STATES: frozenset[str] = frozenset(
    {
        "open",
        "opening_in_progress",
        "closing_in_progress",
        "closed_empty",
        "holding_object",
    }
)

GRASP_STATUSES: frozenset[str] = frozenset(
    {
        "none",
        "open",
        "holding_verified",
        "holding_no_lift",
        "holding_proxy",
        "closed_empty",
        "closed_empty_aborted",
        "slipped_during_lift",
    }
)

REJECTION_FAILURE_MODES: frozenset[str] = frozenset(
    {
        "IK_BRANCH_FLIP",
        "IK_UNREACHABLE",
        "IK_SMOOTH_OVERSHOOT",
        "TRACKING_ERROR_ABORT",
        "WORKSPACE_BOUNDARY",
        "TOOL_DISABLED",
        "VALIDATION_ERROR",
    }
)

FORBIDDEN_GT_KEYS: frozenset[str] = frozenset(
    {
        "object_poses",
        "object-state",
        "gt_pose",
        "gt_poses",
        "bddl_state",
        "sim_state_gt",
        "object_states_gt",
        "ground_truth_state",
        "gt_object_poses",
        "oracle_state",
        "sim_gt",
    }
)

FORBIDDEN_IMPORT_PREFIXES: tuple[str, ...] = (
    "openrsi",
    "qwenrua",
    "sam",
    "segment_anything",
    "vla",
    "torch",
    "transformers",
    "cross_bench",
    "roboexperience",
)


def assert_gt_free(payload: Any, *, path: str = "$") -> None:
    """Recursively assert that no forbidden simulator ground-truth keys appear in payload."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            key_str = str(key)
            if key_str in FORBIDDEN_GT_KEYS:
                raise ValueError(f"Forbidden simulator GT key {key_str!r} found at {path}.{key_str}")
            assert_gt_free(value, path=f"{path}.{key_str}")
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            assert_gt_free(item, path=f"{path}[{idx}]")


def audit_adapter_source(
    source_path: str | Path,
    *,
    max_non_blank_loc: int = 800,
    forbidden_prefixes: tuple[str, ...] = FORBIDDEN_IMPORT_PREFIXES,
) -> dict[str, Any]:
    """Audit an ARI core adapter file for bounded LOC and zero forbidden imports."""
    path = Path(source_path)
    src = path.read_text(encoding="utf-8")
    non_blank = [line for line in src.splitlines() if line.strip()]
    tree = ast.parse(src, filename=str(path))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden_prefixes:
                    if alias.name == bad or alias.name.startswith(f"{bad}."):
                        violations.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            for bad in forbidden_prefixes:
                if node.module == bad or node.module.startswith(f"{bad}."):
                    violations.append(node.module)
    if len(non_blank) >= max_non_blank_loc:
        raise ValueError(
            f"Adapter {path.name} has {len(non_blank)} non-blank LOC (>= limit {max_non_blank_loc})"
        )
    if violations:
        raise ValueError(f"Adapter {path.name} has forbidden imports: {sorted(set(violations))}")
    return {
        "path": str(path),
        "non_blank_loc": len(non_blank),
        "forbidden_imports": [],
        "ok": True,
    }


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    """Validate an ari.manifest.v1 payload, returning a list of schema error strings."""
    errors: list[str] = []
    if not isinstance(manifest, dict):
        return ["manifest must be a dict"]
    schema_val = manifest.get("schema_version") or manifest.get("schema")
    if schema_val != ARI_MANIFEST_SCHEMA:
        errors.append(f"schema_version must be {ARI_MANIFEST_SCHEMA!r}, got {schema_val!r}")
    for required_key in ("benchmark", "embodiment"):
        if not manifest.get(required_key):
            errors.append(f"missing required manifest field: {required_key}")
    try:
        assert_gt_free(manifest)
    except ValueError as exc:
        errors.append(str(exc))
    return errors


def build_manifest(
    *,
    benchmark: str,
    embodiment: str,
    arms: list[str],
    dof: int,
    control_freq_hz: int | float,
    jaw_span_m: float,
    workspace_bounds: dict[str, list[float]],
    cameras: list[str],
    modalities: list[str],
    primitives: list[str],
    profile: str = ARI_PROFILE_CORE,
    agent_track_compliant: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a standardized, GT-free `ari.manifest.v1` embodiment contract."""
    manifest: dict[str, Any] = {
        "schema_version": ARI_MANIFEST_SCHEMA,
        "profile": profile,
        "agent_track_compliant": bool(agent_track_compliant),
        "benchmark": str(benchmark),
        "embodiment": str(embodiment),
        "arms": list(arms),
        "dof": int(dof),
        "control_freq_hz": control_freq_hz,
        "jaw_span_m": float(jaw_span_m),
        "workspace_bounds": {axis: list(bounds) for axis, bounds in workspace_bounds.items()},
        "cameras": list(cameras),
        "modalities": list(modalities),
        "primitives": list(primitives),
    }
    if extra:
        manifest.update(extra)
    assert_gt_free(manifest)
    return manifest


def normalize_receipt(
    raw: dict[str, Any],
    *,
    benchmark: str,
    tool: str,
    profile: str = ARI_PROFILE_CORE,
) -> dict[str, Any]:
    """Normalize any adapter receipt dialect (`ari.receipt.v1`, `ari.receipt/v1`, LIBERO/RoboCasa/Mind2Act) onto canonical `ari.receipt.v1`."""
    rec = dict(raw)
    rec["schema_version"] = ARI_RECEIPT_SCHEMA
    rec.setdefault("profile", profile)
    rec.setdefault("benchmark", str(benchmark))
    rec.setdefault("tool", str(tool))
    if "ok" not in rec:
        rej = rec.get("rejection_failure_mode")
        tier = rec.get("tier")
        rec["ok"] = (rej is None) and (tier != "blocked")
    if "rejection_failure_mode" not in rec:
        rec["rejection_failure_mode"] = None
    assert_gt_free(rec)
    return rec


def audit_task_agnostic_source(source_path: str | Path) -> dict[str, Any]:
    """Audit a core adapter Python file for task-identity branching (RoboDojo Agent Track Section 4 check)."""
    path = Path(source_path)
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    task_branches: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            left = ast.unparse(node.left) if hasattr(ast, "unparse") else ""
            if left in {"task", "memory.task", "self.task", "args.task"} or left.endswith(".task"):
                for comp in node.comparators:
                    if isinstance(comp, ast.Constant) and isinstance(comp.value, str):
                        task_branches.append((node.lineno, f"{left} == {comp.value!r}"))
    return {
        "path": str(path),
        "task_branches": task_branches,
        "ok": len(task_branches) == 0,
    }


def validate_receipt(receipt: dict[str, Any]) -> list[str]:
    """Validate an ari.receipt.v1 payload (core contract + optional extension blocks)."""
    errors: list[str] = []
    if not isinstance(receipt, dict):
        return ["receipt must be a dict"]
    schema_val = receipt.get("schema_version") or receipt.get("schema")
    if schema_val != ARI_RECEIPT_SCHEMA:
        errors.append(f"schema_version must be {ARI_RECEIPT_SCHEMA!r}, got {schema_val!r}")
    if "tool" not in receipt:
        errors.append("missing required receipt field: tool")
    if "ok" in receipt and not isinstance(receipt["ok"], bool):
        errors.append("receipt field 'ok' must be bool")
    rej = receipt.get("rejection_failure_mode")
    if rej is not None and rej not in REJECTION_FAILURE_MODES:
        errors.append(f"unknown rejection_failure_mode: {rej!r}")
    grasp = receipt.get("grasp_status")
    if isinstance(grasp, dict):
        st = grasp.get("status")
        if st is not None and st not in GRASP_STATUSES:
            errors.append(f"unknown grasp_status.status: {st!r}")
    elif isinstance(grasp, str) and grasp not in GRASP_STATUSES:
        errors.append(f"unknown grasp_status: {grasp!r}")
    try:
        assert_gt_free(receipt)
    except ValueError as exc:
        errors.append(str(exc))
    return errors
