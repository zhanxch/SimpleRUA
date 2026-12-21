"""ARI (Agent-Robot Interface) — Normative physical execution contract & cross-embodiment adapters."""
from __future__ import annotations

from ari.core.schemas import (
    ARI_CONTRACT_VERSION,
    ARI_MANIFEST_SCHEMA,
    ARI_PROFILE_CORE,
    ARI_PROFILE_EXTENSION,
    ARI_RECEIPT_SCHEMA,
    FORBIDDEN_GT_KEYS,
    FORBIDDEN_IMPORT_PREFIXES,
    GRASP_STATUSES,
    GRIPPER_STATES,
    REJECTION_FAILURE_MODES,
    normalize_receipt,
    validate_manifest,
    validate_receipt,
)

__version__ = "1.2.7"

__all__ = [
    "__version__",
    "ARI_CONTRACT_VERSION",
    "ARI_MANIFEST_SCHEMA",
    "ARI_PROFILE_CORE",
    "ARI_PROFILE_EXTENSION",
    "ARI_RECEIPT_SCHEMA",
    "FORBIDDEN_GT_KEYS",
    "FORBIDDEN_IMPORT_PREFIXES",
    "GRASP_STATUSES",
    "GRIPPER_STATES",
    "REJECTION_FAILURE_MODES",
    "normalize_receipt",
    "validate_manifest",
    "validate_receipt",
]
