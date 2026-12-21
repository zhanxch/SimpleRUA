"""Offline unit tests for ari.core schemas, GT-free auditors, and geometry grounding primitives."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from ari.core.geometry import (
    estimate_planar_transform,
    locate_3d_epipolar,
    project_3d_to_2d,
    ray_plane_intersection,
    triangulate_two_views,
)
from ari.core.schemas import (
    ARI_MANIFEST_SCHEMA,
    ARI_PROFILE_CORE,
    ARI_PROFILE_EXTENSION,
    ARI_RECEIPT_SCHEMA,
    assert_gt_free,
    audit_adapter_source,
    audit_task_agnostic_source,
    build_manifest,
    normalize_receipt,
    validate_manifest,
    validate_receipt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestARICoreSchemas(unittest.TestCase):
    def test_manifest_validation_and_gt_guard(self):
        good = {
            "schema_version": ARI_MANIFEST_SCHEMA,
            "benchmark": "LIBERO-PRO",
            "embodiment": "franka_panda_7dof",
            "arms": ["arm0"],
        }
        self.assertEqual(validate_manifest(good), [])

        bad = dict(good, object_poses={"bowl": [0.1, 0.2, 0.9]})
        errs = validate_manifest(bad)
        self.assertTrue(any("object_poses" in e for e in errs))

        with self.assertRaises(ValueError):
            assert_gt_free({"nested": [{"bddl_state": True}]})

    def test_receipt_validation(self):
        good = {
            "schema_version": ARI_RECEIPT_SCHEMA,
            "tool": "grasp_and_verify",
            "ok": True,
            "grasp_status": {"holding": True, "status": "holding_verified", "settled_width_m": 0.045},
            "rejection_failure_mode": None,
        }
        self.assertEqual(validate_receipt(good), [])

        bad = dict(good, rejection_failure_mode="NOT_A_VALID_CODE")
        self.assertTrue(len(validate_receipt(bad)) > 0)

        # Normalize legacy RUIBench dialect (`ari.receipt/v1`) and verify canonical validation
        norm = normalize_receipt(
            {"schema": "ari.receipt/v1", "tier": "blocked", "rejection_failure_mode": "VALIDATION_ERROR"},
            benchmark="RUIBench",
            tool="ari_guarded_pick",
            profile=ARI_PROFILE_EXTENSION,
        )
        self.assertEqual(norm["schema_version"], ARI_RECEIPT_SCHEMA)
        self.assertFalse(norm["ok"])
        self.assertEqual(validate_receipt(norm), [])

    def test_build_manifest_and_task_agnostic_audit(self):
        m = build_manifest(
            benchmark="RoboDojo",
            embodiment="arx_x5_dual_arm_14dof",
            arms=["left", "right"],
            dof=14,
            control_freq_hz=25,
            jaw_span_m=0.088,
            workspace_bounds={"x": [-0.65, 0.65], "y": [-0.45, 0.45], "z": [0.72, 1.35]},
            cameras=["head", "wrist_l", "wrist_r"],
            modalities=["rgb", "proprioception"],
            primitives=["observe", "measure_geometry", "execute_chunk", "execute_joint_hold"],
            profile=ARI_PROFILE_CORE,
            agent_track_compliant=True,
        )
        self.assertEqual(validate_manifest(m), [])
        self.assertTrue(m["agent_track_compliant"])

        for rel in (
            "ari/adapters/robodojo/x5_embodiment.py",
            "ari/adapters/robodojo/episode_api.py",
            "ari/adapters/robodojo/ari_guardrails.py",
            "ari/adapters/robodojo/ari_primitives.py",
        ):
            res = audit_task_agnostic_source(REPO_ROOT / rel)
            self.assertTrue(res["ok"], f"Unexpected task branching in {rel}: {res['task_branches']}")

    def test_core_adapters_have_zero_forbidden_imports(self):
        for rel, limit in (
            ("ari/adapters/robodojo/ari_guardrails.py", 1100),
            ("ari/adapters/robodojo/ari_primitives.py", 1100),
            ("ari/adapters/robodojo/ari_mcp.py", 1200),
            ("ari/adapters/robodojo/kinematics.py", 600),
        ):
            audit = audit_adapter_source(REPO_ROOT / rel, max_non_blank_loc=limit)
            self.assertTrue(audit["ok"], f"Audit failed for {rel}: {audit}")


class TestARIGeometryPrimitives(unittest.TestCase):
    def _make_cam(self, pos: list[float], target: list[float]) -> tuple[np.ndarray, np.ndarray]:
        K = np.array([[400.0, 0.0, 200.0], [0.0, 400.0, 200.0], [0.0, 0.0, 1.0]], dtype=float)
        o = np.asarray(pos, dtype=float)
        z_axis = np.asarray(target, dtype=float) - o
        z_axis /= np.linalg.norm(z_axis)
        up = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(z_axis, up))) > 0.99:
            up = np.array([0.0, 1.0, 0.0])
        x_axis = np.cross(z_axis, up)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        T_wc = np.eye(4, dtype=float)
        T_wc[:3, 0] = x_axis
        T_wc[:3, 1] = y_axis
        T_wc[:3, 2] = z_axis
        T_wc[:3, 3] = o
        return K, T_wc

    def test_project_and_ray_plane_roundtrip(self):
        K, T_wc = self._make_cam([0.0, -0.8, 1.6], [0.0, 0.0, 0.9])
        pt = np.array([0.12, -0.05, 0.90])
        proj = project_3d_to_2d(pt, K, T_wc, image_size=(400, 400))
        self.assertTrue(proj["visible"])
        hit = ray_plane_intersection(proj["u"], proj["v"], K, T_wc, plane_z=0.90)
        np.testing.assert_allclose(hit["world_xyz"], pt, atol=1e-3)

    def test_triangulate_two_views_exact(self):
        pt = np.array([0.15, 0.08, 1.02])
        K1, T1 = self._make_cam([-0.6, -0.6, 1.6], [0.0, 0.0, 0.95])
        K2, T2 = self._make_cam([0.6, -0.5, 1.5], [0.0, 0.0, 0.95])
        p1 = project_3d_to_2d(pt, K1, T1, image_size=(400, 400))
        p2 = project_3d_to_2d(pt, K2, T2, image_size=(400, 400))
        tri = triangulate_two_views(p1["u"], p1["v"], K1, T1, p2["u"], p2["v"], K2, T2)
        np.testing.assert_allclose(tri["world_xyz"], pt, atol=2e-3)
        self.assertLess(tri["ray_gap_m"], 2e-3)
        self.assertLess(tri["reproj_err_px"][0], 0.5)
        self.assertLess(tri["reproj_err_px"][1], 0.5)

    def test_estimate_planar_transform_exact_rigid(self):
        src = np.array([[0.0, 0.0], [0.10, 0.0], [0.05, 0.08]], dtype=float)
        theta = np.radians(37.5)
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        src_c = src.mean(axis=0)
        shift = np.array([-0.06, 0.04])
        dst = ((src - src_c) @ R.T) + src_c + shift
        res = estimate_planar_transform(src, dst)
        self.assertEqual(res["num_pairs"], 3)
        np.testing.assert_allclose(res["translation_xy_m"], shift, atol=1e-4)
        self.assertAlmostEqual(res["rotation_deg"], 37.5, places=2)
        self.assertLess(res["rms_residual_m"], 1e-4)
        self.assertAlmostEqual(res["scale_ratio"], 1.0, places=3)

        with self.assertRaises(ValueError):
            estimate_planar_transform([[0.0, 0.0]], [[0.1, 0.1]])

    def test_robodojo_default_modules_zero_hexashell_imports(self):
        for rel in (
            "ari/adapters/robodojo/kinematics.py",
            "ari/adapters/robodojo/episode_api.py",
            "ari/adapters/robodojo/rag_execution.py",
            "ari/adapters/robodojo/action_targets.py",
            "ari/adapters/robodojo/ari_mcp.py",
            "ari/adapters/robodojo/ari_guardrails.py",
            "ari/adapters/robodojo/ari_primitives.py",
            "ari/adapters/robodojo/rag_tasks.py",
        ):
            res = audit_adapter_source(
                REPO_ROOT / rel,
                max_non_blank_loc=1200,
                forbidden_prefixes=("hexashell", "roboexperience", "openrsi", "vla", "sam", "torch", "transformers"),
            )
            self.assertTrue(res["ok"], f"Forbidden import in {rel}")
            ta = audit_task_agnostic_source(REPO_ROOT / rel)
            if rel != "ari/adapters/robodojo/ari_mcp.py":
                self.assertTrue(ta["ok"], f"Unexpected task branch in {rel}: {ta['task_branches']}")

    def test_locate_3d_epipolar_synthetic_stereo(self):
        K1, T1 = self._make_cam([-0.4, -0.7, 1.5], [0.0, 0.0, 0.90])
        K2, T2 = self._make_cam([0.4, -0.7, 1.5], [0.0, 0.0, 0.90])
        rng = np.random.default_rng(42)
        img1 = rng.integers(30, 60, size=(400, 400, 3), dtype=np.uint8)
        img2 = rng.integers(30, 60, size=(400, 400, 3), dtype=np.uint8)
        # Render a distinct textured 3D target patch at known world_xyz in both calibrated views
        target = np.array([0.05, -0.02, 0.96], dtype=float)
        patch = rng.integers(80, 240, size=(19, 19, 3), dtype=np.uint8)
        p1 = project_3d_to_2d(target, K1, T1, image_size=(400, 400))
        p2 = project_3d_to_2d(target, K2, T2, image_size=(400, 400))
        u1, v1 = int(round(p1["u"])), int(round(p1["v"]))
        u2, v2 = int(round(p2["u"])), int(round(p2["v"]))
        img1[v1 - 9 : v1 + 10, u1 - 9 : u1 + 10] = patch
        img2[v2 - 9 : v2 + 10, u2 - 9 : u2 + 10] = patch

        loc = locate_3d_epipolar(img1, p1["u"], p1["v"], K1, T1, img2, K2, T2, z_min=0.75, z_max=1.20)
        np.testing.assert_allclose(loc["world_xyz"], target, atol=5e-3)
        self.assertGreater(loc["ncc_score"], 0.95)
        self.assertGreater(loc["confidence_margin"], 0.30)
        self.assertFalse(loc["low_texture_warning"])


if __name__ == "__main__":
    unittest.main()
