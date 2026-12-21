"""Reusable calibrated 2D<->3D Perception Grounding helpers (ARI Module 1).

Strictly GT-free, zero-VLA, zero-SAM3 geometric primitives driven purely by
calibrated camera intrinsics K and extrinsics T_world_cam (4x4 camera->world).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def project_3d_to_2d(
    world_xyz: np.ndarray | list[float],
    K: np.ndarray,
    T_world_cam: np.ndarray,
    *,
    image_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Project a 3D world point back onto 2D camera pixels for visual reprojection verification."""
    pt_w = np.asarray(world_xyz, dtype=float).reshape(3)
    K_mat = np.asarray(K, dtype=float).reshape(3, 3)
    T_wc = np.asarray(T_world_cam, dtype=float).reshape(4, 4)
    R_wc = T_wc[:3, :3]
    t_wc = T_wc[:3, 3]
    pt_c = R_wc.T @ (pt_w - t_wc)
    z_c = float(pt_c[2])
    if z_c <= 1e-6:
        return {"visible": False, "reason": "behind_camera", "depth_m": round(z_c, 5), "u": None, "v": None}
    uvw = K_mat @ pt_c
    u = float(uvw[0] / uvw[2])
    v = float(uvw[1] / uvw[2])
    in_bounds = True
    if image_size is not None:
        w, h = int(image_size[0]), int(image_size[1])
        in_bounds = (0.0 <= u < float(w)) and (0.0 <= v < float(h))
    return {
        "visible": in_bounds,
        "u": round(u, 2),
        "v": round(v, 2),
        "depth_m": round(z_c, 5),
        "in_bounds": in_bounds,
    }


def ray_plane_intersection(
    u: float,
    v: float,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    *,
    plane_z: float,
) -> dict[str, Any]:
    """Intersect a calibrated camera pixel ray (u, v) with horizontal plane z = plane_z."""
    K_mat = np.asarray(K, dtype=float).reshape(3, 3)
    T_wc = np.asarray(T_world_cam, dtype=float).reshape(4, 4)
    ray_cam = np.linalg.inv(K_mat) @ np.array([float(u), float(v), 1.0], dtype=float)
    ray_cam = ray_cam / max(float(np.linalg.norm(ray_cam)), 1e-12)
    origin_w = T_wc[:3, 3]
    dir_w = T_wc[:3, :3] @ ray_cam
    if abs(float(dir_w[2])) < 1e-7:
        raise ValueError("Camera ray is parallel to target horizontal plane")
    t = (float(plane_z) - float(origin_w[2])) / float(dir_w[2])
    if t <= 0.0:
        raise ValueError("Horizontal plane intersection lies behind camera")
    xyz = origin_w + t * dir_w
    return {
        "world_xyz": [round(float(x), 5) for x in xyz],
        "ray_distance_m": round(float(t), 5),
        "plane_z_m": round(float(plane_z), 5),
    }


def triangulate_two_views(
    u1: float,
    v1: float,
    K1: np.ndarray,
    T_world_cam1: np.ndarray,
    u2: float,
    v2: float,
    K2: np.ndarray,
    T_world_cam2: np.ndarray,
) -> dict[str, Any]:
    """Triangulate a 3D world point from two calibrated RGB views via closest-point midpoint of rays.

    Also returns epipolar ray distance (m) and 2D reprojection errors (px) for self-verification.
    """
    K1_m = np.asarray(K1, dtype=float).reshape(3, 3)
    K2_m = np.asarray(K2, dtype=float).reshape(3, 3)
    T1 = np.asarray(T_world_cam1, dtype=float).reshape(4, 4)
    T2 = np.asarray(T_world_cam2, dtype=float).reshape(4, 4)

    o1 = T1[:3, 3]
    o2 = T2[:3, 3]
    d1 = T1[:3, :3] @ (np.linalg.inv(K1_m) @ np.array([float(u1), float(v1), 1.0]))
    d2 = T2[:3, :3] @ (np.linalg.inv(K2_m) @ np.array([float(u2), float(v2), 1.0]))
    d1 = d1 / max(float(np.linalg.norm(d1)), 1e-12)
    d2 = d2 / max(float(np.linalg.norm(d2)), 1e-12)

    w0 = o1 - o2
    a = float(np.dot(d1, d1))
    b = float(np.dot(d1, d2))
    c = float(np.dot(d2, d2))
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-8:
        raise ValueError("Viewing rays are nearly parallel; two-view triangulation is ill-conditioned")

    s1 = (b * e - c * d) / denom
    s2 = (a * e - b * d) / denom
    if s1 <= 0.0 or s2 <= 0.0:
        raise ValueError("Triangulated intersection lies behind at least one camera")

    p1 = o1 + s1 * d1
    p2 = o2 + s2 * d2
    mid = 0.5 * (p1 + p2)
    ray_gap_m = float(np.linalg.norm(p1 - p2))

    reproj1 = project_3d_to_2d(mid, K1_m, T1)
    reproj2 = project_3d_to_2d(mid, K2_m, T2)
    err1 = float(np.hypot(reproj1["u"] - u1, reproj1["v"] - v1)) if reproj1["visible"] else None
    err2 = float(np.hypot(reproj2["u"] - u2, reproj2["v"] - v2)) if reproj2["visible"] else None
    return {
        "world_xyz": [round(float(x), 5) for x in mid],
        "ray_gap_m": round(ray_gap_m, 5),
        "reproj_err_px": [
            round(err1, 3) if err1 is not None else None,
            round(err2, 3) if err2 is not None else None,
        ],
    }


def estimate_planar_transform(
    src_points_xy: np.ndarray | list[list[float]],
    dst_points_xy: np.ndarray | list[list[float]],
) -> dict[str, Any]:
    """Exact 2D rigid-body Kabsch/Procrustes alignment from src_points_xy -> dst_points_xy.

    Maps N >= 2 corresponding planar points (x, y) on a horizontal surface to:
      - centroid translation [dx, dy] in meters
      - signed CCW rotation_deg about world +Z in [-180, 180]
      - per-point and RMS rigid alignment residuals in meters
      - spread scale_ratio (near 1.0 for valid rigid correspondences)
    Strictly analytical, task-agnostic ARI Module 1 primitive.
    """
    src = np.asarray(src_points_xy, dtype=float)
    dst = np.asarray(dst_points_xy, dtype=float)
    if src.ndim != 2 or dst.ndim != 2 or src.shape[1] < 2 or dst.shape[1] < 2:
        raise ValueError("src_points_xy and dst_points_xy must be 2D arrays with at least 2 columns (x, y)")
    src2 = src[:, :2]
    dst2 = dst[:, :2]
    if src2.shape[0] != dst2.shape[0] or src2.shape[0] < 2:
        raise ValueError("Need at least 2 paired (src, dst) planar points of equal length")
    if not (np.isfinite(src2).all() and np.isfinite(dst2).all()):
        raise ValueError("All planar points must be finite")

    src_c = src2.mean(axis=0)
    dst_c = dst2.mean(axis=0)
    P = src2 - src_c
    Q = dst2 - dst_c

    src_spread = float(np.sqrt(np.mean(np.sum(P * P, axis=1))))
    dst_spread = float(np.sqrt(np.mean(np.sum(Q * Q, axis=1))))
    if src_spread < 1e-6 or dst_spread < 1e-6:
        raise ValueError("Planar landmarks are degenerate (points coincide)")

    # Exact 2D proper rotation (det = +1) maximizing sum_i Q_i . (R P_i)
    c_val = float(np.sum(P[:, 0] * Q[:, 0] + P[:, 1] * Q[:, 1]))
    s_val = float(np.sum(P[:, 0] * Q[:, 1] - P[:, 1] * Q[:, 0]))
    theta_rad = float(np.arctan2(s_val, c_val))
    theta_deg = float(np.degrees(theta_rad))
    cos_t = float(np.cos(theta_rad))
    sin_t = float(np.sin(theta_rad))
    R2 = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=float)

    transformed = (P @ R2.T) + dst_c
    residuals = np.linalg.norm(transformed - dst2, axis=1)
    rms_res = float(np.sqrt(np.mean(residuals * residuals)))
    max_res = float(np.max(residuals))
    trans = dst_c - src_c

    return {
        "num_pairs": int(src2.shape[0]),
        "src_centroid_xy": [round(float(src_c[0]), 5), round(float(src_c[1]), 5)],
        "dst_centroid_xy": [round(float(dst_c[0]), 5), round(float(dst_c[1]), 5)],
        "translation_xy_m": [round(float(trans[0]), 5), round(float(trans[1]), 5)],
        "translation_norm_m": round(float(np.linalg.norm(trans)), 5),
        "rotation_deg": round(theta_deg, 3),
        "rms_residual_m": round(rms_res, 5),
        "max_residual_m": round(max_res, 5),
        "point_residuals_m": [round(float(r), 5) for r in residuals],
        "scale_ratio": round(dst_spread / src_spread, 4),
    }


def _extract_patch(img: np.ndarray, u: float, v: float, radius: int) -> np.ndarray | None:
    h, w = img.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if ui < radius or ui >= w - radius or vi < radius or vi >= h - radius:
        return None
    return img[vi - radius : vi + radius + 1, ui - radius : ui + radius + 1].astype(np.float32)


def _ncc_at_warped_points(
    ref_patch: np.ndarray,
    img2: np.ndarray,
    us: np.ndarray,
    vs: np.ndarray,
    du_grid: np.ndarray,
    dv_grid: np.ndarray,
) -> np.ndarray:
    """Vectorized RGB NCC between ref_patch and affine-warped patches centered at (us, vs) in img2."""
    ref_flat = ref_patch.reshape(-1).astype(np.float32)
    ref_zero = ref_flat - float(ref_flat.mean())
    ref_norm = float(np.linalg.norm(ref_zero))
    if ref_norm < 1e-5:
        return np.full(len(us), -1.0, dtype=np.float32)
    ref_unit = ref_zero / ref_norm

    h2, w2 = img2.shape[:2]
    n = len(us)
    if n == 0:
        return np.empty(0, dtype=np.float32)

    u_samp = np.rint(us[:, None] + du_grid[None, :]).astype(np.int32)
    v_samp = np.rint(vs[:, None] + dv_grid[None, :]).astype(np.int32)
    valid = (u_samp >= 0) & (u_samp < w2) & (v_samp >= 0) & (v_samp < h2)
    row_ok = np.all(valid, axis=1)
    scores = np.full(n, -1.0, dtype=np.float32)
    if not np.any(row_ok):
        return scores

    ok_idx = np.nonzero(row_ok)[0]
    patches = img2[v_samp[ok_idx], u_samp[ok_idx]].astype(np.float32).reshape(len(ok_idx), -1)
    patches -= patches.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(patches, axis=1)
    nz = norms > 1e-5
    if np.any(nz):
        scores[ok_idx[nz]] = (patches[nz] @ ref_unit) / norms[nz]
    return scores


def locate_3d_epipolar(
    img1_rgb: np.ndarray,
    u1: float,
    v1: float,
    K1: np.ndarray,
    T_world_cam1: np.ndarray,
    img2_rgb: np.ndarray,
    K2: np.ndarray,
    T_world_cam2: np.ndarray,
    *,
    z_min: float = 0.70,
    z_max: float = 1.32,
    t_min: float = 0.12,
    t_max: float = 2.00,
    num_samples: int = 240,
    patch_radius: int = 9,
) -> dict[str, Any]:
    """Pure classical calibrated epipolar patch matching (zero ML, zero SAM, zero GT).

    Sweeps depth along the calibrated camera-1 pixel ray `(u1, v1)`, projects candidate 3D points
    into camera 2 with exact local calibrated camera-rotation/scale patch warping, and maximizes
    multi-scale RGB normalized cross-correlation (NCC) with dense coarse-to-fine refinement.
    """
    img1 = np.asarray(img1_rgb)
    img2 = np.asarray(img2_rgb)
    if img1.ndim != 3 or img2.ndim != 3:
        raise ValueError("locate_3d_epipolar requires HxWx3 RGB arrays")
    K1_m = np.asarray(K1, dtype=float).reshape(3, 3)
    K2_m = np.asarray(K2, dtype=float).reshape(3, 3)
    T1 = np.asarray(T_world_cam1, dtype=float).reshape(4, 4)
    T2 = np.asarray(T_world_cam2, dtype=float).reshape(4, 4)

    o1 = T1[:3, 3]
    o2 = T2[:3, 3]
    baseline_m = float(np.linalg.norm(o1 - o2))
    if baseline_m < 0.02:
        raise ValueError("Camera baseline too small (< 2 cm) for epipolar 3D localization")

    r_big = max(4, int(patch_radius))
    r_small = max(3, r_big // 2)
    ref_big = _extract_patch(img1, u1, v1, r_big)
    ref_small = _extract_patch(img1, u1, v1, r_small)
    if ref_big is None or ref_small is None:
        raise ValueError("Selected pixel (u, v) is too close to image border for patch matching")
    patch_std = float(np.std(ref_big))
    low_texture = patch_std < 3.0

    K1_inv = np.linalg.inv(K1_m)
    ray_c1 = K1_inv @ np.array([float(u1), float(v1), 1.0], dtype=float)
    d1 = T1[:3, :3] @ (ray_c1 / max(float(np.linalg.norm(ray_c1)), 1e-12))

    # Intersect valid ray interval with [t_min, t_max] and z in [z_min, z_max]
    lo, hi = float(t_min), float(t_max)
    if abs(float(d1[2])) > 1e-7:
        tz0 = (float(z_min) - float(o1[2])) / float(d1[2])
        tz1 = (float(z_max) - float(o1[2])) / float(d1[2])
        lo = max(lo, min(tz0, tz1))
        hi = min(hi, max(tz0, tz1))
    elif not (float(z_min) <= float(o1[2]) <= float(z_max)):
        raise ValueError("Ray does not intersect requested [z_min, z_max] interval")
    if hi <= lo + 1e-4:
        raise ValueError("No valid ray depth segment inside [z_min, z_max]")

    R2 = T2[:3, :3]
    t2_vec = T2[:3, 3]
    h2, w2 = img2.shape[:2]

    # Precompute patch offset grids (in camera-1 pixel offsets) and local rotation/scale Jacobian
    # using camera-1 fronto-parallel plane at midpoint depth (handles rotated wrist cameras cleanly).
    def _build_warp_grids(radius: int, t_ref: float) -> tuple[np.ndarray, np.ndarray]:
        gy, gx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
        gx_f = gx.reshape(-1).astype(float)
        gy_f = gy.reshape(-1).astype(float)
        p_mid = o1 + t_ref * d1
        # Fronto-parallel tangent vectors in world frame for +1 px in u1, +1 px in v1
        du_c1 = K1_inv @ np.array([1.0, 0.0, 0.0], dtype=float)
        dv_c1 = K1_inv @ np.array([0.0, 1.0, 0.0], dtype=float)
        z_c1 = float((T1[:3, :3].T @ (p_mid - o1))[2])
        du_w = T1[:3, :3] @ (du_c1 * z_c1)
        dv_w = T1[:3, :3] @ (dv_c1 * z_c1)
        p0_2 = project_3d_to_2d(p_mid, K2_m, T2)
        pu_2 = project_3d_to_2d(p_mid + du_w, K2_m, T2)
        pv_2 = project_3d_to_2d(p_mid + dv_w, K2_m, T2)
        if p0_2["u"] is not None and pu_2["u"] is not None and pv_2["u"] is not None:
            j00 = float(pu_2["u"] - p0_2["u"])
            j10 = float(pu_2["v"] - p0_2["v"])
            j01 = float(pv_2["u"] - p0_2["u"])
            j11 = float(pv_2["v"] - p0_2["v"])
            det = abs(j00 * j11 - j01 * j10)
            if 0.15 <= det <= 6.0:
                return j00 * gx_f + j01 * gy_f, j10 * gx_f + j11 * gy_f
        return gx_f, gy_f

    def _project_ts(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts_w = o1[None, :] + ts[:, None] * d1[None, :]
        pts_c2 = (pts_w - t2_vec[None, :]) @ R2
        z_c2 = pts_c2[:, 2]
        valid = z_c2 > 0.05
        us = np.full(len(ts), -1.0, dtype=float)
        vs = np.full(len(ts), -1.0, dtype=float)
        if np.any(valid):
            uvw = pts_c2[valid] @ K2_m.T
            us[valid] = uvw[:, 0] / uvw[:, 2]
            vs[valid] = uvw[:, 1] / uvw[:, 2]
        return pts_w, us, vs, valid

    # Determine adaptive sample count so epipolar spacing in camera 2 is <= 0.75 px
    ts_probe = np.linspace(lo, hi, 32)
    _, us_p, vs_p, val_p = _project_ts(ts_probe)
    in_p = val_p & (us_p >= 0) & (us_p < w2) & (vs_p >= 0) & (vs_p < h2)
    if np.sum(in_p) >= 2:
        ep_len_px = float(np.sum(np.hypot(np.diff(us_p[in_p]), np.diff(vs_p[in_p]))))
        n_coarse = int(np.clip(math.ceil(ep_len_px / 0.75) + 16, max(80, int(num_samples)), 480))
        t_mid = float(np.median(ts_probe[in_p]))
    else:
        n_coarse = max(120, int(num_samples))
        t_mid = 0.5 * (lo + hi)

    du_big_id, dv_big_id = np.mgrid[-r_big : r_big + 1, -r_big : r_big + 1][1].reshape(-1).astype(float), np.mgrid[-r_big : r_big + 1, -r_big : r_big + 1][0].reshape(-1).astype(float)
    du_sm_id, dv_sm_id = np.mgrid[-r_small : r_small + 1, -r_small : r_small + 1][1].reshape(-1).astype(float), np.mgrid[-r_small : r_small + 1, -r_small : r_small + 1][0].reshape(-1).astype(float)
    du_big_w, dv_big_w = _build_warp_grids(r_big, t_mid)
    du_sm_w, dv_sm_w = _build_warp_grids(r_small, t_mid)

    def _eval_t(ts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts_w, us, vs, valid = _project_ts(ts)
        in_b = valid & (us >= r_big) & (us < w2 - r_big) & (vs >= r_big) & (vs < h2 - r_big)
        scores = np.full(len(ts), -1.0, dtype=np.float32)
        if np.any(in_b):
            idx = np.nonzero(in_b)[0]
            # Evaluate both calibrated warped patch (for rotated wrist cameras) and upright patch, taking max
            s_w = 0.65 * _ncc_at_warped_points(ref_big, img2, us[idx], vs[idx], du_big_w, dv_big_w) + 0.35 * _ncc_at_warped_points(ref_small, img2, us[idx], vs[idx], du_sm_w, dv_sm_w)
            s_id = 0.65 * _ncc_at_warped_points(ref_big, img2, us[idx], vs[idx], du_big_id, dv_big_id) + 0.35 * _ncc_at_warped_points(ref_small, img2, us[idx], vs[idx], du_sm_id, dv_sm_id)
            scores[idx] = np.maximum(s_w, s_id)
        return pts_w, us, vs, scores

    ts_coarse = np.linspace(lo, hi, n_coarse)
    pts_c, us_c, vs_c, scores_c = _eval_t(ts_coarse)
    valid_c = np.nonzero(scores_c > -0.999)[0]
    if len(valid_c) == 0:
        raise ValueError("Epipolar ray from (u, v) does not project inside other_camera view")

    best_idx = int(valid_c[int(np.argmax(scores_c[valid_c]))])
    best_t = float(ts_coarse[best_idx])
    dt = (hi - lo) / max(len(ts_coarse) - 1, 1)

    f_lo = max(lo, best_t - 3.0 * dt)
    f_hi = min(hi, best_t + 3.0 * dt)
    ts_fine = np.linspace(f_lo, f_hi, 31)
    pts_f, us_f, vs_f, scores_f = _eval_t(ts_fine)
    fine_idx = int(np.argmax(scores_f))
    best_pt = pts_f[fine_idx]
    best_u2 = float(us_f[fine_idx])
    best_v2 = float(vs_f[fine_idx])
    best_score = float(scores_f[fine_idx])
    best_t_fine = float(ts_fine[fine_idx])

    non_local = valid_c[np.abs(ts_coarse[valid_c] - best_t_fine) > 0.025]
    second_score = float(np.max(scores_c[non_local])) if len(non_local) > 0 else -1.0
    margin = best_score - second_score

    return {
        "world_xyz": [round(float(x), 5) for x in best_pt],
        "matched_uv_other": [round(best_u2, 2), round(best_v2, 2)],
        "ncc_score": round(best_score, 4),
        "confidence_margin": round(margin, 4),
        "baseline_m": round(baseline_m, 4),
        "ray_distance_m": round(best_t_fine, 5),
        "low_texture_warning": bool(low_texture),
    }
