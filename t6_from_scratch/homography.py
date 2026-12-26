"""Pure-NumPy Homography estimation: Normalized DLT and RANSAC (T6)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np


def normalize_points(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hartley isotropic coordinate normalization.

    Translates centroid to the origin and scales coordinates so mean distance
    from the origin equals sqrt(2). Returns ``(pts_norm, T)`` where
    ``[x_n, y_n, 1]^T = T @ [x, y, 1]^T``.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        raise ValueError(f"Expected (N, 2) array with N >= 2, got {pts.shape}")

    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    dists = np.linalg.norm(shifted, axis=1)
    mean_dist = float(dists.mean())
    scale = math.sqrt(2.0) / mean_dist if mean_dist > 1e-12 else 1.0

    T = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    pts_norm = (pts_h @ T.T)[:, :2]
    return pts_norm, T


def _is_non_collinear_quad(pts: np.ndarray, area_eps: float = 1e-6) -> bool:
    """Reject degenerate 4-point samples where any triple is nearly collinear."""
    if pts.shape != (4, 2):
        return False
    triples = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    for i, j, k in triples:
        v1 = pts[j] - pts[i]
        v2 = pts[k] - pts[i]
        cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
        if cross < area_eps:
            return False
    return True


def compute_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Compute 3x3 homography ``H`` (src -> dst) via Normalized DLT + SVD.

    Args:
        src_pts: (N, 2) source coordinates, N >= 4.
        dst_pts: (N, 2) destination coordinates, matching length.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 4:
        raise ValueError(f"Expected matching (N, 2) arrays with N >= 4, got {src.shape}, {dst.shape}")

    src_n, T_src = normalize_points(src)
    dst_n, T_dst = normalize_points(dst)

    n = src.shape[0]
    A = np.zeros((2 * n, 9), dtype=np.float64)
    x = src_n[:, 0]
    y = src_n[:, 1]
    xp = dst_n[:, 0]
    yp = dst_n[:, 1]

    # Row 2i:   [-x, -y, -1,  0,  0,  0, x'*x, x'*y, x']
    # Row 2i+1: [ 0,  0,  0, -x, -y, -1, y'*x, y'*y, y']
    A[0::2, 0] = -x
    A[0::2, 1] = -y
    A[0::2, 2] = -1.0
    A[0::2, 6] = xp * x
    A[0::2, 7] = xp * y
    A[0::2, 8] = xp

    A[1::2, 3] = -x
    A[1::2, 4] = -y
    A[1::2, 5] = -1.0
    A[1::2, 6] = yp * x
    A[1::2, 7] = yp * y
    A[1::2, 8] = yp

    _, _, vt = np.linalg.svd(A)
    H_norm = vt[-1].reshape(3, 3)

    # Denormalize: H = T_dst^-1 @ H_norm @ T_src
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    else:
        norm_f = float(np.linalg.norm(H))
        if norm_f > 1e-12:
            H = H / norm_f
    return H


def _project_points(pts: np.ndarray, H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project (N, 2) points through 3x3 homography H, returning (proj_xy, valid_mask)."""
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    proj_h = pts_h @ H.T
    w = proj_h[:, 2]
    valid = np.abs(w) > 1e-10
    proj = np.full((pts.shape[0], 2), 1e9, dtype=np.float64)
    proj[valid] = proj_h[valid, :2] / w[valid, None]
    return proj, valid


def compute_homography_ransac(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    reproj_thresh: float = 3.0,
    max_iters: int = 2000,
    confidence: float = 0.995,
    seed: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Robustly estimate homography ``H`` (src -> dst) with RANSAC and inlier DLT refit.

    Returns ``(H, inlier_mask)`` where ``inlier_mask`` is a boolean array of shape ``(N,)``.
    """
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or src.shape[0] < 4:
        raise ValueError(f"Expected matching (N, 2) arrays with N >= 4, got {src.shape}, {dst.shape}")

    n = src.shape[0]
    if n == 4:
        H = compute_homography_dlt(src, dst)
        return H, np.ones(4, dtype=bool)

    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(n, dtype=bool)
    best_count = 0
    best_err_sum = float("inf")
    dynamic_max = max_iters
    thresh2 = float(reproj_thresh) ** 2

    it = 0
    while it < dynamic_max and it < max_iters:
        it += 1
        idx = rng.choice(n, size=4, replace=False)
        s_sample = src[idx]
        d_sample = dst[idx]
        if not _is_non_collinear_quad(s_sample) or not _is_non_collinear_quad(d_sample):
            continue

        try:
            H_cand = compute_homography_dlt(s_sample, d_sample)
        except np.linalg.LinAlgError:
            continue

        proj, valid = _project_points(src, H_cand)
        sq_err = np.sum((proj - dst) ** 2, axis=1)
        inliers = valid & (sq_err <= thresh2)
        count = int(inliers.sum())
        err_sum = float(sq_err[inliers].sum()) if count > 0 else float("inf")

        if count > best_count or (count == best_count and err_sum < best_err_sum):
            best_count = count
            best_inliers = inliers
            best_err_sum = err_sum

            # Adaptive iteration limit from current inlier ratio w
            w = count / float(n)
            p_all_inliers = w ** 4
            if 0.0 < p_all_inliers < 1.0:
                denom = math.log(1.0 - p_all_inliers)
                if denom < -1e-12:
                    est = math.log(1.0 - confidence) / denom
                    dynamic_max = max(it, min(max_iters, int(math.ceil(est))))
            elif p_all_inliers >= 1.0:
                break

    if best_count < 4:
        raise RuntimeError("RANSAC failed to find a valid homography with >= 4 inliers")

    # Refit final DLT homography on all consensus inliers
    H_final = compute_homography_dlt(src[best_inliers], dst[best_inliers])
    proj_final, valid_final = _project_points(src, H_final)
    final_inliers = valid_final & (np.sum((proj_final - dst) ** 2, axis=1) <= thresh2)
    if int(final_inliers.sum()) >= 4:
        best_inliers = final_inliers
    return H_final, best_inliers
