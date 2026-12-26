"""Compare pure-NumPy T6 implementations against OpenCV on actual project images.

Note: OpenCV (cv2) is imported ONLY here as the ground-truth reference, never
inside homography.py, warping.py, template_matching.py, or morphology.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ar_wordsearch.grid import GridDetector
from ar_wordsearch.ocr import LetterReader
from ar_wordsearch.video import FramePreprocessor
from experiments.generate_fixtures import PDF_REF_GRID, PDF_REF_WORDS, project_sheet_onto_desk, render_sheet_image
from t6_from_scratch.homography import compute_homography_dlt, compute_homography_ransac
from t6_from_scratch.morphology import (
    closing,
    connected_components_labeling,
    dilate,
    erode,
    opening,
)
from t6_from_scratch.template_matching import match_template_ncc, match_template_ssd
from t6_from_scratch.warping import warp_perspective_bilinear

RESULTS_DIR = Path("results")


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)


def _check_label_bijection(labels_a: np.ndarray, labels_b: np.ndarray) -> bool:
    """Return True iff two CCL label arrays induce the exact same pixel partition."""
    if labels_a.shape != labels_b.shape:
        return False
    # Background 0 must match identically
    if not np.array_equal(labels_a == 0, labels_b == 0):
        return False
    fg_a = labels_a[labels_a > 0]
    fg_b = labels_b[labels_b > 0]
    if fg_a.size == 0:
        return True
    pairs = np.unique(np.stack([fg_a, fg_b], axis=1), axis=0)
    return len(np.unique(pairs[:, 0])) == len(pairs) and len(np.unique(pairs[:, 1])) == len(pairs)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load actual project image (tilted PDF 12x12 Word Search sheet)
    sheet, bb = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
    scene, gt_corners = project_sheet_onto_desk(sheet, bb, angle_deg=14.0, tilt_x=18.0, tilt_y=-10.0, scale=0.68)
    scene_gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)

    det = GridDetector().detect(scene)
    assert det.found and det.homography is not None and det.warped_gray is not None

    # ---- 1. Homography: DLT (clean) & RANSAC (40% outliers) ----
    rng = np.random.default_rng(7)
    out_w = det.cols * det.cell_size
    out_h = det.rows * det.cell_size
    src_in = rng.uniform([det.corners_frame[:, 0].min(), det.corners_frame[:, 1].min()],
                         [det.corners_frame[:, 0].max(), det.corners_frame[:, 1].max()],
                         size=(30, 2))
    src_h = np.concatenate([src_in, np.ones((30, 1))], axis=1)
    dst_h = src_h @ det.homography.T
    dst_in = dst_h[:, :2] / dst_h[:, 2:3]

    # Clean DLT comparison
    H_dlt = compute_homography_dlt(src_in, dst_in)
    H_cv_dlt, _ = cv2.findHomography(src_in.astype(np.float32), dst_in.astype(np.float32), 0)
    dlt_matrix_err = float(np.max(np.abs(H_dlt - H_cv_dlt)))

    # Noisy + 40% outlier RANSAC comparison (30 inliers + 20 gross outliers)
    dst_noisy = dst_in + rng.normal(0.0, 0.5, size=dst_in.shape)
    src_out = rng.uniform([50, 50], [1230, 670], size=(20, 2))
    dst_out = rng.uniform([0, 0], [out_w, out_h], size=(20, 2))
    src_all = np.vstack([src_in, src_out])
    dst_all = np.vstack([dst_noisy, dst_out])
    gt_inlier_mask = np.array([True] * 30 + [False] * 20)

    H_ransac, inliers_np = compute_homography_ransac(src_all, dst_all, reproj_thresh=3.0, seed=42)
    H_cv_ransac, mask_cv = cv2.findHomography(
        src_all.astype(np.float32), dst_all.astype(np.float32), cv2.RANSAC, 3.0
    )
    inliers_cv = mask_cv.ravel().astype(bool)

    proj_np = cv2.perspectiveTransform(det.grid_corners_frame.reshape(-1, 1, 2), H_ransac).reshape(4, 2)
    proj_cv = cv2.perspectiveTransform(det.grid_corners_frame.reshape(-1, 1, 2), H_cv_ransac).reshape(4, 2)
    ransac_corner_diff = float(np.mean(np.linalg.norm(proj_np - proj_cv, axis=1)))
    inlier_f1 = float(2.0 * (inliers_np & gt_inlier_mask).sum() / max(1, inliers_np.sum() + gt_inlier_mask.sum()))

    # ---- 2. Inverse Warping (Vectorized Bilinear) ----
    warp_np = warp_perspective_bilinear(scene_gray, det.homography, (out_w, out_h), border_value=0)
    warp_cv = cv2.warpPerspective(scene_gray, det.homography, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=0)
    warp_diff = np.abs(warp_np.astype(np.int32) - warp_cv.astype(np.int32))
    warp_mae = float(warp_diff.mean())
    warp_psnr = _psnr(warp_cv, warp_np)
    # Interior (away from 1px boundary rounding difference)
    warp_interior_max = int(warp_diff[2:-2, 2:-2].max())

    # ---- 3. Template Matching (NCC vs cv2.TM_CCOEFF_NORMED & NCC vs SSD lighting shift) ----
    reader = LetterReader()
    # Find template 'A' from loaded font bank and match against actual warped letter grid
    tmpl_a = next(t for _, ch, t in reader.templates if ch == "A")
    grid_f = (255.0 - det.warped_gray.astype(np.float32)) / 255.0
    # Crop template cleanly around 24x24 center to match grid letter scale
    cell_sample = grid_f[3 * 48 : 4 * 48, 2 * 48 : 3 * 48]  # 'C' cell in row 3 col 2
    ncc_np = match_template_ncc(grid_f, cell_sample)
    ncc_cv = cv2.matchTemplate(grid_f, cell_sample, cv2.TM_CCOEFF_NORMED)
    ncc_max_err = float(np.max(np.abs(ncc_np - ncc_cv)))
    ncc_mae = float(np.mean(np.abs(ncc_np - ncc_cv)))

    # Lighting-shift invariance test: brightness +0.35, contrast *1.6
    bright_grid = np.clip(grid_f * 1.6 + 0.35, 0.0, 2.0)
    ncc_bright = match_template_ncc(bright_grid, cell_sample)
    ssd_clean = match_template_ssd(grid_f, cell_sample)
    ssd_bright = match_template_ssd(bright_grid, cell_sample)
    best_y_ncc, best_x_ncc = np.unravel_index(int(np.argmax(ncc_bright)), ncc_bright.shape)
    best_y_ssd, best_x_ssd = np.unravel_index(int(np.argmin(ssd_bright)), ssd_bright.shape)
    ncc_peak_shifted = float(ncc_bright[3 * 48, 2 * 48])
    ncc_peak_clean = float(ncc_np[3 * 48, 2 * 48])
    ssd_val_clean = float(ssd_clean[3 * 48, 2 * 48])
    ssd_val_shifted = float(ssd_bright[3 * 48, 2 * 48])
    _ = tmpl_a

    # ---- 4. Morphology & Connected Components Labeling ----
    norm = FramePreprocessor.background_normalization(det.warped_gray)
    binary = FramePreprocessor.binarize(norm, method="adaptive", invert=True, block_size=35, c_val=11)
    k3 = np.ones((3, 3), dtype=np.uint8)

    morph_metrics: Dict[str, Any] = {}
    for op_name, fn_np, fn_cv in [
        ("erode", lambda im: erode(im, k3), lambda im: cv2.erode(im, k3)),
        ("dilate", lambda im: dilate(im, k3), lambda im: cv2.dilate(im, k3)),
        ("opening", lambda im: opening(im, k3), lambda im: cv2.morphologyEx(im, cv2.MORPH_OPEN, k3)),
        ("closing", lambda im: closing(im, k3), lambda im: cv2.morphologyEx(im, cv2.MORPH_CLOSE, k3)),
    ]:
        out_np = fn_np(binary)
        out_cv = fn_cv(binary)
        mismatch = int(np.sum(out_np != out_cv))
        morph_metrics[op_name] = {"mismatch_pixels": mismatch, "exact_match": mismatch == 0}

    # Connected Components on cropped 4x4 block of actual project letters (16+ real glyphs)
    sub_bin = binary[: 4 * 48, : 4 * 48]
    ccl_metrics: Dict[str, Any] = {}
    for conn in (4, 8):
        n_np, lbl_np = connected_components_labeling(sub_bin, connectivity=conn)
        n_cv, lbl_cv = cv2.connectedComponents(sub_bin, connectivity=conn)
        ccl_metrics[f"conn_{conn}"] = {
            "num_labels_numpy": int(n_np),
            "num_labels_opencv": int(n_cv),
            "count_match": int(n_np) == int(n_cv),
            "exact_partition_match": _check_label_bijection(lbl_np, lbl_cv),
        }

    report: Dict[str, Any] = {
        "homography": {
            "dlt_max_matrix_abs_diff": round(dlt_matrix_err, 8),
            "ransac_outliers_injected": 20,
            "ransac_inliers_numpy": int(inliers_np.sum()),
            "ransac_inliers_opencv": int(inliers_cv.sum()),
            "ransac_inlier_f1": round(inlier_f1, 4),
            "ransac_mean_corner_diff_px": round(ransac_corner_diff, 4),
        },
        "inverse_warping": {
            "mae_gray_levels": round(warp_mae, 4),
            "interior_max_abs_diff": warp_interior_max,
            "psnr_db": round(warp_psnr, 2),
        },
        "template_matching_ncc": {
            "max_abs_diff_vs_opencv": round(ncc_max_err, 6),
            "mae_vs_opencv": round(ncc_mae, 7),
            "ncc_true_loc_clean": round(ncc_peak_clean, 4),
            "ncc_true_loc_shifted_lighting": round(ncc_peak_shifted, 4),
            "ncc_found_pos_shifted": [int(best_y_ncc), int(best_x_ncc)],
            "ssd_true_loc_clean": round(ssd_val_clean, 3),
            "ssd_true_loc_shifted_lighting": round(ssd_val_shifted, 3),
            "ssd_found_pos_shifted": [int(best_y_ssd), int(best_x_ssd)],
            "expected_pos": [3 * 48, 2 * 48],
        },
        "morphology": morph_metrics,
        "connected_components": ccl_metrics,
    }

    out_json = RESULTS_DIR / "t6_opencv_comparison.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save visual 2x2 comparison figure
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].imshow(np.abs(warp_np.astype(np.float32) - warp_cv.astype(np.float32)), cmap="hot", vmin=0, vmax=5)
    axes[0, 0].set_title(f"Inverse Warp |NumPy - OpenCV| (PSNR {warp_psnr:.1f} dB)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(ncc_np, cmap="viridis")
    axes[0, 1].set_title(f"NCC Map (max |diff| vs OpenCV = {ncc_max_err:.2e})")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(opening(binary, k3), cmap="gray")
    axes[1, 0].set_title(f"Opening (mismatch={morph_metrics['opening']['mismatch_pixels']} px)")
    axes[1, 0].axis("off")

    n_np8, lbl_np8 = connected_components_labeling(sub_bin, connectivity=8)
    axes[1, 1].imshow(lbl_np8, cmap="tab20")
    axes[1, 1].set_title(f"8-Connected CCL ({n_np8-1} components, exact={ccl_metrics['conn_8']['exact_partition_match']})")
    axes[1, 1].axis("off")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "t6_comparison.png", dpi=150)
    plt.close(fig)

    print(json.dumps(report, indent=2))
    print(f"Saved -> {out_json} and {RESULTS_DIR / 't6_comparison.png'}")


if __name__ == "__main__":
    main()
