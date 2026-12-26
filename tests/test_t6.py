"""Unit tests for optional T6 pure-NumPy Core Vision algorithms vs OpenCV."""

from __future__ import annotations

import ast
from pathlib import Path

import cv2
import numpy as np
import pytest

from t6_from_scratch.homography import (
    compute_homography_dlt,
    compute_homography_ransac,
    normalize_points,
)
from t6_from_scratch.morphology import (
    closing,
    connected_components_labeling,
    dilate,
    erode,
    opening,
)
from t6_from_scratch.template_matching import match_template_ncc, match_template_ssd
from t6_from_scratch.warping import warp_perspective_bilinear

T6_MODULES = (
    "homography.py",
    "warping.py",
    "template_matching.py",
    "morphology.py",
)


def test_t6_modules_use_pure_numpy_no_opencv_imports() -> None:
    base = Path(__file__).resolve().parent.parent / "t6_from_scratch"
    forbidden = {"cv2", "scipy", "sklearn", "PIL"}
    for fname in T6_MODULES:
        source = (base / fname).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"{fname} must not import {root}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"{fname} must not import {root}"

    # Also verify warping.py contains NO for/while loops over pixels
    warp_tree = ast.parse((base / "warping.py").read_text(encoding="utf-8"))
    loops = [n for n in ast.walk(warp_tree) if isinstance(n, (ast.For, ast.While))]
    assert len(loops) == 0, "warping.py must be fully vectorized with no loops"


def test_t6_homography_normalization_dlt_and_ransac() -> None:
    rng = np.random.default_rng(10)
    src = rng.uniform(50.0, 900.0, size=(24, 2))
    src_n, T = normalize_points(src)
    assert np.allclose(src_n.mean(axis=0), 0.0, atol=1e-9)
    assert pytest.approx(np.linalg.norm(src_n, axis=1).mean(), rel=1e-6) == np.sqrt(2.0)
    assert T.shape == (3, 3)

    H_true = np.array(
        [[1.12, -0.18, 42.0], [0.15, 0.96, -28.0], [0.00025, -0.00018, 1.0]],
        dtype=np.float64,
    )
    src_h = np.concatenate([src, np.ones((len(src), 1))], axis=1)
    dst_h = src_h @ H_true.T
    dst = dst_h[:, :2] / dst_h[:, 2:3]

    # Clean DLT matches true H and OpenCV findHomography
    H_dlt = compute_homography_dlt(src, dst)
    H_cv, _ = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), 0)
    assert np.allclose(H_dlt, H_true, atol=1e-6)
    assert np.allclose(H_dlt, H_cv, atol=1e-4)

    # RANSAC with 40% gross outliers + small Gaussian noise on inliers
    dst_noisy = dst + rng.normal(0.0, 0.35, size=dst.shape)
    src_out = rng.uniform(0.0, 1000.0, size=(16, 2))
    dst_out = rng.uniform(0.0, 1000.0, size=(16, 2))
    src_all = np.vstack([src, src_out])
    dst_all = np.vstack([dst_noisy, dst_out])

    H_r, mask = compute_homography_ransac(src_all, dst_all, reproj_thresh=2.5, seed=7)
    assert mask[:24].sum() == 24
    assert mask[24:].sum() == 0
    proj = np.concatenate([src, np.ones((len(src), 1))], axis=1) @ H_r.T
    proj = proj[:, :2] / proj[:, 2:3]
    assert np.mean(np.linalg.norm(proj - dst, axis=1)) < 0.8


def test_t6_inverse_warping_bilinear_gray_and_color() -> None:
    rng = np.random.default_rng(3)
    img = np.full((180, 220), 230, dtype=np.uint8)
    cv2.rectangle(img, (30, 25), (190, 155), 40, 4)
    cv2.putText(img, "CV", (65, 118), cv2.FONT_HERSHEY_SIMPLEX, 2.2, 20, 5, cv2.LINE_AA)

    src_q = np.array([[30, 25], [190, 25], [190, 155], [30, 155]], dtype=np.float32)
    dst_q = np.array([[12, 18], [178, 8], [184, 148], [6, 136]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_q, dst_q)

    out_np = warp_perspective_bilinear(img, H, (200, 160), border_value=0)
    out_cv = cv2.warpPerspective(img, H, (200, 160), flags=cv2.INTER_LINEAR, borderValue=0)
    diff = np.abs(out_np.astype(np.int32) - out_cv.astype(np.int32))
    assert float(diff.mean()) < 0.5
    assert int(diff[2:-2, 2:-2].max()) <= 3

    # Color (3-channel) parity check
    color = rng.integers(0, 256, size=(100, 120, 3), dtype=np.uint8)
    out_c_np = warp_perspective_bilinear(color, H, (140, 110), border_value=(10, 20, 30))
    out_c_cv = cv2.warpPerspective(color, H, (140, 110), flags=cv2.INTER_LINEAR, borderValue=(10, 20, 30))
    assert out_c_np.shape == out_c_cv.shape
    # Random uniform noise [0..255] amplifies OpenCV's 5-bit fixed-point table rounding (~1.07 gray levels)
    assert float(np.abs(out_c_np.astype(np.int32) - out_c_cv.astype(np.int32)).mean()) < 1.5


def test_t6_template_matching_ncc_vs_opencv_and_vs_ssd_lighting() -> None:
    rng = np.random.default_rng(5)
    img = rng.uniform(0.1, 0.4, size=(120, 150)).astype(np.float32)
    tmpl = np.zeros((24, 24), dtype=np.float32)
    tmpl[4:20, 4:8] = 0.8
    tmpl[4:8, 4:20] = 0.8
    tmpl[10:14, 4:16] = 0.8
    # Embed template at (45, 70)
    img[45:69, 70:94] = tmpl

    res_np = match_template_ncc(img, tmpl)
    res_cv = cv2.matchTemplate(img, tmpl, cv2.TM_CCOEFF_NORMED)
    assert res_np.shape == res_cv.shape
    assert float(np.max(np.abs(res_np - res_cv))) < 1e-4
    assert np.unravel_index(int(np.argmax(res_np)), res_np.shape) == (45, 70)

    # Strong affine illumination shift: I' = 1.8 * I + 0.5
    lit = img * 1.8 + 0.5
    ncc_lit = match_template_ncc(lit, tmpl)
    ssd_clean = match_template_ssd(img, tmpl)
    ssd_lit = match_template_ssd(lit, tmpl)
    assert np.unravel_index(int(np.argmax(ncc_lit)), ncc_lit.shape) == (45, 70)
    assert float(ncc_lit[45, 70]) > 0.999
    assert float(ssd_clean[45, 70]) < 1e-4
    # SSD explodes at the true target location under lighting shift (unlike invariant NCC = 1.0)
    assert float(ssd_lit[45, 70]) > 100.0
    # And when a second region matches the unshifted brightness, SSD picks the decoy while NCC ties/recovers true shape
    lit_decoy = lit.copy()
    lit_decoy[5:29, 5:29] = tmpl.mean()
    assert np.unravel_index(int(np.argmin(match_template_ssd(lit_decoy, tmpl))), ssd_lit.shape) == (5, 5)
    assert np.unravel_index(int(np.argmax(match_template_ncc(lit_decoy, tmpl))), ncc_lit.shape) == (45, 70)


def test_t6_morphology_and_connected_components_exact_match() -> None:
    rng = np.random.default_rng(9)
    binary = (rng.random((64, 72)) > 0.68).astype(np.uint8) * 255
    # Add classic U-shape and diagonal bridge to exercise Union-Find equivalences
    binary[10:35, 10:14] = 255
    binary[10:35, 28:32] = 255
    binary[31:35, 10:32] = 255
    binary[40:44, 40:44] = 255
    binary[44:48, 44:48] = 255  # diagonal touch: 2 comps in 4-conn, 1 comp in 8-conn

    k3 = np.ones((3, 3), dtype=np.uint8)
    assert np.array_equal(erode(binary, k3), cv2.erode(binary, k3))
    assert np.array_equal(dilate(binary, k3), cv2.dilate(binary, k3))
    assert np.array_equal(opening(binary, k3), cv2.morphologyEx(binary, cv2.MORPH_OPEN, k3))
    assert np.array_equal(closing(binary, k3), cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k3))

    for conn in (4, 8):
        n_np, lbl_np = connected_components_labeling(binary, connectivity=conn)
        n_cv, lbl_cv = cv2.connectedComponents(binary, connectivity=conn)
        assert n_np == n_cv
        assert np.array_equal(lbl_np == 0, lbl_cv == 0)
        fg_pairs = np.unique(
            np.stack([lbl_np[lbl_np > 0], lbl_cv[lbl_cv > 0]], axis=1), axis=0
        )
        assert len(np.unique(fg_pairs[:, 0])) == len(fg_pairs)
        assert len(np.unique(fg_pairs[:, 1])) == len(fg_pairs)

    # Confirm diagonal squares specifically separate in 4-conn and merge in 8-conn
    diag = np.zeros((10, 10), dtype=np.uint8)
    diag[2:4, 2:4] = 255
    diag[4:6, 4:6] = 255
    assert connected_components_labeling(diag, connectivity=4)[0] == 3  # bg + 2
    assert connected_components_labeling(diag, connectivity=8)[0] == 2  # bg + 1


def test_t6_live_wordsearch_finds_all_words() -> None:
    from ar_wordsearch.search import load_words
    from t6_from_scratch.live_wordsearch import T6WordSearchLiveApp

    words = load_words("sample_data/words.txt")
    frame = cv2.imread("snapshots/snap_02_rot45.png")
    assert frame is not None
    app = T6WordSearchLiveApp(words)
    rendered, snap, _ = app.process_frame(frame, instant_read=True)
    assert rendered.shape == frame.shape
    assert sum(1 for m in snap.word_matches if m.found) == 8
