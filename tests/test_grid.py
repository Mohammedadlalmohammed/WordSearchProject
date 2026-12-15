"""Unit tests for T2: Grid detection, perspective warp, dimensions, NeighborMap, and rejection."""

from __future__ import annotations

import numpy as np
import pytest

from ar_wordsearch.grid import GridDetector, order_corners_clockwise
from experiments.generate_fixtures import (
    PDF_REF_GRID,
    PDF_REF_WORDS,
    build_synthetic_grid,
    project_sheet_onto_desk,
    render_sheet_image,
    render_text_distractor_page,
)


def test_order_corners_invariant_to_permutation_and_rotation() -> None:
    base = np.array([[100, 80], [420, 95], [400, 390], [90, 370]], dtype=np.float32)
    ordered = order_corners_clockwise(base)
    assert np.allclose(ordered, base)

    # Permute order randomly and verify identical TL, TR, BR, BL output
    permuted = base[[2, 0, 3, 1]]
    assert np.allclose(order_corners_clockwise(permuted), base)

    # 45-degree diamond still orders clockwise starting from top-leftmost
    diamond = np.array([[300, 100], [500, 300], [300, 500], [100, 300]], dtype=np.float32)
    ord_d = order_corners_clockwise(diamond[[3, 1, 2, 0]])
    # Check clockwise winding via shoelace / signed area > 0 in image coords
    area2 = 0.0
    for i in range(4):
        x1, y1 = ord_d[i]
        x2, y2 = ord_d[(i + 1) % 4]
        area2 += (x1 * y2 - x2 * y1)
    assert area2 > 0


@pytest.mark.parametrize(
    "angle,tilt_x,tilt_y,scale",
    [
        (0.0, 0.0, 0.0, 0.65),
        (45.0, 18.0, -14.0, 0.60),
        (90.0, 0.0, 0.0, 0.65),
        (180.0, 15.0, 20.0, 0.65),
        (270.0, -18.0, 12.0, 0.60),
        (15.0, 32.0, 22.0, 0.65),
    ],
)
def test_grid_detector_poses_12x12(angle: float, tilt_x: float, tilt_y: float, scale: float) -> None:
    sheet, bb = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
    scene, gt_corners = project_sheet_onto_desk(
        sheet, bb, angle_deg=angle, tilt_x=tilt_x, tilt_y=tilt_y, scale=scale
    )
    detector = GridDetector()
    det = detector.detect(scene)

    assert det.found
    assert det.rows == 12
    assert det.cols == 12
    assert det.homography is not None and det.homography_inv is not None
    assert det.neighbor_map is not None
    assert det.warped_gray.shape == (12 * det.cell_size, 12 * det.cell_size)

    # Verify outer frame corners lie close to projected GT grid frame (NOT outer paper edge)
    gt_ord = order_corners_clockwise(gt_corners)
    # Match each detected corner to nearest GT corner (since rotation swaps which corner is TL in screen)
    dists = [np.min(np.linalg.norm(gt_ord - c, axis=1)) for c in det.corners_frame]
    assert max(dists) < 10.0

    # Verify NeighborMap topology and inverse projection round-trip
    nm = det.neighbor_map
    assert len(nm.cells) == 144
    assert len(nm.get(0, 0).neighbors) == 3
    assert len(nm.get(5, 6).neighbors) == 8
    assert (4, 5) in nm.get(5, 6).neighbors.values()


def test_grid_detector_8x8_ruled_and_16x16_border() -> None:
    detector = GridDetector()

    words_8 = ["PYTHON", "OPENCV", "MATRIX", "FILTER", "TRACK"]
    grid_8 = build_synthetic_grid(8, 8, words_8, seed=7)
    sheet_8, bb8 = render_sheet_image(grid_8, words_8, cell_px=68, internal_lines=True)
    scene_8, _ = project_sheet_onto_desk(sheet_8, bb8, angle_deg=12.0, tilt_x=10.0, scale=0.65)
    det_8 = detector.detect(scene_8)
    assert det_8.found
    assert (det_8.rows, det_8.cols) == (8, 8)
    assert det_8.has_internal_lines

    words_16 = ["HOMOGRAPHY", "PERSPECTIVE", "TEMPLATE", "CONTOUR", "ROTATION", "SEARCH"]
    grid_16 = build_synthetic_grid(16, 16, words_16, seed=99)
    sheet_16, bb16 = render_sheet_image(grid_16, words_16, cell_px=44, internal_lines=False)
    scene_16, _ = project_sheet_onto_desk(sheet_16, bb16, angle_deg=-15.0, tilt_y=12.0, scale=0.70)
    det_16 = detector.detect(scene_16)
    assert det_16.found
    assert (det_16.rows, det_16.cols) == (16, 16)


def test_grid_detector_rejects_non_grid_frames() -> None:
    detector = GridDetector()

    blank = np.full((720, 1280, 3), 210, dtype=np.uint8)
    assert not detector.detect(blank).found

    prose = render_text_distractor_page()
    assert not detector.detect(prose).found
