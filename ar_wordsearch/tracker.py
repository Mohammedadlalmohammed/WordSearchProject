"""5-State Tracking Machine (SEARCH -> LOCK -> READ -> TRACK -> LOST) with LK Optical Flow, ORB verification, Temporal Voting, and Occlusion Detection (T4)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import PipelineConfig
from .grid import GridDetection, GridDetector, NeighborMap, _is_valid_quad, order_corners_clockwise
from .ocr import LetterReader
from .search import CellPrediction, WordMatchResult, WordSearchEngine
from .video import FramePreprocessor, measure_normalized_sharpness


class TrackingState(str, Enum):
    """Explicit 5 states required for T4 state machine."""

    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


@dataclass
class FrameStateSnapshot:
    """Per-frame output produced by the tracking & recognition state machine."""

    state: TrackingState
    frame_index: int
    has_pose: bool = False
    corners_frame: Optional[np.ndarray] = None        # (4, 2) outer grid corners
    grid_corners_frame: Optional[np.ndarray] = None   # (4, 2) tight cell-grid corners
    homography: Optional[np.ndarray] = None           # frame -> canonical warped grid
    homography_inv: Optional[np.ndarray] = None       # canonical warped grid -> frame
    rows: int = 0
    cols: int = 0
    cell_size: int = 48
    predictions: List[List[CellPrediction]] = field(default_factory=list)
    word_matches: List[WordMatchResult] = field(default_factory=list)
    occluded_mask: Optional[np.ndarray] = None        # bool (rows, cols)
    occlusion_ratio: float = 0.0
    inlier_points: Optional[np.ndarray] = None        # (N, 2)
    outlier_points: Optional[np.ndarray] = None       # (M, 2)
    reprojection_error: float = 0.0
    blur_score: float = 0.0
    is_blurred: bool = False
    full_detection_ran: bool = False
    full_detection_ratio: float = 0.0
    results_version: int = 0
    best_rot_k: int = 0


def _compute_homography_reproj_error(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    H: np.ndarray,
    inlier_mask: np.ndarray,
) -> float:
    """Compute RMSE reprojection error (px) over RANSAC inliers."""
    mask = inlier_mask.ravel().astype(bool)
    if not mask.any():
        return 999.0
    s_in = src_pts[mask].reshape(-1, 1, 2)
    d_in = dst_pts[mask].reshape(-1, 2)
    proj = cv2.perspectiveTransform(s_in, H).reshape(-1, 2)
    err = np.linalg.norm(proj - d_in, axis=1)
    return float(np.sqrt(np.mean(err ** 2)))


def _seed_lk_points_in_grid(
    gray: np.ndarray,
    corners: np.ndarray,
    max_points: int = 120,
    occluded_mask: Optional[np.ndarray] = None,
    H_inv: Optional[np.ndarray] = None,
    cell_size: int = 48,
) -> np.ndarray:
    """Sample Shi-Tomasi corners inside the grid region, excluding occluded cells if known."""
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.round(corners).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [poly], 255)
    # Slightly dilate mask to keep strong outer black grid frame corners
    mask = cv2.dilate(mask, np.ones((9, 9), dtype=np.uint8), iterations=1)

    if occluded_mask is not None and H_inv is not None and occluded_mask.any():
        rows, cols = occluded_mask.shape
        occ_warp = np.zeros((rows * cell_size, cols * cell_size), dtype=np.uint8)
        for r in range(rows):
            for c in range(cols):
                if occluded_mask[r, c]:
                    occ_warp[
                        r * cell_size : (r + 1) * cell_size,
                        c * cell_size : (c + 1) * cell_size,
                    ] = 255
        occ_frame = cv2.warpPerspective(occ_warp, H_inv, (w, h), flags=cv2.INTER_NEAREST)
        mask[occ_frame > 0] = 0

    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_points,
        qualityLevel=0.015,
        minDistance=8,
        mask=mask,
        blockSize=5,
    )
    if pts is None:
        return np.empty((0, 1, 2), dtype=np.float32)
    return pts.astype(np.float32)


def _prep_occ_norm(gray: np.ndarray, rows: int, cols: int, sub_cs: int = 16) -> np.ndarray:
    """Downscale warped grid to sub_cs px/cell and apply fast background illumination division."""
    sw = cols * sub_cs
    sh = rows * sub_cs
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    k = max(15, int(min(sh, sw) * 0.16) | 1)
    bg = cv2.blur(small, (k, k))
    bg = np.maximum(bg, 1)
    norm = cv2.divide(small, bg, scale=255.0)
    return norm.astype(np.float32)


def _compute_cell_occlusion_and_similarity(
    ref_warped_gray: np.ndarray,
    curr_warped_gray: np.ndarray,
    rows: int,
    cols: int,
    cell_size: int,
    corr_thresh: float,
    ref_norm_small: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Compare current warped grid vs clean reference warped grid per cell via fast vectorized NCC.

    Checks full cell and 4 directional halves so even partially occluded boundary cells
    stop AR drawing before overlapping a hand or pen.
    Returns (occluded_mask[rows, cols], median_cell_ncc).
    """
    sub_cs = 16
    if ref_norm_small is None:
        ref_norm = _prep_occ_norm(ref_warped_gray, rows, cols, sub_cs)
    else:
        ref_norm = ref_norm_small
    cur_norm = _prep_occ_norm(curr_warped_gray, rows, cols, sub_cs)

    pad = 1
    inner = sub_cs - 2 * pad
    # Reshape to (rows, cols, inner, inner) for vectorized NCC across all cells
    ref_blocks = (
        ref_norm.reshape(rows, sub_cs, cols, sub_cs)
        .transpose(0, 2, 1, 3)[:, :, pad : sub_cs - pad, pad : sub_cs - pad]
    )
    cur_blocks = (
        cur_norm.reshape(rows, sub_cs, cols, sub_cs)
        .transpose(0, 2, 1, 3)[:, :, pad : sub_cs - pad, pad : sub_cs - pad]
    )

    ref_zm = ref_blocks - ref_blocks.mean(axis=(2, 3), keepdims=True)
    cur_zm = cur_blocks - cur_blocks.mean(axis=(2, 3), keepdims=True)
    ref_std = ref_zm.std(axis=(2, 3))
    denom = np.sqrt((ref_zm ** 2).sum(axis=(2, 3)) * (cur_zm ** 2).sum(axis=(2, 3)))
    num = (ref_zm * cur_zm).sum(axis=(2, 3))

    nccs = np.where(denom > 1e-3, num / np.maximum(denom, 1e-3), np.where(ref_std > 12.0, 0.0, 1.0))
    occ = nccs < corr_thresh

    # Vectorized 4-half partial-occlusion guard on boundary cells
    hm = inner // 2
    for sy, sx in (
        (slice(None), slice(0, hm)),
        (slice(None), slice(hm, None)),
        (slice(0, hm), slice(None)),
        (slice(hm, None), slice(None)),
    ):
        rh = ref_blocks[:, :, sy, sx]
        ch = cur_blocks[:, :, sy, sx]
        rz = rh - rh.mean(axis=(2, 3), keepdims=True)
        cz = ch - ch.mean(axis=(2, 3), keepdims=True)
        rs = rz.std(axis=(2, 3))
        hd = np.sqrt((rz ** 2).sum(axis=(2, 3)) * (cz ** 2).sum(axis=(2, 3)))
        hn = (rz * cz).sum(axis=(2, 3))
        h_ncc = np.where(hd > 1e-3, hn / np.maximum(hd, 1e-3), np.where(rs > 10.0, 0.0, 1.0))
        occ |= (rs > 12.0) & (h_ncc < 0.35)

    median_ncc = float(np.median(nccs)) if nccs.size > 0 else 1.0
    return occ, median_ncc


class TrackingStateMachine:
    """Manages grid detection, LK/ORB pose tracking, temporal voting, and occlusion masking."""

    def __init__(
        self,
        config: PipelineConfig,
        words: Sequence[str],
        grid_detector: Optional[GridDetector] = None,
        letter_reader: Optional[LetterReader] = None,
        search_engine: Optional[WordSearchEngine] = None,
    ) -> None:
        self.config = config
        self.words = list(words)
        if config.language == "ar" and config.grid.warp_cell_size < 64:
            config.grid.warp_cell_size = 64
        self.grid_detector = grid_detector or GridDetector(config.grid)
        if letter_reader is not None:
            self.letter_reader = letter_reader
        elif config.language == "ar":
            from .ocr_arabic import ArabicLetterReader

            self.letter_reader = ArabicLetterReader(config.ocr)  # type: ignore[assignment]
        else:
            self.letter_reader = LetterReader(config.ocr)
        self.search_engine = search_engine or WordSearchEngine(
            config.ocr, lang=config.language
        )

        self._orb = cv2.ORB_create(nfeatures=400)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self.reset()

    def reset(self) -> None:
        """Reset state machine back to SEARCH, clearing cached board and pose."""
        self.state = TrackingState.SEARCH
        self.frame_index = 0
        self.full_detection_count = 0

        self._prev_gray: Optional[np.ndarray] = None
        self._lk_pts: np.ndarray = np.empty((0, 1, 2), dtype=np.float32)

        self._corners: Optional[np.ndarray] = None
        self._grid_corners: Optional[np.ndarray] = None
        self._H: Optional[np.ndarray] = None
        self._H_inv: Optional[np.ndarray] = None
        self._rows: int = 0
        self._cols: int = 0
        self._cell_size: int = self.config.grid.warp_cell_size

        # Lock / Read buffers
        self._lock_stable_count: int = 0
        self._read_frames_collected: int = 0
        self._best_rot_k: Optional[int] = None
        self._vote_scores: Optional[List[List[Dict[str, float]]]] = None
        self._vote_counts: Optional[List[List[int]]] = None
        self._last_char_matrix: Optional[Tuple[Tuple[str, ...], ...]] = None

        # Reference keyframe data for zero-drift tracking & occlusion / sheet-swap checks
        self._ref_warped_gray: Optional[np.ndarray] = None
        self._ref_occ_norm_small: Optional[np.ndarray] = None
        self._ref_orb_kp: Optional[List[cv2.KeyPoint]] = None
        self._ref_orb_desc: Optional[np.ndarray] = None

        self._predictions: List[List[CellPrediction]] = []
        self._word_matches: List[WordMatchResult] = []
        self._occluded_mask: Optional[np.ndarray] = None
        self._results_version: int = 0
        self._lost_count: int = 0
        self._track_frames_since_sync: int = 0

    def _compute_warp_homography_from_grid_corners(
        self, grid_corners_frame: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        out_w = self._cols * self._cell_size
        out_h = self._rows * self._cell_size
        dst = np.array(
            [[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]],
            dtype=np.float32,
        )
        H = cv2.getPerspectiveTransform(grid_corners_frame.astype(np.float32), dst)
        H_inv = np.linalg.inv(H)
        return H, H_inv

    def _track_lk_step(
        self, curr_gray: np.ndarray
    ) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray, float, float]:
        """Track pose from _prev_gray -> curr_gray using LK Optical Flow + RANSAC homography.

        Returns (ok, new_corners, new_grid_corners, inlier_pts, outlier_pts, reproj_err, max_shift).
        """
        empty_pts = np.empty((0, 2), dtype=np.float32)
        if (
            self._prev_gray is None
            or self._lk_pts.shape[0] < self.config.tracker.min_inliers
            or self._corners is None
            or self._grid_corners is None
        ):
            return False, None, None, empty_pts, empty_pts, 999.0, 999.0

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            curr_gray,
            self._lk_pts,
            None,
            winSize=self.config.tracker.lk_win_size,
            maxLevel=self.config.tracker.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if next_pts is None or status is None:
            return False, None, None, empty_pts, empty_pts, 999.0, 999.0

        good_mask = status.ravel() == 1
        # Forward-backward consistency check
        if int(good_mask.sum()) >= self.config.tracker.min_inliers:
            back_pts, back_status, _ = cv2.calcOpticalFlowPyrLK(
                curr_gray,
                self._prev_gray,
                next_pts,
                None,
                winSize=self.config.tracker.lk_win_size,
                maxLevel=self.config.tracker.lk_max_level,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
            )
            if back_pts is not None and back_status is not None:
                fb_err = np.linalg.norm(
                    self._lk_pts.reshape(-1, 2) - back_pts.reshape(-1, 2), axis=1
                )
                good_mask = good_mask & (back_status.ravel() == 1) & (fb_err < 2.0)

        src = self._lk_pts[good_mask].reshape(-1, 2)
        dst = next_pts[good_mask].reshape(-1, 2)
        if src.shape[0] < self.config.tracker.min_inliers:
            return False, None, None, empty_pts, empty_pts, 999.0, 999.0

        H_step, inlier_mask = cv2.findHomography(
            src,
            dst,
            cv2.RANSAC,
            ransacReprojThreshold=self.config.tracker.ransac_reproj_thresh,
        )
        if H_step is None or inlier_mask is None:
            return False, None, None, empty_pts, empty_pts, 999.0, 999.0

        inliers_bool = inlier_mask.ravel().astype(bool)
        n_inliers = int(inliers_bool.sum())
        inlier_ratio = n_inliers / float(max(1, src.shape[0]))
        if (
            n_inliers < self.config.tracker.min_inliers
            or inlier_ratio < self.config.tracker.min_inlier_ratio
        ):
            return False, None, None, dst[inliers_bool], dst[~inliers_bool], 999.0, 999.0

        reproj_err = _compute_homography_reproj_error(src, dst, H_step, inlier_mask)
        if reproj_err > self.config.tracker.max_reproj_error:
            return False, None, None, dst[inliers_bool], dst[~inliers_bool], reproj_err, 999.0

        new_corners = cv2.perspectiveTransform(
            self._corners.reshape(-1, 1, 2), H_step
        ).reshape(4, 2)
        new_grid_corners = cv2.perspectiveTransform(
            self._grid_corners.reshape(-1, 1, 2), H_step
        ).reshape(4, 2)

        if not _is_valid_quad(new_corners) or not _is_valid_quad(new_grid_corners):
            return False, None, None, dst[inliers_bool], dst[~inliers_bool], reproj_err, 999.0

        h_img, w_img = curr_gray.shape[:2]
        # Reject wild off-screen explosion
        if (
            new_corners[:, 0].min() < -0.5 * w_img
            or new_corners[:, 0].max() > 1.5 * w_img
            or new_corners[:, 1].min() < -0.5 * h_img
            or new_corners[:, 1].max() > 1.5 * h_img
        ):
            return False, None, None, dst[inliers_bool], dst[~inliers_bool], reproj_err, 999.0

        max_shift = float(np.max(np.linalg.norm(new_corners - self._corners, axis=1)))
        self._lk_pts = dst[inliers_bool].reshape(-1, 1, 2).astype(np.float32)

        return (
            True,
            new_corners.astype(np.float32),
            new_grid_corners.astype(np.float32),
            dst[inliers_bool],
            dst[~inliers_bool],
            reproj_err,
            max_shift,
        )

    def _refine_pose_against_reference(self, curr_gray: np.ndarray) -> bool:
        """Align tracked pose directly against reference warped grid using ORB features (no full detection)."""
        if (
            self._ref_warped_gray is None
            or self._ref_orb_desc is None
            or self._ref_orb_kp is None
            or self._H is None
            or self._grid_corners is None
            or self._corners is None
        ):
            return False

        out_w = self._cols * self._cell_size
        out_h = self._rows * self._cell_size
        curr_warped = cv2.warpPerspective(curr_gray, self._H, (out_w, out_h))
        kp_cur, desc_cur = self._orb.detectAndCompute(curr_warped, None)
        if desc_cur is None or len(kp_cur) < 12:
            return False

        matches = self._bf.match(self._ref_orb_desc, desc_cur)
        if len(matches) < 12:
            return False
        matches = sorted(matches, key=lambda m: m.distance)[:80]

        src_pts = np.float32([self._ref_orb_kp[m.queryIdx].pt for m in matches])
        dst_pts = np.float32([kp_cur[m.trainIdx].pt for m in matches])
        H_delta, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 3.0)
        if H_delta is None or mask is None or int(mask.sum()) < 10:
            return False

        # Only apply gentle drift correction (reject giant outlier snaps)
        shift = np.linalg.norm(
            cv2.perspectiveTransform(
                np.array([[[0, 0], [out_w, out_h]]], dtype=np.float32), H_delta
            ).reshape(2, 2)
            - np.array([[0, 0], [out_w, out_h]], dtype=np.float32),
            axis=1,
        ).max()
        if shift > 25.0:
            return False

        H_new = H_delta @ self._H
        H_new_inv = np.linalg.inv(H_new)
        dst_rect = np.array(
            [[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32
        ).reshape(-1, 1, 2)
        refined_grid_corners = cv2.perspectiveTransform(dst_rect, H_new_inv).reshape(4, 2)
        if not _is_valid_quad(refined_grid_corners):
            return False

        # Map outer corners via H_inv @ H_prev
        delta_frame = H_new_inv @ self._H
        refined_corners = cv2.perspectiveTransform(
            self._corners.reshape(-1, 1, 2), delta_frame
        ).reshape(4, 2)
        if not _is_valid_quad(refined_corners):
            return False

        self._H = H_new
        self._H_inv = H_new_inv
        self._grid_corners = refined_grid_corners.astype(np.float32)
        self._corners = refined_corners.astype(np.float32)
        return True

    def _init_vote_buffers(self) -> None:
        self._read_frames_collected = 0
        self._best_rot_k = None
        self._vote_scores = [
            [defaultdict(float) for _ in range(self._cols)] for _ in range(self._rows)
        ]
        self._vote_counts = [[0 for _ in range(self._cols)] for _ in range(self._rows)]

    def _accumulate_votes(self, preds: List[List[CellPrediction]]) -> List[List[CellPrediction]]:
        assert self._vote_scores is not None and self._vote_counts is not None
        for r in range(self._rows):
            for c in range(self._cols):
                p = preds[r][c]
                if p.is_empty:
                    continue
                self._vote_counts[r][c] += 1
                for ch, sc in p.candidates:
                    self._vote_scores[r][c][ch] += float(sc)

        voted: List[List[CellPrediction]] = []
        for r in range(self._rows):
            row_preds: List[CellPrediction] = []
            for c in range(self._cols):
                scores_dict = self._vote_scores[r][c]
                cnt = max(1, self._vote_counts[r][c])
                if not scores_dict:
                    row_preds.append(preds[r][c])
                    continue
                sorted_cands = sorted(
                    ((ch, sc / float(cnt)) for ch, sc in scores_dict.items()),
                    key=lambda kv: kv[1],
                    reverse=True,
                )[: self.config.ocr.top_k]
                row_preds.append(
                    CellPrediction(
                        row=r,
                        col=c,
                        char=sorted_cands[0][0],
                        confidence=float(np.clip(sorted_cands[0][1], 0.0, 1.0)),
                        candidates=sorted_cands,
                        holes=preds[r][c].holes,
                        aspect_ratio=preds[r][c].aspect_ratio,
                        raw_char=preds[r][c].raw_char,
                        raw_confidence=preds[r][c].raw_confidence,
                        is_empty=False,
                    )
                )
            voted.append(row_preds)
        return voted

    def _run_full_detection(self, frame_bgr: np.ndarray, curr_gray: np.ndarray) -> GridDetection:
        self.full_detection_count += 1
        det = self.grid_detector.detect(
            frame_bgr, downscale_width=self.config.video.downscale_width
        )
        return det

    def step(self, frame_bgr: np.ndarray) -> FrameStateSnapshot:
        """Advance state machine by one frame and return pose, matches, and diagnostics."""
        self.frame_index += 1
        curr_gray = FramePreprocessor.to_gray(frame_bgr)
        full_det_ran = False
        inliers = np.empty((0, 2), dtype=np.float32)
        outliers = np.empty((0, 2), dtype=np.float32)
        reproj_err = 0.0
        blur_score = 0.0
        is_blurred = False

        # --- STATE: SEARCH ---
        if self.state == TrackingState.SEARCH:
            det = self._run_full_detection(frame_bgr, curr_gray)
            full_det_ran = True
            if det.found and det.corners_frame is not None and det.grid_corners_frame is not None:
                self._corners = det.corners_frame
                self._grid_corners = det.grid_corners_frame
                self._H = det.homography
                self._H_inv = det.homography_inv
                self._rows = det.rows
                self._cols = det.cols
                self._cell_size = det.cell_size
                self._occluded_mask = np.zeros((self._rows, self._cols), dtype=bool)
                self._lock_stable_count = 1
                self._lk_pts = _seed_lk_points_in_grid(
                    curr_gray, self._corners, max_points=self.config.tracker.max_lk_points
                )
                self.state = TrackingState.LOCK
                # In single-frame / snapshot mode (lock<=1 and vote<=1), complete READ immediately
                if (
                    self.config.tracker.lock_stable_frames <= 1
                    and self.config.tracker.read_vote_frames <= 1
                    and det.warped_gray is not None
                ):
                    self._init_vote_buffers()
                    preds, matches, best_rot_k = self.letter_reader.read_best_orientation(
                        det.warped_gray,
                        self._rows,
                        self._cols,
                        self.words,
                        self.search_engine,
                        allow_tolerant=True,
                        free_path=(self.config.search_mode == "freepath"),
                    )
                    self._best_rot_k = best_rot_k
                    self._ref_warped_gray = det.warped_gray.copy()
                    self._ref_occ_norm_small = None
                    self._predictions = preds
                    self._word_matches = matches
                    self._last_char_matrix = tuple(
                        tuple(cell.char for cell in row) for row in preds
                    )
                    self._results_version += 1
                    kp, desc = self._orb.detectAndCompute(self._ref_warped_gray, None)
                    self._ref_orb_kp = list(kp) if kp is not None else []
                    self._ref_orb_desc = desc
                    self._track_frames_since_sync = 0
                    self.state = TrackingState.TRACK
                elif self.config.tracker.lock_stable_frames <= 1:
                    self._init_vote_buffers()
                    self.state = TrackingState.READ

        # --- STATE: LOCK ---
        elif self.state == TrackingState.LOCK:
            ok, new_c, new_gc, inliers, outliers, reproj_err, max_shift = self._track_lk_step(
                curr_gray
            )
            if not ok or new_c is None or new_gc is None:
                self._lost_count = 1
                self.state = TrackingState.LOST
            else:
                self._corners = new_c
                self._grid_corners = new_gc
                self._H, self._H_inv = self._compute_warp_homography_from_grid_corners(new_gc)

                out_w = self._cols * self._cell_size
                out_h = self._rows * self._cell_size
                warped_gray = cv2.warpPerspective(curr_gray, self._H, (out_w, out_h))
                blur_score = measure_normalized_sharpness(warped_gray)
                is_blurred = blur_score < self.config.video.blur_laplacian_threshold

                if (
                    not is_blurred
                    and max_shift <= self.config.tracker.lock_corner_tol_px
                ):
                    self._lock_stable_count += 1
                else:
                    self._lock_stable_count = max(0, self._lock_stable_count - 1)

                if self._lk_pts.shape[0] < self.config.tracker.max_lk_points // 2:
                    self._lk_pts = _seed_lk_points_in_grid(
                        curr_gray, self._corners, max_points=self.config.tracker.max_lk_points
                    )

                if self._lock_stable_count >= self.config.tracker.lock_stable_frames:
                    self._init_vote_buffers()
                    self.state = TrackingState.READ

        # --- STATE: READ ---
        elif self.state == TrackingState.READ:
            ok, new_c, new_gc, inliers, outliers, reproj_err, max_shift = self._track_lk_step(
                curr_gray
            )
            if not ok or new_c is None or new_gc is None:
                self._lost_count = 1
                self.state = TrackingState.LOST
            else:
                self._corners = new_c
                self._grid_corners = new_gc
                self._H, self._H_inv = self._compute_warp_homography_from_grid_corners(new_gc)

                out_w = self._cols * self._cell_size
                out_h = self._rows * self._cell_size
                warped_gray = cv2.warpPerspective(curr_gray, self._H, (out_w, out_h))
                blur_score = measure_normalized_sharpness(warped_gray)
                is_blurred = (
                    blur_score < self.config.video.blur_laplacian_threshold
                    or max_shift > self.config.tracker.lock_corner_tol_px * 1.4
                )

                if not is_blurred:
                    if self._best_rot_k is None:
                        preds, matches, best_rot_k = self.letter_reader.read_best_orientation(
                            warped_gray,
                            self._rows,
                            self._cols,
                            self.words,
                            self.search_engine,
                            allow_tolerant=True,
                            free_path=(self.config.search_mode == "freepath"),
                        )
                        self._best_rot_k = best_rot_k
                        self._ref_warped_gray = warped_gray.copy()
                        self._ref_occ_norm_small = None
                    else:
                        # Subsequent voting frames reuse determined orientation
                        from .ocr import _rotate_coords_to_canonical, _rotate_image

                        rot_img = _rotate_image(warped_gray, self._best_rot_k)
                        r_rows, r_cols = (
                            (self._rows, self._cols)
                            if self._best_rot_k % 2 == 0
                            else (self._cols, self._rows)
                        )
                        preds_rot = self.letter_reader.read_grid(rot_img, r_rows, r_cols)
                        preds = [[None for _ in range(self._cols)] for _ in range(self._rows)]
                        for rr in range(r_rows):
                            for cc in range(r_cols):
                                cr, ccc = _rotate_coords_to_canonical(
                                    rr, cc, self._best_rot_k, self._rows, self._cols
                                )
                                p = preds_rot[rr][cc]
                                preds[cr][ccc] = CellPrediction(
                                    row=cr,
                                    col=ccc,
                                    char=p.char,
                                    confidence=p.confidence,
                                    candidates=p.candidates,
                                    holes=p.holes,
                                    aspect_ratio=p.aspect_ratio,
                                    raw_char=p.raw_char,
                                    raw_confidence=p.raw_confidence,
                                    is_empty=p.is_empty,
                                )

                    voted_preds = self._accumulate_votes(preds)
                    self._read_frames_collected += 1

                    if self._read_frames_collected >= self.config.tracker.read_vote_frames:
                        self._predictions = voted_preds
                        char_matrix = tuple(
                            tuple(cell.char for cell in row) for row in voted_preds
                        )
                        if char_matrix != self._last_char_matrix:
                            # Search on canonical orientation mapped properly via best_rot_k:
                            # Since voted_preds are in canonical coords, running search on canonical
                            # finds all words regardless of orientation (as all 8 directions work!).
                            # Wait: verify! A word written E in rot_k=1 is S in canonical coords —
                            # all 8 directions are invariant to 90-degree rotations!
                            # AND cell coordinates remain directly in canonical space!
                            self._word_matches = self.search_engine.search_all(
                                voted_preds,
                                self.words,
                                allow_tolerant=True,
                                free_path=(self.config.search_mode == "freepath"),
                            )
                            self._last_char_matrix = char_matrix
                            self._results_version += 1

                        if self._ref_warped_gray is not None:
                            kp, desc = self._orb.detectAndCompute(self._ref_warped_gray, None)
                            self._ref_orb_kp = list(kp) if kp is not None else []
                            self._ref_orb_desc = desc
                        self._occluded_mask = np.zeros((self._rows, self._cols), dtype=bool)
                        self._track_frames_since_sync = 0
                        self.state = TrackingState.TRACK

                if self._lk_pts.shape[0] < self.config.tracker.max_lk_points // 2:
                    self._lk_pts = _seed_lk_points_in_grid(
                        curr_gray, self._corners, max_points=self.config.tracker.max_lk_points
                    )

        # --- STATE: TRACK ---
        elif self.state == TrackingState.TRACK:
            ok, new_c, new_gc, inliers, outliers, reproj_err, _ = self._track_lk_step(curr_gray)
            if not ok or new_c is None or new_gc is None:
                self._lost_count = 1
                self.state = TrackingState.LOST
            else:
                self._corners = new_c
                self._grid_corners = new_gc
                self._H, self._H_inv = self._compute_warp_homography_from_grid_corners(new_gc)
                self._track_frames_since_sync += 1

                # Periodic zero-drift alignment against reference warped grid (uses ORB, NOT full detection)
                if (
                    self._track_frames_since_sync >= self.config.tracker.orb_refresh_interval
                    or self._lk_pts.shape[0] < self.config.tracker.min_inliers * 2
                ):
                    self._refine_pose_against_reference(curr_gray)
                    self._track_frames_since_sync = 0

                out_w = self._cols * self._cell_size
                out_h = self._rows * self._cell_size
                warped_curr = cv2.warpPerspective(curr_gray, self._H, (out_w, out_h))
                blur_score = measure_normalized_sharpness(warped_curr)
                is_blurred = blur_score < self.config.video.blur_laplacian_threshold

                if self._ref_warped_gray is not None and not is_blurred:
                    if self._ref_occ_norm_small is None:
                        self._ref_occ_norm_small = _prep_occ_norm(
                            self._ref_warped_gray, self._rows, self._cols, sub_cs=16
                        )
                    occ_mask, median_ncc = _compute_cell_occlusion_and_similarity(
                        self._ref_warped_gray,
                        warped_curr,
                        self._rows,
                        self._cols,
                        self._cell_size,
                        self.config.tracker.occlusion_corr_thresh,
                        ref_norm_small=self._ref_occ_norm_small,
                    )
                    occ_ratio = float(occ_mask.mean())

                    # Sheet replacement check: almost entire board changed simultaneously -> re-search
                    if (
                        median_ncc < self.config.tracker.sheet_change_corr_thresh
                        and occ_ratio > 0.65
                    ):
                        self._last_char_matrix = None
                        self._word_matches = []
                        self._predictions = []
                        self._results_version += 1
                        self.state = TrackingState.SEARCH
                    else:
                        if self._occluded_mask is None or not np.array_equal(
                            self._occluded_mask, occ_mask
                        ):
                            self._occluded_mask = occ_mask

                # Re-seed LK points on unoccluded visible paper regions when count dips
                if self._lk_pts.shape[0] < int(0.65 * self.config.tracker.max_lk_points):
                    self._lk_pts = _seed_lk_points_in_grid(
                        curr_gray,
                        self._corners,
                        max_points=self.config.tracker.max_lk_points,
                        occluded_mask=self._occluded_mask,
                        H_inv=self._H_inv,
                        cell_size=self._cell_size,
                    )

        # --- STATE: LOST ---
        elif self.state == TrackingState.LOST:
            self._lost_count += 1
            # Attempt quick full re-detection during grace period or reset cleanly to SEARCH
            if self._lost_count >= self.config.tracker.lost_grace_frames:
                self._corners = None
                self._grid_corners = None
                self._H = None
                self._H_inv = None
                self._word_matches = []
                self._predictions = []
                self._occluded_mask = None
                self._last_char_matrix = None
                self._results_version += 1
                self.state = TrackingState.SEARCH

        self._prev_gray = curr_gray
        occ_ratio = float(self._occluded_mask.mean()) if self._occluded_mask is not None else 0.0
        has_pose = (
            self.state in (TrackingState.LOCK, TrackingState.READ, TrackingState.TRACK)
            and self._H_inv is not None
            and self._grid_corners is not None
        )

        return FrameStateSnapshot(
            state=self.state,
            frame_index=self.frame_index,
            has_pose=has_pose,
            corners_frame=self._corners.copy() if self._corners is not None else None,
            grid_corners_frame=(
                self._grid_corners.copy() if self._grid_corners is not None else None
            ),
            homography=self._H.copy() if self._H is not None else None,
            homography_inv=self._H_inv.copy() if self._H_inv is not None else None,
            rows=self._rows,
            cols=self._cols,
            cell_size=self._cell_size,
            predictions=self._predictions,
            word_matches=self._word_matches,
            occluded_mask=(
                self._occluded_mask.copy() if self._occluded_mask is not None else None
            ),
            occlusion_ratio=occ_ratio,
            inlier_points=inliers,
            outlier_points=outliers,
            reprojection_error=reproj_err,
            blur_score=blur_score,
            is_blurred=is_blurred,
            full_detection_ran=full_det_ran,
            full_detection_ratio=self.full_detection_count / float(max(1, self.frame_index)),
            results_version=self._results_version,
            best_rot_k=self._best_rot_k if self._best_rot_k is not None else 0,
        )
