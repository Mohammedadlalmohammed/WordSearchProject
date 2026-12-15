"""Grid frame detection, perspective rectification, dimension inference, and Neighbor Map (T2)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import GridConfig
from .video import FramePreprocessor, downscale_for_detection

# 8-connected neighbor directions: (dr, dc) -> label
DIRECTIONS_8: Dict[Tuple[int, int], str] = {
    (0, 1): "E",
    (0, -1): "W",
    (1, 0): "S",
    (-1, 0): "N",
    (1, 1): "SE",
    (1, -1): "SW",
    (-1, 1): "NE",
    (-1, -1): "NW",
}


@dataclass
class CellInfo:
    """Metadata for a single grid cell in warped and frame coordinates."""

    row: int
    col: int
    warp_center: Tuple[float, float]
    warp_bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
    frame_center: Tuple[float, float]
    neighbors: Dict[Tuple[int, int], Tuple[int, int]]


class NeighborMap:
    """2D grid cell topology and coordinate mapping."""

    def __init__(
        self,
        rows: int,
        cols: int,
        cell_size: int,
        homography_inv: np.ndarray,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.cell_size = cell_size
        self.homography_inv = homography_inv.copy()
        self.cells: Dict[Tuple[int, int], CellInfo] = {}
        self._build()

    def _build(self) -> None:
        centers_warp = np.zeros((self.rows * self.cols, 1, 2), dtype=np.float32)
        idx = 0
        for r in range(self.rows):
            for c in range(self.cols):
                cx = (c + 0.5) * self.cell_size
                cy = (r + 0.5) * self.cell_size
                centers_warp[idx, 0, 0] = cx
                centers_warp[idx, 0, 1] = cy
                idx += 1

        centers_frame = cv2.perspectiveTransform(centers_warp, self.homography_inv)

        idx = 0
        for r in range(self.rows):
            for c in range(self.cols):
                x0 = c * self.cell_size
                y0 = r * self.cell_size
                x1 = x0 + self.cell_size
                y1 = y0 + self.cell_size
                wc = (float(centers_warp[idx, 0, 0]), float(centers_warp[idx, 0, 1]))
                fc = (float(centers_frame[idx, 0, 0]), float(centers_frame[idx, 0, 1]))

                nbrs: Dict[Tuple[int, int], Tuple[int, int]] = {}
                for dr, dc in DIRECTIONS_8:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols:
                        nbrs[(dr, dc)] = (nr, nc)

                self.cells[(r, c)] = CellInfo(
                    row=r,
                    col=c,
                    warp_center=wc,
                    warp_bbox=(x0, y0, x1, y1),
                    frame_center=fc,
                    neighbors=nbrs,
                )
                idx += 1

    def get(self, row: int, col: int) -> CellInfo:
        return self.cells[(row, col)]

    def update_homography_inv(self, homography_inv: np.ndarray) -> None:
        """Reproject frame_center of all cells when pose updates during tracking."""
        self.homography_inv = homography_inv.copy()
        centers_warp = np.array(
            [[self.cells[(r, c)].warp_center] for r in range(self.rows) for c in range(self.cols)],
            dtype=np.float32,
        )
        centers_frame = cv2.perspectiveTransform(centers_warp, self.homography_inv)
        idx = 0
        for r in range(self.rows):
            for c in range(self.cols):
                self.cells[(r, c)].frame_center = (
                    float(centers_frame[idx, 0, 0]),
                    float(centers_frame[idx, 0, 1]),
                )
                idx += 1


@dataclass
class GridDetection:
    """Result of full grid detection and perspective rectification."""

    found: bool
    corners_frame: Optional[np.ndarray] = None       # (4, 2) float32 TL, TR, BR, BL
    grid_corners_frame: Optional[np.ndarray] = None  # (4, 2) float32 exact cell-grid corners
    homography: Optional[np.ndarray] = None          # (3, 3) float64 frame -> warped grid
    homography_inv: Optional[np.ndarray] = None      # (3, 3) float64 warped grid -> frame
    warped_bgr: Optional[np.ndarray] = None
    warped_gray: Optional[np.ndarray] = None
    rows: int = 0
    cols: int = 0
    cell_size: int = 48
    score: float = 0.0
    has_internal_lines: bool = False
    neighbor_map: Optional[NeighborMap] = None
    candidate_count: int = 0
    reason: str = ""


def order_corners_clockwise(pts: np.ndarray) -> np.ndarray:
    """Order 4 quad points consistently as [TL, TR, BR, BL] regardless of rotation."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    # Sort in clockwise image coordinates (increasing angle around centroid:
    # -3pi/4 is TL, -pi/4 is TR, +pi/4 is BR, +3pi/4 is BL)
    order = np.argsort(angles)
    sorted_pts = pts[order]
    # Rotate cyclic list so the point closest to top-left (-3pi/4) comes first
    tl_target = -0.75 * math.pi
    diffs = np.abs(np.arctan2(np.sin(angles[order] - tl_target), np.cos(angles[order] - tl_target)))
    start_idx = int(np.argmin(diffs))
    ordered = np.roll(sorted_pts, -start_idx, axis=0)
    return ordered.astype(np.float32)


def _is_valid_quad(quad: np.ndarray) -> bool:
    """Check convexity, non-degeneracy, side-length ratios, and internal angles."""
    if quad.shape != (4, 2) or not cv2.isContourConvex(quad):
        return False
    pts = order_corners_clockwise(quad)
    edges = [np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)]
    min_e, max_e = min(edges), max(edges)
    if min_e < 20.0 or max_e / min_e > 2.6:
        return False

    # Check all internal angles are reasonable (between 35 and 145 degrees)
    for i in range(4):
        p_prev = pts[(i - 1) % 4]
        p_curr = pts[i]
        p_next = pts[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-6:
            return False
        cos_a = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angle_deg = math.degrees(math.acos(cos_a))
        if angle_deg < 35.0 or angle_deg > 145.0:
            return False
    return True


def _deduplicate_quads(quads: List[np.ndarray], center_tol: float = 14.0) -> List[np.ndarray]:
    """Deduplicate nearly identical quadrilateral contours (preferring crisp outer border edge)."""
    unique: List[np.ndarray] = []
    for q in quads:
        qo = order_corners_clockwise(q)
        qc = qo.mean(axis=0)
        qarea = float(cv2.contourArea(qo))
        merged = False
        for i, u in enumerate(unique):
            uc = u.mean(axis=0)
            uarea = float(cv2.contourArea(u))
            if np.linalg.norm(qc - uc) < center_tol and 0.74 <= (qarea / max(uarea, 1.0)) <= 1.35:
                # Prefer the outer contour of the thick frame border (clean against white paper)
                if qarea > uarea:
                    unique[i] = qo
                merged = True
                break
        if not merged:
            unique.append(qo)
    return unique


def _refine_quad_by_edge_lines(contour: np.ndarray, approx_quad: np.ndarray) -> np.ndarray:
    """Fit straight lines to contour points along each of the 4 sides and intersect them."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    quad = order_corners_clockwise(approx_quad)
    if len(pts) < 16:
        return quad

    # Assign each contour point to its nearest quad edge
    edge_buckets: List[List[np.ndarray]] = [[], [], [], []]
    for p in pts:
        best_e = 0
        best_d = 1e9
        for e in range(4):
            a = quad[e]
            b = quad[(e + 1) % 4]
            ab = b - a
            ab_len2 = float(np.dot(ab, ab))
            if ab_len2 < 1e-6:
                continue
            t = float(np.clip(np.dot(p - a, ab) / ab_len2, 0.0, 1.0))
            proj = a + t * ab
            d = float(np.linalg.norm(p - proj))
            if d < best_d:
                best_d = d
                best_e = e
        if best_d < 8.0:
            edge_buckets[best_e].append(p)

    lines: List[Tuple[float, float, float, float]] = []
    for e in range(4):
        if len(edge_buckets[e]) < 4:
            return quad
        arr = np.array(edge_buckets[e], dtype=np.float32)
        vx, vy, x0, y0 = cv2.fitLine(arr, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append((float(vx), float(vy), float(x0), float(y0)))

    # Intersect line (e-1) and line (e) to get corner e
    refined = np.zeros((4, 2), dtype=np.float32)
    for e in range(4):
        vx1, vy1, x1, y1 = lines[(e - 1) % 4]
        vx2, vy2, x2, y2 = lines[e]
        det = vx1 * (-vy2) - vy1 * (-vx2)
        if abs(det) < 1e-5:
            return quad
        rhs_x = x2 - x1
        rhs_y = y2 - y1
        t1 = (rhs_x * (-vy2) - rhs_y * (-vx2)) / det
        ix = x1 + t1 * vx1
        iy = y1 + t1 * vy1
        if np.linalg.norm([ix - quad[e, 0], iy - quad[e, 1]]) > 15.0:
            return quad
        refined[e] = [ix, iy]

    return order_corners_clockwise(refined)


def _strip_frame_border_components(ink: np.ndarray) -> np.ndarray:
    """Remove black frame strokes and edge fragments hugging the perimeter of a warped grid."""
    h, w = ink.shape[:2]
    cleaned = ink.copy()
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    edge_px = max(3, int(round(0.015 * min(h, w))))
    margin_x = max(5, int(0.06 * w))
    margin_y = max(5, int(0.06 * h))

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[lbl, 0])
        cy = float(centroids[lbl, 1])

        touches_outer_rim = (
            x <= edge_px
            or y <= edge_px
            or (x + bw) >= (w - edge_px)
            or (y + bh) >= (h - edge_px)
        )
        # Remove full-border bars, corner border fragments, or thin strokes flush with outer rim
        if touches_outer_rim:
            in_outer_strip = (
                cx < 0.032 * w
                or cx > 0.968 * w
                or cy < 0.032 * h
                or cy > 0.968 * h
            )
            is_long_bar = bw > 0.28 * w or bh > 0.28 * h
            is_thin_edge_sliver = (bw <= max(5, int(0.02 * w)) and bh > 0.04 * h) or (
                bh <= max(5, int(0.02 * h)) and bw > 0.04 * w
            )
            if in_outer_strip or is_long_bar or is_thin_edge_sliver:
                cleaned[labels == lbl] = 0
                continue

        touches_margin = (
            x <= margin_x
            or y <= margin_y
            or (x + bw) >= (w - margin_x)
            or (y + bh) >= (h - margin_y)
        )
        if touches_margin and (bw > 0.45 * w or bh > 0.45 * h):
            cleaned[labels == lbl] = 0
    return cleaned


def _detect_and_remove_internal_lines(
    ink: np.ndarray,
    min_n: int,
    max_n: int,
) -> Tuple[np.ndarray, Optional[Tuple[int, int, Tuple[int, int, int, int]]]]:
    """Detect internal ruled grid lines if present; return (letter_only_ink, optional (rows, cols, bounds))."""
    h, w = ink.shape[:2]
    # Light 3x3 dilation connects 1-2px ruled lines across slight sub-pixel tilt without bridging letter gaps
    ink_d = cv2.dilate(ink, np.ones((3, 3), dtype=np.uint8), iterations=1)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 4), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 4)))

    h_lines = cv2.morphologyEx(ink_d, cv2.MORPH_OPEN, h_kernel)
    v_lines = cv2.morphologyEx(ink_d, cv2.MORPH_OPEN, v_kernel)

    # Check line projections
    h_proj = (h_lines > 0).mean(axis=1)
    v_proj = (v_lines > 0).mean(axis=0)

    def _find_internal_peaks(profile: np.ndarray, total_len: int, thresh: float = 0.45, min_dist: int = 10) -> List[int]:
        active = np.where(profile > thresh)[0]
        if active.size == 0:
            return []
        groups: List[List[int]] = [[int(active[0])]]
        for idx in active[1:]:
            if int(idx) - groups[-1][-1] <= 4:
                groups[-1].append(int(idx))
            else:
                groups.append([int(idx)])
        centers = [int(round(np.mean(g))) for g in groups]
        # Strip peaks lying on the outer 3% perimeter (outer frame border, not internal dividers)
        margin = max(4, int(round(0.03 * total_len)))
        internal = [c for c in centers if margin <= c <= (total_len - 1 - margin)]
        filtered: List[int] = []
        for c in internal:
            if not filtered or (c - filtered[-1]) >= min_dist:
                filtered.append(c)
        return filtered

    min_step_y = max(8, h // (max_n + 4))
    min_step_x = max(8, w // (max_n + 4))
    ys = _find_internal_peaks(h_proj, h, min_dist=min_step_y)
    xs = _find_internal_peaks(v_proj, w, min_dist=min_step_x)

    # Remove detected straight lines from ink mask so letters remain clean
    line_mask = cv2.bitwise_or(h_lines, v_lines)
    if line_mask.any():
        no_lines = cv2.subtract(ink, line_mask)
    else:
        no_lines = ink

    # Check if internal ys and xs form a regular ruled grid
    if len(ys) >= min_n - 1 and len(xs) >= min_n - 1:
        def _infer_from_internal(coords: List[int], total_len: int) -> Optional[Tuple[int, int, int]]:
            if len(coords) < min_n - 1:
                return None
            diffs = np.diff(coords)
            med = float(np.median(diffs))
            if med <= 6.0:
                return None
            if float(np.std(diffs)) / med > 0.22:
                return None
            n_cells = len(coords) + 1
            if not (min_n <= n_cells <= max_n):
                return None
            x0 = max(0, int(round(coords[0] - med)))
            x1 = min(total_len, int(round(coords[-1] + med)))
            return n_cells, x0, x1

        res_y = _infer_from_internal(ys, h)
        res_x = _infer_from_internal(xs, w)
        if res_y is not None and res_x is not None:
            rows, y0, y1 = res_y
            cols, x0, x1 = res_x
            return no_lines, (rows, cols, (x0, y0, x1, y1))

    return no_lines, None


def _score_1d_periodicity(
    profile: np.ndarray,
    cc_centers: np.ndarray,
    min_n: int,
    max_n: int,
) -> Tuple[int, int, int, float, float]:
    """Infer cell count N in [min_n, max_n] and active bounds [s0, s1] along one axis.

    Returns (best_n, start_px, end_px, quality_score in [0, 1], best_valley_contrast).
    """
    length = len(profile)
    if length < 32 or float(profile.max()) <= 1e-6:
        return min_n, 0, length, 0.0, 0.0

    # Smooth lightly to suppress single-pixel serif spikes
    k = max(3, int(round(length / 160)) | 1)
    smooth = cv2.GaussianBlur(profile.astype(np.float32).reshape(1, -1), (k, 1), 0).ravel()

    # Determine active ink envelope [lx, rx]
    pos = smooth[smooth > 0]
    if pos.size == 0:
        return min_n, 0, length, 0.0, 0.0
    thresh = max(1e-3, 0.14 * float(np.percentile(pos, 90)))
    active_idx = np.where(smooth > thresh)[0]
    if active_idx.size < min_n * 2:
        return min_n, 0, length, 0.0, 0.0

    lx = int(active_idx[0])
    rx = int(active_idx[-1]) + 1
    ink_span = rx - lx
    if ink_span < min_n * 4:
        return min_n, 0, length, 0.0, 0.0

    best_n = min_n
    best_s0 = lx
    best_s1 = rx
    best_score = -1.0
    best_valley = 0.0

    for n in range(min_n, max_n + 1):
        approx_pitch = ink_span / float(n)
        for pad_frac in (0.08, 0.14, 0.20, 0.26):
            pad = pad_frac * approx_pitch
            s0 = max(0.0, lx - pad)
            s1 = min(float(length), rx + pad)
            span = s1 - s0
            pitch = span / float(n)
            if pitch < 5.0:
                continue

            div_vals = []
            center_vals = []
            mid_valley_vals = []
            cell_inks = []

            win_div = max(1, int(round(0.09 * pitch)))
            for i in range(n):
                c0 = s0 + i * pitch
                c1 = c0 + pitch
                i0 = max(0, int(round(c0)))
                i1 = min(length, int(round(c1)))
                if i1 <= i0:
                    continue
                seg = smooth[i0:i1]
                cell_inks.append(float(seg.mean()))

                # Center band [0.30..0.70]
                m0 = min(length - 1, max(0, int(round(c0 + 0.30 * pitch))))
                m1 = min(length, max(m0 + 1, int(round(c0 + 0.70 * pitch))))
                center_vals.append(float(smooth[m0:m1].mean()))

                # Very middle narrow band [0.44..0.56] to catch N_true/2 harmonic
                mv0 = min(length - 1, max(0, int(round(c0 + 0.44 * pitch))))
                mv1 = min(length, max(mv0 + 1, int(round(c0 + 0.56 * pitch))))
                mid_valley_vals.append(float(smooth[mv0:mv1].min()))

                if i > 0:
                    d_pos = int(round(c0))
                    d0 = max(0, d_pos - win_div)
                    d1 = min(length, d_pos + win_div + 1)
                    div_vals.append(float(smooth[d0:d1].min()))

            if not div_vals or not center_vals or not cell_inks:
                continue

            mean_center = float(np.mean(center_vals))
            if mean_center <= 1e-6:
                continue
            mean_div = float(np.mean(div_vals))
            med_cell = float(np.median(cell_inks))
            occupancy = float(np.mean([v > 0.22 * med_cell for v in cell_inks]))

            # Valley depth: 1.0 when dividers hit zero ink and centers have strong ink
            valley_contrast = max(0.0, 1.0 - mean_div / (mean_center + 1e-6))

            # Anti-harmonic check: if mid-cell minimum is very low compared to peak ink,
            # this N might be half of 2*N!
            mean_mid_min = float(np.mean(mid_valley_vals))
            peak_cell = float(np.percentile(center_vals, 80))
            mid_fill_ratio = min(1.0, mean_mid_min / (0.35 * peak_cell + 1e-6))

            # Connected component alignment: fraction of cells with >= 1 CC center inside [0.15..0.85]
            cc_score = 0.5
            if cc_centers.size >= n:
                # Assign each CC center to nearest cell index
                rel = (cc_centers - s0) / pitch
                in_bounds = rel[(rel >= -0.1) & (rel <= n + 0.1)]
                if in_bounds.size > 0:
                    idx_cell = np.clip(np.floor(in_bounds).astype(int), 0, n - 1)
                    frac_in_cell = np.abs(in_bounds - (idx_cell + 0.5))
                    # For true N, centroids cluster tightly near +0.5 inside cells (low mean |frac|)
                    # For N/2, centroids cluster near +0.25 and +0.75 (high |frac - 0.5|!)
                    center_closeness = max(0.0, 1.0 - float(np.mean(frac_in_cell)) * 2.2)
                    unique_cells = len(np.unique(idx_cell)) / float(n)
                    cc_score = 0.55 * unique_cells + 0.45 * center_closeness

            # Combined periodicity score
            score = (
                0.46 * valley_contrast
                + 0.22 * occupancy
                + 0.17 * mid_fill_ratio
                + 0.15 * cc_score
            )

            if score > best_score:
                best_score = score
                best_n = n
                best_s0 = int(round(s0))
                best_s1 = int(round(s1))
                best_valley = valley_contrast

    return best_n, best_s0, best_s1, float(np.clip(best_score, 0.0, 1.0)), float(best_valley)


def _evaluate_warped_candidate(
    warped_gray: np.ndarray,
    config: GridConfig,
) -> Tuple[float, int, int, Tuple[int, int, int, int], bool]:
    """Evaluate a 320x320 warped quad candidate for regular NxM letter grid structure.

    Returns (score, rows, cols, bounds(x0,y0,x1,y1), has_internal_lines).
    """
    h, w = warped_gray.shape[:2]
    norm = FramePreprocessor.background_normalization(warped_gray)
    ink = FramePreprocessor.binarize(norm, method="adaptive", invert=True, block_size=21, c_val=10)
    # Check and remove internal ruled grid lines BEFORE stripping frame components
    # (so ruled grids whose internal lines weld to the outer border keep their line geometry)
    ink_letters, ruled_info = _detect_and_remove_internal_lines(
        ink, config.min_grid_size, config.max_grid_size
    )
    ink_letters = _strip_frame_border_components(ink_letters)

    # Extract letter-like connected components to reject prose text / blanks / margins
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(ink_letters, connectivity=8)
    valid_cx: List[float] = []
    valid_cy: List[float] = []
    heights: List[int] = []
    min_h = max(4, int(0.022 * h))
    max_h = int(0.16 * h)
    max_w = int(0.16 * w)

    clean_ink = np.zeros_like(ink_letters)
    for lbl in range(1, num_labels):
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if min_h <= bh <= max_h and 2 <= bw <= max_w and area >= 8:
            clean_ink[labels == lbl] = 255
            valid_cx.append(float(centroids[lbl, 0]))
            valid_cy.append(float(centroids[lbl, 1]))
            heights.append(bh)

    min_expected_letters = int(0.55 * config.min_grid_size * config.min_grid_size)
    if len(heights) < min_expected_letters:
        return 0.0, 0, 0, (0, 0, w, h), False

    # Uniform letter height check (prose with giant titles or mixed widgets has wide IQR)
    med_h = float(np.median(heights))
    iqr_h = float(np.percentile(heights, 75) - np.percentile(heights, 25))
    height_consistency = max(0.0, 1.0 - (iqr_h / max(med_h, 1.0)) * 1.4)

    if ruled_info is not None:
        rows, cols, bounds = ruled_info
        x0, y0, x1, y1 = bounds
        proj_score = 0.92
    else:
        proj_x = (clean_ink > 0).sum(axis=0).astype(np.float32)
        proj_y = (clean_ink > 0).sum(axis=1).astype(np.float32)
        cx_arr = np.array(valid_cx, dtype=np.float32)
        cy_arr = np.array(valid_cy, dtype=np.float32)

        cols, x0, x1, score_x, valley_x = _score_1d_periodicity(
            proj_x, cx_arr, config.min_grid_size, config.max_grid_size
        )
        rows, y0, y1, score_y, valley_y = _score_1d_periodicity(
            proj_y, cy_arr, config.min_grid_size, config.max_grid_size
        )
        # Reject prose text / irregular layouts lacking periodic valleys on BOTH axes
        if min(valley_x, valley_y) < 0.45 or min(score_x, score_y) < 0.65:
            return 0.0, 0, 0, (0, 0, w, h), False
        bounds = (x0, y0, x1, y1)
        proj_score = math.sqrt(max(0.0, score_x) * max(0.0, score_y))

    # Reject candidates with large empty margins (typical of outer paper edge enclosing title/word list!)
    span_w_ratio = (x1 - x0) / float(w)
    span_h_ratio = (y1 - y0) / float(h)
    coverage_score = min(1.0, (span_w_ratio * span_h_ratio) / 0.68)

    # Cell occupancy check across the inferred RxC grid
    cell_w = (x1 - x0) / float(max(cols, 1))
    cell_h = (y1 - y0) / float(max(rows, 1))
    # Reject strongly non-square inferred cells unless perspective aspect caused tiny skew
    if cell_w < 4.0 or cell_h < 4.0:
        return 0.0, 0, 0, bounds, ruled_info is not None

    non_empty_cells = 0
    for r in range(rows):
        cy0 = max(0, int(round(y0 + r * cell_h)))
        cy1 = min(h, int(round(y0 + (r + 1) * cell_h)))
        for c in range(cols):
            cx0 = max(0, int(round(x0 + c * cell_w)))
            cx1 = min(w, int(round(x0 + (c + 1) * cell_w)))
            if clean_ink[cy0:cy1, cx0:cx1].any():
                non_empty_cells += 1

    cell_fill_ratio = non_empty_cells / float(rows * cols)
    if cell_fill_ratio < 0.65:
        return 0.0, 0, 0, bounds, ruled_info is not None

    total_score = (
        0.48 * proj_score
        + 0.24 * coverage_score
        + 0.16 * cell_fill_ratio
        + 0.12 * height_consistency
    )
    return float(total_score), rows, cols, bounds, ruled_info is not None


class GridDetector:
    """Detects a printed Word Search grid frame, rectifies perspective, and maps cells (T2)."""

    def __init__(self, config: Optional[GridConfig] = None) -> None:
        self.config = config or GridConfig()

    def _extract_quad_candidates(self, gray_small: np.ndarray) -> List[np.ndarray]:
        h, w = gray_small.shape[:2]
        img_area = float(h * w)
        min_area = self.config.min_area_ratio * img_area
        max_area = self.config.max_area_ratio * img_area

        # Gentle 3x3 smoothing preserves thin frame edges on downscaled images;
        # adaptiveThreshold already handles uneven illumination without BG-norm halos.
        blur = cv2.GaussianBlur(gray_small, (3, 3), 0)

        block_sz = max(15, (min(h, w) // 16) | 1)
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_sz, 7
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

        # Also extract Canny edges as backup for low-contrast frames
        edges = cv2.Canny(blur, 45, 140)
        edges_dil = cv2.dilate(edges, kernel, iterations=1)

        raw_quads: List[np.ndarray] = []
        # Extract from un-dilated threshold first (most geometrically accurate), then closed & Canny backup
        for use_line_fit, binary_map in ((True, thresh), (True, closed), (False, edges_dil)):
            contours, _ = cv2.findContours(binary_map, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:35]
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_area or area > max_area:
                    continue
                peri = float(cv2.arcLength(cnt, True))
                for eps in (0.012, 0.018, 0.025, 0.032):
                    approx = cv2.approxPolyDP(cnt, eps * peri, True)
                    if len(approx) == 4:
                        q = approx.reshape(4, 2).astype(np.float32)
                        if _is_valid_quad(q):
                            if use_line_fit:
                                q = _refine_quad_by_edge_lines(cnt, q)
                            if _is_valid_quad(q):
                                raw_quads.append(q)
                        break

        return _deduplicate_quads(raw_quads)

    def detect(
        self,
        frame_bgr: np.ndarray,
        downscale_width: int = 640,
    ) -> GridDetection:
        """Detect Word Search grid on downscaled frame, refine corners and warp on full frame."""
        small_bgr, scale = downscale_for_detection(frame_bgr, target_width=downscale_width)
        small_gray = FramePreprocessor.to_gray(small_bgr)
        full_gray = FramePreprocessor.to_gray(frame_bgr)

        candidates = self._extract_quad_candidates(small_gray)
        if not candidates:
            return GridDetection(found=False, candidate_count=0, reason="No quadrilateral candidates")

        eval_size = 320
        dst_eval = np.array(
            [[0, 0], [eval_size - 1, 0], [eval_size - 1, eval_size - 1], [0, eval_size - 1]],
            dtype=np.float32,
        )

        best_score = -1.0
        best_quad_small: Optional[np.ndarray] = None
        best_rows = 0
        best_cols = 0
        best_bounds = (0, 0, eval_size, eval_size)
        best_lines = False

        for quad_small in candidates:
            H_eval = cv2.getPerspectiveTransform(quad_small, dst_eval)
            warped_eval = cv2.warpPerspective(small_gray, H_eval, (eval_size, eval_size))
            score, rows, cols, bounds, has_lines = _evaluate_warped_candidate(
                warped_eval, self.config
            )
            if score > best_score:
                best_score = score
                best_quad_small = quad_small
                best_rows = rows
                best_cols = cols
                best_bounds = bounds
                best_lines = has_lines

        if best_quad_small is None or best_score < self.config.min_candidate_score:
            return GridDetection(
                found=False,
                candidate_count=len(candidates),
                reason=f"No valid letter grid found (best_score={best_score:.2f})",
            )

        # Map corners back to full-resolution frame and refine with Sub-pixel accuracy
        corners_full = (best_quad_small / float(scale)).astype(np.float32)
        h_full, w_full = full_gray.shape[:2]
        # Clamp inside image before cornerSubPix
        corners_full[:, 0] = np.clip(corners_full[:, 0], 1.0, w_full - 2.0)
        corners_full[:, 1] = np.clip(corners_full[:, 1], 1.0, h_full - 2.0)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
        refined = cv2.cornerSubPix(
            full_gray,
            corners_full.reshape(-1, 1, 2),
            self.config.subpix_win,
            (-1, -1),
            criteria,
        ).reshape(4, 2)
        refined = order_corners_clockwise(refined)

        # Compute high-res intermediate warp (at 512x512) to extract exact grid bounds cleanly
        inter_size = 512
        dst_inter = np.array(
            [[0, 0], [inter_size, 0], [inter_size, inter_size], [0, inter_size]],
            dtype=np.float32,
        )
        H_inter = cv2.getPerspectiveTransform(refined, dst_inter)
        warped_inter_gray = cv2.warpPerspective(full_gray, H_inter, (inter_size, inter_size))

        # Re-estimate exact cell bounds on crisp full-resolution warp
        _, rows_hi, cols_hi, bounds_hi, has_lines_hi = _evaluate_warped_candidate(
            warped_inter_gray, self.config
        )
        if rows_hi >= self.config.min_grid_size and cols_hi >= self.config.min_grid_size:
            rows, cols = rows_hi, cols_hi
            x0, y0, x1, y1 = bounds_hi
            has_lines = has_lines_hi
        else:
            rows, cols = best_rows, best_cols
            s_ratio = inter_size / float(eval_size)
            x0 = int(round(best_bounds[0] * s_ratio))
            y0 = int(round(best_bounds[1] * s_ratio))
            x1 = int(round(best_bounds[2] * s_ratio))
            y1 = int(round(best_bounds[3] * s_ratio))
            has_lines = best_lines

        cell_size = self.config.warp_cell_size
        out_w = cols * cell_size
        out_h = rows * cell_size

        # Compose final homography directly mapping full frame -> square-cell canonical grid (out_w x out_h)
        src_crop = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        dst_final = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float32)
        A_crop = cv2.getPerspectiveTransform(src_crop, dst_final)
        H_final = (A_crop @ H_inter).astype(np.float64)
        H_inv = np.linalg.inv(H_final)

        warped_bgr = cv2.warpPerspective(frame_bgr, H_final, (out_w, out_h))
        warped_gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY)

        # Project exact cell-grid corners back into frame space
        grid_corners_frame = cv2.perspectiveTransform(
            dst_final.reshape(-1, 1, 2), H_inv
        ).reshape(4, 2)

        neighbor_map = NeighborMap(rows=rows, cols=cols, cell_size=cell_size, homography_inv=H_inv)

        return GridDetection(
            found=True,
            corners_frame=refined,
            grid_corners_frame=grid_corners_frame,
            homography=H_final,
            homography_inv=H_inv,
            warped_bgr=warped_bgr,
            warped_gray=warped_gray,
            rows=rows,
            cols=cols,
            cell_size=cell_size,
            score=best_score,
            has_internal_lines=has_lines,
            neighbor_map=neighbor_map,
            candidate_count=len(candidates),
            reason="OK",
        )
