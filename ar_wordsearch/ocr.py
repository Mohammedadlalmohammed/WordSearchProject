"""Classical Template Matching OCR with Connected Components, Secondary Features, and 4-Orientation Resolution (T3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import string
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import OCRConfig
from .grid import _detect_and_remove_internal_lines
from .search import CellPrediction, WordMatchResult, WordOccurrence, WordSearchEngine
from .video import FramePreprocessor

LETTERS = list(string.ascii_uppercase)

EXPECTED_HOLES: Dict[str, int] = {
    "A": 1,
    "B": 2,
    "D": 1,
    "O": 1,
    "P": 1,
    "Q": 1,
    "R": 1,
}


@dataclass
class GlyphFeatures:
    """Isolated glyph canvas and secondary structural features."""

    valid: bool
    canvas: np.ndarray          # float32 normalized glyph on canvas_size x canvas_size
    holes: int = 0
    aspect_ratio: float = 1.0
    left_edge_straightness: float = 0.0
    bottom_right_excess: float = 0.0
    bottom_width_ratio: float = 0.0
    bbox_height: int = 0


def _isolate_and_normalize_glyph(
    bin_patch: np.ndarray,
    canvas_size: int,
    inner_box: int,
    apply_soft_blur: bool = True,
    min_area_frac: float = 0.012,
) -> GlyphFeatures:
    """Isolate main letter via Connected Components, compute secondary features, and normalize size/position."""
    ph, pw = bin_patch.shape[:2]
    if ph < 4 or pw < 4 or not bin_patch.any():
        return GlyphFeatures(
            valid=False,
            canvas=np.zeros((canvas_size, canvas_size), dtype=np.float32),
        )

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        bin_patch, connectivity=8
    )
    if num_labels <= 1:
        return GlyphFeatures(
            valid=False,
            canvas=np.zeros((canvas_size, canvas_size), dtype=np.float32),
        )

    patch_area = float(ph * pw)
    min_area = max(4, int(min_area_frac * patch_area))
    cx_mid, cy_mid = pw * 0.5, ph * 0.5

    # Score candidate components (favor central, substantial area; reject frame-border lines)
    valid_components: List[Tuple[int, float]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        # Reject obvious thin border fragments touching outer 1px margin
        touches_border = x <= 0 or y <= 0 or (x + bw) >= pw or (y + bh) >= ph
        is_line_fragment = (bw > 0.82 * pw and bh <= max(3, int(0.14 * ph))) or (
            bh > 0.82 * ph and bw <= max(3, int(0.14 * pw))
        )
        if touches_border and is_line_fragment:
            continue

        dist = abs(centroids[lbl, 0] - cx_mid) / max(pw, 1.0) + abs(
            centroids[lbl, 1] - cy_mid
        ) / max(ph, 1.0)
        if touches_border and dist > 0.65 and area < 0.08 * patch_area:
            continue

        comp_score = float(area) / (1.0 + 1.5 * dist)
        valid_components.append((lbl, comp_score))

    if not valid_components:
        return GlyphFeatures(
            valid=False,
            canvas=np.zeros((canvas_size, canvas_size), dtype=np.float32),
        )

    valid_components.sort(key=lambda item: item[1], reverse=True)
    primary_lbl = valid_components[0][0]
    primary_area = float(stats[primary_lbl, cv2.CC_STAT_AREA])

    px0 = int(stats[primary_lbl, cv2.CC_STAT_LEFT])
    py0 = int(stats[primary_lbl, cv2.CC_STAT_TOP])
    px1 = px0 + int(stats[primary_lbl, cv2.CC_STAT_WIDTH])
    py1 = py0 + int(stats[primary_lbl, cv2.CC_STAT_HEIGHT])

    kept_mask = (labels == primary_lbl).astype(np.uint8) * 255
    margin = max(3, int(0.16 * max(pw, ph)))
    for lbl, _ in valid_components[1:]:
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if area < 0.18 * primary_area:
            continue
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        x2 = x + int(stats[lbl, cv2.CC_STAT_WIDTH])
        y2 = y + int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if (
            x <= px1 + margin
            and x2 >= px0 - margin
            and y <= py1 + margin
            and y2 >= py0 - margin
        ):
            kept_mask[labels == lbl] = 255

    ys, xs = np.where(kept_mask > 0)
    if ys.size == 0:
        return GlyphFeatures(
            valid=False,
            canvas=np.zeros((canvas_size, canvas_size), dtype=np.float32),
        )

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = kept_mask[y0:y1, x0:x1]
    bh, bw = crop.shape[:2]
    aspect_ratio = bw / float(max(bh, 1))

    # Secondary Feature 1: Holes count using RETR_CCOMP on 2px zero-padded binary crop
    padded = cv2.copyMakeBorder(crop, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = 0
    if hierarchy is not None and len(contours) > 0:
        min_hole_area = max(3.0, 0.012 * bw * bh)
        for idx, cnt in enumerate(contours):
            if hierarchy[0][idx][3] != -1 and cv2.contourArea(cnt) >= min_hole_area:
                holes += 1

    # Secondary Feature 2: Left-edge straightness (separates D from O/Q)
    r_start = int(0.18 * bh)
    r_end = max(r_start + 1, int(0.82 * bh))
    left_band_w = max(1, int(round(0.22 * bw)))
    left_rows = (crop[r_start:r_end, :left_band_w] > 0).any(axis=1)
    left_edge_straightness = float(left_rows.mean()) if left_rows.size > 0 else 0.0

    # Secondary Feature 3: Bottom-right tail excess (separates Q from O)
    br_y0 = int(0.65 * bh)
    br_x0 = int(0.65 * bw)
    bl_x1 = max(1, int(0.35 * bw))
    br_ink = float((crop[br_y0:, br_x0:] > 0).mean()) if br_y0 < bh and br_x0 < bw else 0.0
    bl_ink = float((crop[br_y0:, :bl_x1] > 0).mean()) if br_y0 < bh else 0.0
    bottom_right_excess = br_ink - bl_ink

    # Secondary Feature 4: Bottom row span width ratio (separates U from V)
    bot_y = min(bh - 1, max(0, int(round(0.86 * bh))))
    bot_cols = np.where(crop[bot_y, :] > 0)[0]
    if bot_cols.size > 0:
        bottom_width_ratio = float(bot_cols.max() - bot_cols.min() + 1) / float(max(bw, 1))
    else:
        bottom_width_ratio = 0.0

    # Aspect-preserving resize so longest side fits inner_box
    scale = inner_box / float(max(bw, bh))
    new_w = max(1, int(round(bw * scale)))
    new_h = max(1, int(round(bh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    ox = (canvas_size - new_w) // 2
    oy = (canvas_size - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized.astype(np.float32) / 255.0

    if apply_soft_blur:
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.55)

    return GlyphFeatures(
        valid=True,
        canvas=canvas,
        holes=holes,
        aspect_ratio=aspect_ratio,
        left_edge_straightness=left_edge_straightness,
        bottom_right_excess=bottom_right_excess,
        bottom_width_ratio=bottom_width_ratio,
        bbox_height=bh,
    )


def _apply_secondary_disambiguation(
    raw_scores: Dict[str, float],
    feat: GlyphFeatures,
    use_secondary: bool = True,
) -> Dict[str, float]:
    """Adjust raw template NCC scores using holes, aspect ratio, and local stroke geometry."""
    if not use_secondary:
        return dict(raw_scores)

    adj: Dict[str, float] = {}
    holes_reliable = feat.bbox_height >= 16

    for ch, base_score in raw_scores.items():
        score = base_score

        # 1. Hole count consistency (O/Q/D/A/P/R=1, B=2, others=0)
        if holes_reliable:
            exp_h = EXPECTED_HOLES.get(ch, 0)
            if feat.holes == exp_h:
                score += 0.035
            else:
                score -= 0.055

        # 2. Aspect ratio priors for I vs L / M / W
        ar = feat.aspect_ratio
        if ch == "I":
            if ar <= 0.42:
                score += 0.04
            elif ar >= 0.62:
                score -= 0.08
        elif ch == "L":
            if ar <= 0.34:
                score -= 0.06
        elif ch in ("M", "W"):
            if ar <= 0.54:
                score -= 0.06

        # 3. D vs O/Q (strict straight left edge so bold/blurred 'O' is not misclassified as 'D')
        if feat.left_edge_straightness >= 0.94:
            if ch == "D":
                score += 0.03
            elif ch in ("O", "Q"):
                score -= 0.025

        # 4. Q vs O (bottom-right tail excess)
        if feat.bottom_right_excess >= 0.055:
            if ch == "Q":
                score += 0.035
            elif ch == "O":
                score -= 0.025
        elif abs(feat.bottom_right_excess) <= 0.03:
            if ch == "O":
                score += 0.02

        # 5. U vs V (bottom stroke span width)
        if feat.bottom_width_ratio > 0:
            if feat.bottom_width_ratio >= 0.56:
                if ch == "U":
                    score += 0.025
                elif ch == "V":
                    score -= 0.03
            elif feat.bottom_width_ratio <= 0.36:
                if ch == "V":
                    score += 0.025
                elif ch == "U":
                    score -= 0.03

        adj[ch] = float(np.clip(score, 0.0, 1.0))
    return adj


def _rotate_coords_to_canonical(
    r_rot: int,
    c_rot: int,
    rot_k: int,
    canon_rows: int,
    canon_cols: int,
) -> Tuple[int, int]:
    """Map cell (r_rot, c_rot) in rotated grid back to canonical (r, c) in rot_k=0 grid."""
    if rot_k == 0:
        return r_rot, c_rot
    if rot_k == 1:  # 90 deg CW: (r, c) -> (c, canon_rows - 1 - r)
        return canon_rows - 1 - c_rot, r_rot
    if rot_k == 2:  # 180 deg
        return canon_rows - 1 - r_rot, canon_cols - 1 - c_rot
    if rot_k == 3:  # 270 deg CW (90 CCW): (r, c) -> (canon_cols - 1 - c, r)
        return c_rot, canon_cols - 1 - r_rot
    raise ValueError(f"Invalid rot_k: {rot_k}")


def _rotate_image(img: np.ndarray, rot_k: int) -> np.ndarray:
    k = rot_k % 4
    if k == 0:
        return img
    if k == 1:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return cv2.rotate(img, cv2.ROTATE_180)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)


class LetterReader:
    """Multi-font classical Template Matching OCR with secondary features and 4-orientation voting (T3)."""

    def __init__(
        self,
        config: Optional[OCRConfig] = None,
        assets_path: Optional[Path] = None,
    ) -> None:
        self.config = config or OCRConfig()
        self.templates: List[Tuple[str, str, np.ndarray]] = []  # (font_name, letter, tmpl_32x32_f32)
        self.font_names: List[str] = []
        self._load_templates(assets_path)

    def _load_templates(self, assets_path: Optional[Path]) -> None:
        if assets_path is None:
            assets_path = Path(__file__).resolve().parent / "assets" / "ttf_glyphs.npz"

        tmpl_sz = self.config.template_size
        inner = self.config.inner_box_size

        if assets_path.exists():
            data = np.load(assets_path, allow_pickle=False)
            fonts = [str(f) for f in data["fonts"]]
            letters = [str(ch) for ch in data["letters"]]
            glyphs = data["glyphs"]  # (num_fonts, 26, 64, 64)
            self.font_names = fonts

            for fi, fname in enumerate(fonts):
                for li, ch in enumerate(letters):
                    raw = glyphs[fi, li]
                    _, bw = cv2.threshold(raw, 110, 255, cv2.THRESH_BINARY)
                    feat = _isolate_and_normalize_glyph(bw, tmpl_sz, inner)
                    if feat.valid:
                        self.templates.append((fname, ch, feat.canvas))
            if self.templates:
                return

        # Fallback: generate >= 4 OpenCV Hershey fonts directly
        hershey_specs = [
            ("hershey_simplex", cv2.FONT_HERSHEY_SIMPLEX, 2),
            ("hershey_duplex", cv2.FONT_HERSHEY_DUPLEX, 2),
            ("hershey_complex", cv2.FONT_HERSHEY_COMPLEX, 2),
            ("hershey_triplex", cv2.FONT_HERSHEY_TRIPLEX, 2),
        ]
        self.font_names = [spec[0] for spec in hershey_specs]
        for fname, hfont, thick in hershey_specs:
            for ch in LETTERS:
                raw = np.zeros((64, 64), dtype=np.uint8)
                (tw, th), _ = cv2.getTextSize(ch, hfont, 1.5, thick)
                org = ((64 - tw) // 2, (64 + th) // 2)
                cv2.putText(raw, ch, org, hfont, 1.5, 255, thick, cv2.LINE_AA)
                _, bw = cv2.threshold(raw, 110, 255, cv2.THRESH_BINARY)
                feat = _isolate_and_normalize_glyph(bw, tmpl_sz, inner)
                if feat.valid:
                    self.templates.append((fname, ch, feat.canvas))

    def _binarize_warped_grid(self, warped_gray: np.ndarray, rows: int, cols: int) -> np.ndarray:
        norm = FramePreprocessor.background_normalization(warped_gray, kernel_scale=0.16)
        h, w = norm.shape[:2]
        cell_px = max(8, min(h // max(rows, 1), w // max(cols, 1)))
        block_sz = max(13, int(round(cell_px * 0.72)) | 1)
        ink = FramePreprocessor.binarize(
            norm, method="adaptive", invert=True, block_size=block_sz, c_val=11
        )
        # Remove any internal grid lines if present
        ink_clean, _ = _detect_and_remove_internal_lines(ink, min_n=min(rows, cols), max_n=max(rows, cols))
        return ink_clean

    def read_cell_patch(
        self,
        cell_bin: np.ndarray,
        row: int = 0,
        col: int = 0,
        use_secondary_features: bool = True,
    ) -> CellPrediction:
        """Recognize a single binary white-on-black cell patch (returns top-3 candidates)."""
        feat = _isolate_and_normalize_glyph(
            cell_bin, self.config.canvas_size, self.config.inner_box_size
        )
        if not feat.valid:
            return CellPrediction(
                row=row,
                col=col,
                char="?",
                confidence=0.0,
                candidates=[("?", 0.0)],
                is_empty=True,
            )

        raw_scores: Dict[str, float] = {ch: 0.0 for ch in LETTERS}
        for _, ch, tmpl in self.templates:
            res = cv2.matchTemplate(feat.canvas, tmpl, cv2.TM_CCOEFF_NORMED)
            score = float(np.clip(res.max(), 0.0, 1.0))
            if score > raw_scores[ch]:
                raw_scores[ch] = score

        raw_sorted = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)
        adj_scores = _apply_secondary_disambiguation(
            raw_scores, feat, use_secondary=use_secondary_features
        )
        adj_sorted = sorted(adj_scores.items(), key=lambda kv: kv[1], reverse=True)
        top_k = adj_sorted[: self.config.top_k]

        return CellPrediction(
            row=row,
            col=col,
            char=top_k[0][0],
            confidence=top_k[0][1],
            candidates=top_k,
            holes=feat.holes,
            aspect_ratio=feat.aspect_ratio,
            raw_char=raw_sorted[0][0],
            raw_confidence=raw_sorted[0][1],
            is_empty=False,
        )

    def read_grid(
        self,
        warped_gray: np.ndarray,
        rows: int,
        cols: int,
        use_secondary_features: bool = True,
    ) -> List[List[CellPrediction]]:
        """Read all RxC cells efficiently using tiled-atlas OpenCV cv2.matchTemplate."""
        h, w = warped_gray.shape[:2]
        ink = self._binarize_warped_grid(warped_gray, rows, cols)

        cell_h = h / float(rows)
        cell_w = w / float(cols)
        canvas_sz = self.config.canvas_size
        tmpl_sz = self.config.template_size
        stride = canvas_sz + 4  # >= canvas_sz + (canvas_sz - tmpl_sz) so no neighbor overlap
        margin_range = canvas_sz - tmpl_sz + 1  # 5x5 shift search

        atlas = np.zeros((rows * stride, cols * stride), dtype=np.float32)
        features_grid: List[List[GlyphFeatures]] = []

        for r in range(rows):
            row_feats: List[GlyphFeatures] = []
            y0 = int(round(r * cell_h))
            y1 = int(round((r + 1) * cell_h))
            for c in range(cols):
                x0 = int(round(c * cell_w))
                x1 = int(round((c + 1) * cell_w))
                gray_patch = warped_gray[y0:y1, x0:x1]
                # Contrast guard for blank patches (permissive for dark shadows)
                if gray_patch.size == 0 or (float(gray_patch.max()) - float(gray_patch.min())) < 10.0:
                    feat = GlyphFeatures(
                        valid=False,
                        canvas=np.zeros((canvas_sz, canvas_sz), dtype=np.float32),
                    )
                else:
                    cell_bin = ink[y0:y1, x0:x1]
                    feat = _isolate_and_normalize_glyph(
                        cell_bin, canvas_sz, self.config.inner_box_size
                    )
                row_feats.append(feat)
                if feat.valid:
                    ay = r * stride
                    ax = c * stride
                    atlas[ay : ay + canvas_sz, ax : ax + canvas_sz] = feat.canvas
            features_grid.append(row_feats)

        # Accumulate max raw NCC score per (row, col, letter) across all fonts
        raw_matrix = np.zeros((rows, cols, len(LETTERS)), dtype=np.float32)
        letter_to_idx = {ch: idx for idx, ch in enumerate(LETTERS)}

        for _, ch, tmpl in self.templates:
            res = cv2.matchTemplate(atlas, tmpl, cv2.TM_CCOEFF_NORMED)
            li = letter_to_idx[ch]
            for r in range(rows):
                ry = r * stride
                for c in range(cols):
                    if not features_grid[r][c].valid:
                        continue
                    rx = c * stride
                    val = float(res[ry : ry + margin_range, rx : rx + margin_range].max())
                    if val > raw_matrix[r, c, li]:
                        raw_matrix[r, c, li] = val

        predictions: List[List[CellPrediction]] = []
        for r in range(rows):
            pred_row: List[CellPrediction] = []
            for c in range(cols):
                feat = features_grid[r][c]
                if not feat.valid:
                    pred_row.append(
                        CellPrediction(
                            row=r,
                            col=c,
                            char="?",
                            confidence=0.0,
                            candidates=[("?", 0.0)],
                            is_empty=True,
                        )
                    )
                    continue

                raw_scores = {
                    LETTERS[i]: float(np.clip(raw_matrix[r, c, i], 0.0, 1.0))
                    for i in range(len(LETTERS))
                }
                raw_sorted = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)
                adj_scores = _apply_secondary_disambiguation(
                    raw_scores, feat, use_secondary=use_secondary_features
                )
                adj_sorted = sorted(adj_scores.items(), key=lambda kv: kv[1], reverse=True)
                top_k = adj_sorted[: self.config.top_k]

                pred_row.append(
                    CellPrediction(
                        row=r,
                        col=c,
                        char=top_k[0][0],
                        confidence=top_k[0][1],
                        candidates=top_k,
                        holes=feat.holes,
                        aspect_ratio=feat.aspect_ratio,
                        raw_char=raw_sorted[0][0],
                        raw_confidence=raw_sorted[0][1],
                        is_empty=False,
                    )
                )
            predictions.append(pred_row)
        return predictions

    def read_best_orientation(
        self,
        warped_gray: np.ndarray,
        rows: int,
        cols: int,
        words: Sequence[str],
        search_engine: WordSearchEngine,
        allow_tolerant: bool = True,
        use_secondary_features: bool = True,
        free_path: bool = False,
    ) -> Tuple[List[List[CellPrediction]], List[WordMatchResult], int]:
        """Try all 4 rotations (0, 90, 180, 270 deg) and select orientation by found words.

        Returns (canonical_predictions_in_rot0_coords, canonical_word_matches, best_rot_k).
        """
        best_score = -1.0
        best_rot_k = 0
        best_preds_rot: Optional[List[List[CellPrediction]]] = None
        best_matches_rot: Optional[List[WordMatchResult]] = None

        for rot_k in range(4):
            rot_img = _rotate_image(warped_gray, rot_k)
            rot_rows, rot_cols = (rows, cols) if rot_k % 2 == 0 else (cols, rows)
            preds_rot = self.read_grid(
                rot_img, rot_rows, rot_cols, use_secondary_features=use_secondary_features
            )
            matches_rot = search_engine.search_all(
                preds_rot, words, allow_tolerant=allow_tolerant, free_path=free_path
            )

            exact_count = sum(1 for m in matches_rot if m.found and not m.uncertain)
            uncertain_count = sum(1 for m in matches_rot if m.found and m.uncertain)
            word_conf_sum = sum(m.score for m in matches_rot if m.found)
            cell_confs = [
                cell.confidence
                for row in preds_rot
                for cell in row
                if not cell.is_empty
            ]
            mean_cell_conf = float(np.mean(cell_confs)) if cell_confs else 0.0

            # Orientation decided primarily by found words, not raw confidence alone
            orient_score = (
                10.0 * exact_count
                + 2.5 * uncertain_count
                + 1.0 * word_conf_sum
                + 0.25 * mean_cell_conf
            )
            if orient_score > best_score:
                best_score = orient_score
                best_rot_k = rot_k
                best_preds_rot = preds_rot
                best_matches_rot = matches_rot

        assert best_preds_rot is not None and best_matches_rot is not None

        # Map rotated predictions & word cell coordinates back into canonical rot_k=0 frame coords
        canon_preds: List[List[Optional[CellPrediction]]] = [
            [None for _ in range(cols)] for _ in range(rows)
        ]
        rot_rows = len(best_preds_rot)
        rot_cols = len(best_preds_rot[0])
        for rr in range(rot_rows):
            for cc in range(rot_cols):
                cr, ccc = _rotate_coords_to_canonical(rr, cc, best_rot_k, rows, cols)
                p = best_preds_rot[rr][cc]
                canon_preds[cr][ccc] = CellPrediction(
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

        final_preds: List[List[CellPrediction]] = [
            [cell for cell in row if cell is not None] for row in canon_preds
        ]

        canon_matches: List[WordMatchResult] = []
        for m in best_matches_rot:
            if not m.found:
                canon_matches.append(m)
                continue

            canon_occs: List[WordOccurrence] = []
            for occ in m.all_occurrences:
                c_cells = [
                    _rotate_coords_to_canonical(rr, cc, best_rot_k, rows, cols)
                    for rr, cc in occ.cells
                ]
                c_start = c_cells[0]
                if len(c_cells) >= 2:
                    c_dir = (c_cells[1][0] - c_cells[0][0], c_cells[1][1] - c_cells[0][1])
                else:
                    c_dir = occ.direction
                c_subs = [
                    (_rotate_coords_to_canonical(sr, sc, best_rot_k, rows, cols), old_c, new_c)
                    for (sr, sc), old_c, new_c in occ.substitutions
                ]
                canon_occs.append(
                    WordOccurrence(
                        word=occ.word,
                        start_cell=c_start,
                        direction=c_dir,
                        direction_name=occ.direction_name,
                        cells=c_cells,
                        uncertain=occ.uncertain,
                        substitutions=c_subs,
                        score=occ.score,
                    )
                )

            primary = canon_occs[0]
            canon_matches.append(
                WordMatchResult(
                    word=m.word,
                    found=True,
                    uncertain=m.uncertain,
                    status=m.status,
                    start_cell=primary.start_cell,
                    direction=primary.direction,
                    direction_name=primary.direction_name,
                    cells=primary.cells,
                    all_occurrences=canon_occs,
                    substitutions=primary.substitutions,
                    score=m.score,
                )
            )

        return final_preds, canon_matches, best_rot_k
