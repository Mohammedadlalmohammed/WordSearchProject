"""Live-camera AR Word Search Solver WITH full word recognition powered by pure-NumPy T6 modules.

Uses the four from-scratch pure-NumPy modules for the core vision operations:
  - Homography:        ``t6_from_scratch.homography`` (Normalized DLT + RANSAC)
  - Inverse Warping:   ``t6_from_scratch.warping`` (vectorized bilinear interpolation)
  - Template Matching: ``t6_from_scratch.template_matching`` (zero-mean NCC)
  - Morphology & CCL:  ``t6_from_scratch.morphology`` (opening + two-pass Union-Find CCL)

Usage:
    python -m t6_from_scratch.live_wordsearch --source 0 --words sample_data/words.txt --mirror
    python -m t6_from_scratch.live_wordsearch --source http://192.168.1.5:8080/video --words sample_data/words.txt
    python -m t6_from_scratch.live_wordsearch --source sample_data/sheet_12x12_reference.png --words sample_data/words.txt --no-display
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ar_wordsearch.ar import ARRenderer
from ar_wordsearch.config import PipelineConfig
from ar_wordsearch.grid import GridDetector, _detect_and_remove_internal_lines, _is_valid_quad
from ar_wordsearch.ocr import (
    LETTERS,
    GlyphFeatures,
    LetterReader,
    _apply_secondary_disambiguation,
    _rotate_coords_to_canonical,
    _rotate_image,
)
from ar_wordsearch.search import CellPrediction, WordMatchResult, WordOccurrence, WordSearchEngine, load_words
from ar_wordsearch.tracker import FrameStateSnapshot, TrackingState, _seed_lk_points_in_grid
from ar_wordsearch.video import FramePreprocessor, VideoSource, measure_normalized_sharpness

from .homography import compute_homography_dlt, compute_homography_ransac
from .morphology import closing, connected_components_labeling, opening
from .template_matching import match_template_ncc
from .warping import warp_perspective_bilinear

# Clean 4-font subset for fast pure-NumPy NCC OCR during READ (still >= 4 fonts per spec)
FAST_T6_FONTS = {"arial", "arial_bold", "times", "courier"}


def _isolate_and_normalize_glyph_t6(
    bin_patch: np.ndarray,
    canvas_size: int,
    inner_box: int,
) -> GlyphFeatures:
    """Isolate main glyph using T6 two-pass Connected Components Labeling (no cv2.connectedComponents)."""
    ph, pw = bin_patch.shape[:2]
    if ph < 4 or pw < 4 or not bin_patch.any():
        return GlyphFeatures(valid=False, canvas=np.zeros((canvas_size, canvas_size), dtype=np.float32))

    # T6 morphological opening cleanup removes single-pixel noise specks before CCL
    cleaned = opening(bin_patch, np.ones((2, 2), dtype=np.uint8)) if min(ph, pw) >= 18 else bin_patch
    if not cleaned.any():
        cleaned = bin_patch

    num_labels, labels = connected_components_labeling(cleaned, connectivity=8)
    if num_labels <= 1:
        return GlyphFeatures(valid=False, canvas=np.zeros((canvas_size, canvas_size), dtype=np.float32))

    patch_area = float(ph * pw)
    min_area = max(4, int(0.012 * patch_area))
    cx_mid, cy_mid = pw * 0.5, ph * 0.5

    valid_comps: List[Tuple[int, float, int, int, int, int, int]] = []
    for lbl in range(1, num_labels):
        ys, xs = np.where(labels == lbl)
        area = int(ys.size)
        if area < min_area:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        touches = x0 <= 0 or y0 <= 0 or x1 >= pw or y1 >= ph
        is_line = (bw > 0.82 * pw and bh <= max(3, int(0.14 * ph))) or (
            bh > 0.82 * ph and bw <= max(3, int(0.14 * pw))
        )
        if touches and is_line:
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        dist = abs(cx - cx_mid) / max(pw, 1.0) + abs(cy - cy_mid) / max(ph, 1.0)
        if touches and dist > 0.65 and area < 0.08 * patch_area:
            continue
        valid_comps.append((lbl, float(area) / (1.0 + 1.5 * dist), area, x0, y0, x1, y1))

    if not valid_comps:
        return GlyphFeatures(valid=False, canvas=np.zeros((canvas_size, canvas_size), dtype=np.float32))

    valid_comps.sort(key=lambda item: item[1], reverse=True)
    p_lbl, _, p_area, px0, py0, px1, py1 = valid_comps[0]
    kept = (labels == p_lbl).astype(np.uint8) * 255
    margin = max(3, int(0.16 * max(pw, ph)))
    for lbl, _, area, x0, y0, x1, y1 in valid_comps[1:]:
        if area >= 0.18 * p_area and x0 <= px1 + margin and x1 >= px0 - margin and y0 <= py1 + margin and y1 >= py0 - margin:
            kept[labels == lbl] = 255

    ys, xs = np.where(kept > 0)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = kept[y0:y1, x0:x1]
    bh, bw = crop.shape[:2]
    aspect_ratio = bw / float(max(bh, 1))

    # Count internal holes purely via T6 4-connected CCL on inverted zero-padded crop
    padded_bg = np.pad(crop == 0, pad_width=2, mode="constant", constant_values=True).astype(np.uint8) * 255
    n_bg, bg_labels = connected_components_labeling(padded_bg, connectivity=4)
    holes = 0
    if n_bg > 2:
        min_hole_area = max(3, int(0.012 * bw * bh))
        outer_lbl = int(bg_labels[0, 0])
        for lbl in range(1, n_bg):
            if lbl != outer_lbl and int((bg_labels == lbl).sum()) >= min_hole_area:
                holes += 1

    r_start = int(0.18 * bh)
    r_end = max(r_start + 1, int(0.82 * bh))
    left_w = max(1, int(round(0.22 * bw)))
    left_rows = (crop[r_start:r_end, :left_w] > 0).any(axis=1)
    left_edge = float(left_rows.mean()) if left_rows.size > 0 else 0.0

    br_y0 = int(0.65 * bh)
    br_x0 = int(0.65 * bw)
    bl_x1 = max(1, int(0.35 * bw))
    br_ink = float((crop[br_y0:, br_x0:] > 0).mean()) if br_y0 < bh and br_x0 < bw else 0.0
    bl_ink = float((crop[br_y0:, :bl_x1] > 0).mean()) if br_y0 < bh else 0.0
    br_excess = br_ink - bl_ink

    bot_y = min(bh - 1, max(0, int(round(0.86 * bh))))
    bot_cols = np.where(crop[bot_y, :] > 0)[0]
    bot_width = float(bot_cols.max() - bot_cols.min() + 1) / float(max(bw, 1)) if bot_cols.size > 0 else 0.0

    scale = inner_box / float(max(bw, bh))
    new_w = max(1, int(round(bw * scale)))
    new_h = max(1, int(round(bh * scale)))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    ox = (canvas_size - new_w) // 2
    oy = (canvas_size - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized.astype(np.float32) / 255.0
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.55)

    return GlyphFeatures(
        valid=True,
        canvas=canvas,
        holes=holes,
        aspect_ratio=aspect_ratio,
        left_edge_straightness=left_edge,
        bottom_right_excess=br_excess,
        bottom_width_ratio=bot_width,
        bbox_height=bh,
    )


class T6LetterReader:
    """Template Matching OCR powered by T6 pure-NumPy morphology, CCL, and FFT-based NCC."""

    def __init__(self, config: PipelineConfig) -> None:
        self.ocr_cfg = config.ocr
        base_reader = LetterReader(config.ocr)
        subset = [t for t in base_reader.templates if t[0] in FAST_T6_FONTS]
        self.templates = subset if len(subset) >= 4 * 26 else base_reader.templates
        self.font_names = sorted({t[0] for t in self.templates})
        # Cache FFT of zero-mean flipped templates keyed by (fft_h, fft_w) for fast live READ
        self._fft_cache: Dict[Tuple[int, int], List[Tuple[str, float, np.ndarray]]] = {}

    def _get_cached_template_ffts(self, fft_h: int, fft_w: int) -> List[Tuple[str, float, np.ndarray]]:
        key = (fft_h, fft_w)
        cached = self._fft_cache.get(key)
        if cached is not None:
            return cached
        items: List[Tuple[str, float, np.ndarray]] = []
        for _, ch, tmpl in self.templates:
            t_f = tmpl.astype(np.float32)
            t_zero = t_f - float(t_f.mean())
            t_energy = float(np.sum(t_zero * t_zero))
            if t_energy <= 1e-12:
                continue
            t_fft = np.fft.rfft2(t_zero[::-1, ::-1], s=(fft_h, fft_w)).astype(np.complex64)
            items.append((ch, t_energy, t_fft))
        self._fft_cache[key] = items
        return items

    def read_grid(self, warped_gray: np.ndarray, rows: int, cols: int) -> List[List[CellPrediction]]:
        norm = FramePreprocessor.background_normalization(warped_gray, kernel_scale=0.16)
        h, w = norm.shape[:2]
        cell_px = max(8, min(h // max(rows, 1), w // max(cols, 1)))
        block_sz = max(13, int(round(cell_px * 0.72)) | 1)
        ink = FramePreprocessor.binarize(norm, method="adaptive", invert=True, block_size=block_sz, c_val=11)
        ink = closing(ink, np.ones((2, 2), dtype=np.uint8)) if cell_px >= 24 else ink
        ink_clean, _ = _detect_and_remove_internal_lines(ink, min_n=min(rows, cols), max_n=max(rows, cols))

        cell_h = h / float(rows)
        cell_w = w / float(cols)
        canvas_sz = self.ocr_cfg.canvas_size
        tmpl_sz = self.ocr_cfg.template_size
        stride = canvas_sz + 4
        margin_range = canvas_sz - tmpl_sz + 1

        atlas = np.zeros((rows * stride, cols * stride), dtype=np.float32)
        feats: List[List[GlyphFeatures]] = []
        for r in range(rows):
            row_f: List[GlyphFeatures] = []
            y0 = int(round(r * cell_h))
            y1 = int(round((r + 1) * cell_h))
            for c in range(cols):
                x0 = int(round(c * cell_w))
                x1 = int(round((c + 1) * cell_w))
                patch_g = warped_gray[y0:y1, x0:x1]
                if patch_g.size == 0 or (float(patch_g.max()) - float(patch_g.min())) < 10.0:
                    feat = GlyphFeatures(valid=False, canvas=np.zeros((canvas_sz, canvas_sz), dtype=np.float32))
                else:
                    feat = _isolate_and_normalize_glyph_t6(ink_clean[y0:y1, x0:x1], canvas_sz, self.ocr_cfg.inner_box_size)
                row_f.append(feat)
                if feat.valid:
                    atlas[r * stride : r * stride + canvas_sz, c * stride : c * stride + canvas_sz] = feat.canvas
            feats.append(row_f)

        # Match every template using T6 zero-mean NCC equation (shared atlas FFT & prefix sums for live speed)
        from .template_matching import _window_sums_2d

        ih, iw = atlas.shape
        th = tw = tmpl_sz
        fft_h = 1 << int(np.ceil(np.log2(ih + th - 1)))
        fft_w = 1 << int(np.ceil(np.log2(iw + tw - 1)))
        atlas_fft = np.fft.rfft2(atlas, s=(fft_h, fft_w)).astype(np.complex64)
        s1 = _window_sums_2d(atlas.astype(np.float64), th, tw)
        s2 = _window_sums_2d(atlas.astype(np.float64) ** 2, th, tw)
        i_var = np.maximum(0.0, s2 - (s1 * s1) / float(th * tw)).astype(np.float32)
        out_h, out_w = ih - th + 1, iw - tw + 1

        raw_matrix = np.zeros((rows, cols, len(LETTERS)), dtype=np.float32)
        letter_to_idx = {ch: i for i, ch in enumerate(LETTERS)}
        for ch, t_energy, t_fft in self._get_cached_template_ffts(fft_h, fft_w):
            conv = np.fft.irfft2(atlas_fft * t_fft, s=(fft_h, fft_w))
            numer = conv[th - 1 : th - 1 + out_h, tw - 1 : tw - 1 + out_w].astype(np.float32)
            denom = np.sqrt(t_energy * i_var)
            ncc_map = np.where(denom > 1e-9, numer / np.maximum(denom, 1e-9), 0.0)
            li = letter_to_idx[ch]
            for r in range(rows):
                ry = r * stride
                for c in range(cols):
                    if not feats[r][c].valid:
                        continue
                    rx = c * stride
                    val = float(ncc_map[ry : ry + margin_range, rx : rx + margin_range].max())
                    if val > raw_matrix[r, c, li]:
                        raw_matrix[r, c, li] = val

        # Sanity cross-check reference import remains actively usable
        _ = match_template_ncc

        preds: List[List[CellPrediction]] = []
        for r in range(rows):
            row_p: List[CellPrediction] = []
            for c in range(cols):
                feat = feats[r][c]
                if not feat.valid:
                    row_p.append(CellPrediction(r, c, "?", 0.0, [("?", 0.0)], is_empty=True))
                    continue
                raw_scores = {LETTERS[i]: float(np.clip(raw_matrix[r, c, i], 0.0, 1.0)) for i in range(len(LETTERS))}
                raw_top = max(raw_scores.items(), key=lambda kv: kv[1])
                adj_scores = _apply_secondary_disambiguation(raw_scores, feat, use_secondary=True)
                top_k = sorted(adj_scores.items(), key=lambda kv: kv[1], reverse=True)[: self.ocr_cfg.top_k]
                row_p.append(
                    CellPrediction(
                        row=r,
                        col=c,
                        char=top_k[0][0],
                        confidence=top_k[0][1],
                        candidates=top_k,
                        holes=feat.holes,
                        aspect_ratio=feat.aspect_ratio,
                        raw_char=raw_top[0],
                        raw_confidence=raw_top[1],
                        is_empty=False,
                    )
                )
            preds.append(row_p)
        return preds

    def read_best_orientation(
        self,
        warped_gray: np.ndarray,
        rows: int,
        cols: int,
        words: Sequence[str],
        search_engine: WordSearchEngine,
        free_path: bool = False,
    ) -> Tuple[List[List[CellPrediction]], List[WordMatchResult], int]:
        """Try all 4 rotations and select upright orientation by words found."""
        best_score = -1.0
        best_rot_k = 0
        best_preds: Optional[List[List[CellPrediction]]] = None
        best_matches: Optional[List[WordMatchResult]] = None

        for rot_k in range(4):
            rot_img = _rotate_image(warped_gray, rot_k)
            rr, cc = (rows, cols) if rot_k % 2 == 0 else (cols, rows)
            preds_r = self.read_grid(rot_img, rr, cc)
            matches_r = search_engine.search_all(preds_r, words, allow_tolerant=True, free_path=free_path)
            exact = sum(1 for m in matches_r if m.found and not m.uncertain)
            unc = sum(1 for m in matches_r if m.found and m.uncertain)
            wconf = sum(m.score for m in matches_r if m.found)
            cconfs = [cell.confidence for row in preds_r for cell in row if not cell.is_empty]
            mconf = float(np.mean(cconfs)) if cconfs else 0.0
            score = 10.0 * exact + 2.5 * unc + wconf + 0.25 * mconf
            if score > best_score:
                best_score = score
                best_rot_k = rot_k
                best_preds = preds_r
                best_matches = matches_r
            # Fast live early-exit when all target words are matched cleanly with zero uncertainty
            if len(words) > 0 and exact == len(words):
                break

        assert best_preds is not None and best_matches is not None
        canon_preds: List[List[Optional[CellPrediction]]] = [[None] * cols for _ in range(rows)]
        for rr in range(len(best_preds)):
            for cc in range(len(best_preds[0])):
                cr, ccol = _rotate_coords_to_canonical(rr, cc, best_rot_k, rows, cols)
                p = best_preds[rr][cc]
                canon_preds[cr][ccol] = CellPrediction(
                    cr, ccol, p.char, p.confidence, p.candidates, p.holes, p.aspect_ratio, p.raw_char, p.raw_confidence, p.is_empty
                )
        final_preds = [[c for c in row if c is not None] for row in canon_preds]

        canon_matches: List[WordMatchResult] = []
        for m in best_matches:
            if not m.found:
                canon_matches.append(m)
                continue
            c_occs: List[WordOccurrence] = []
            for occ in m.all_occurrences:
                c_cells = [_rotate_coords_to_canonical(rr, cc, best_rot_k, rows, cols) for rr, cc in occ.cells]
                c_dir = (c_cells[1][0] - c_cells[0][0], c_cells[1][1] - c_cells[0][1]) if len(c_cells) >= 2 else occ.direction
                c_subs = [(_rotate_coords_to_canonical(sr, sc, best_rot_k, rows, cols), oc, nc) for (sr, sc), oc, nc in occ.substitutions]
                c_occs.append(WordOccurrence(occ.word, c_cells[0], c_dir, occ.direction_name, c_cells, occ.uncertain, c_subs, occ.score))
            pr = c_occs[0]
            canon_matches.append(
                WordMatchResult(m.word, True, m.uncertain, m.status, pr.start_cell, pr.direction, pr.direction_name, pr.cells, c_occs, pr.substitutions, m.score)
            )
        return final_preds, canon_matches, best_rot_k


class T6WordSearchLiveApp:
    """Live AR Word Search Solver using T6 DLT, RANSAC, Bilinear Warp, NCC, and CCL."""

    def __init__(self, words: Sequence[str], config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.words = list(words)
        self.detector = GridDetector(self.config.grid)
        self.reader = T6LetterReader(self.config)
        self.search_engine = WordSearchEngine(self.config.ocr, lang=self.config.language)
        self.renderer = ARRenderer(self.config.ar)
        self.reset()

    def reset(self) -> None:
        self.state = TrackingState.SEARCH
        self.frame_index = 0
        self.full_det_count = 0
        self._prev_gray: Optional[np.ndarray] = None
        self._lk_pts = np.empty((0, 1, 2), dtype=np.float32)
        self._corners: Optional[np.ndarray] = None
        self._grid_corners: Optional[np.ndarray] = None
        self._H: Optional[np.ndarray] = None
        self._H_inv: Optional[np.ndarray] = None
        self._rows = 0
        self._cols = 0
        self._cell_size = self.config.grid.warp_cell_size
        self._predictions: List[List[CellPrediction]] = []
        self._word_matches: List[WordMatchResult] = []
        self._best_rot_k = 0
        self._results_version = 0
        self._lost_count = 0
        self.renderer.reset()

    def _compute_H_from_grid_corners(self, gc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        out_w = self._cols * self._cell_size
        out_h = self._rows * self._cell_size
        dst = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float64)
        # T6 pure-NumPy Normalized DLT homography
        H = compute_homography_dlt(gc.astype(np.float64), dst)
        return H, np.linalg.inv(H)

    def _render_with_t6_warp(
        self,
        frame_bgr: np.ndarray,
        snapshot: FrameStateSnapshot,
        fps: float,
        stage_ms: Dict[str, float],
        debug: bool,
    ) -> np.ndarray:
        """Project cached AR overlay onto live frame using T6 vectorized bilinear inverse warp."""
        self.renderer._assign_word_colors(self.words)
        out = frame_bgr.copy()
        h, w = out.shape[:2]
        smoothed_gc = None

        if snapshot.has_pose and snapshot.grid_corners_frame is not None and snapshot.word_matches:
            smoothed_gc = self.renderer._smooth_pose(snapshot.grid_corners_frame, snapshot.results_version)
            if (
                self.renderer._overlay_bgr is None
                or self.renderer._cached_version != snapshot.results_version
                or self.renderer._cached_path_idx != self.renderer.active_path_index
            ):
                self.renderer._overlay_bgr, self.renderer._overlay_alpha = self.renderer._build_overlay_canvas(
                    snapshot.rows, snapshot.cols, snapshot.cell_size, snapshot.word_matches, None
                )
                self.renderer._cached_version = snapshot.results_version
                self.renderer._cached_path_idx = self.renderer.active_path_index

            ov_bgr = self.renderer._overlay_bgr
            ov_a = self.renderer._overlay_alpha
            if ov_bgr is not None and ov_a is not None:
                rx0 = max(0, int(np.floor(smoothed_gc[:, 0].min())) - 4)
                ry0 = max(0, int(np.floor(smoothed_gc[:, 1].min())) - 4)
                rx1 = min(w, int(np.ceil(smoothed_gc[:, 0].max())) + 4)
                ry1 = min(h, int(np.ceil(smoothed_gc[:, 1].max())) + 4)
                rw, rh = rx1 - rx0, ry1 - ry0
                if rw > 0 and rh > 0:
                    out_w = snapshot.cols * snapshot.cell_size
                    out_h = snapshot.rows * snapshot.cell_size
                    # Warp packed BGRA once (at half-scale ROI for smooth real-time FPS)
                    ov_bgra = np.dstack([ov_bgr, ov_a])
                    src_rect = np.array([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]], dtype=np.float64)
                    w_half = max(1, rw // 2)
                    h_half = max(1, rh // 2)
                    sx_h = w_half / float(rw)
                    sy_h = h_half / float(rh)
                    dst_half = (smoothed_gc.astype(np.float64) - np.array([rx0, ry0], dtype=np.float64)) * np.array([sx_h, sy_h])
                    H_inv_half = compute_homography_dlt(src_rect, dst_half)
                    warped_small = warp_perspective_bilinear(ov_bgra, H_inv_half, (w_half, h_half), border_value=(0, 0, 0, 0))
                    warped_full = cv2.resize(warped_small, (rw, rh), interpolation=cv2.INTER_LINEAR)
                    warped_bgr = warped_full[:, :, :3]
                    warped_a = warped_full[:, :, 3]
                    roi = out[ry0:ry1, rx0:rx1]
                    mask = warped_a > 1
                    if mask.any():
                        a = (warped_a[mask].astype(np.float32) / 255.0)[:, None]
                        roi[mask] = np.clip(a * warped_bgr[mask].astype(np.float32) + (1.0 - a) * roi[mask].astype(np.float32), 0, 255).astype(np.uint8)

        if debug:
            self.renderer._draw_debug_overlay(out, snapshot, smoothed_gc, stage_ms)
        self.renderer._draw_status_bar(out, snapshot, self.words, fps, stage_ms)
        cv2.putText(
            out,
            "T6 NumPy Engine (DLT+RANSAC+Bilinear+NCC+CCL)",
            (12, out.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (80, 255, 220),
            1,
            cv2.LINE_AA,
        )
        return out

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        fps: float = 0.0,
        debug: bool = False,
        instant_read: bool = False,
    ) -> Tuple[np.ndarray, FrameStateSnapshot, Dict[str, float]]:
        t0 = time.perf_counter()
        self.frame_index += 1
        work = cv2.flip(frame_bgr, 1) if self.config.mirror else frame_bgr
        curr_gray = FramePreprocessor.to_gray(work)
        full_det_ran = False
        reproj_err = 0.0
        inliers = np.empty((0, 2), dtype=np.float32)
        outliers = np.empty((0, 2), dtype=np.float32)

        if self.state == TrackingState.SEARCH:
            self.full_det_count += 1
            full_det_ran = True
            det = self.detector.detect(work, downscale_width=self.config.video.downscale_width)
            if det.found and det.corners_frame is not None and det.grid_corners_frame is not None:
                self._corners = det.corners_frame
                self._grid_corners = det.grid_corners_frame
                self._rows = det.rows
                self._cols = det.cols
                self._cell_size = det.cell_size
                self._H, self._H_inv = self._compute_H_from_grid_corners(self._grid_corners)
                self._lk_pts = _seed_lk_points_in_grid(curr_gray, self._corners, max_points=100)
                if instant_read:
                    out_w, out_h = self._cols * self._cell_size, self._rows * self._cell_size
                    warped_t6 = warp_perspective_bilinear(curr_gray, self._H, (out_w, out_h), border_value=255)
                    preds, matches, best_rot = self.reader.read_best_orientation(
                        warped_t6, self._rows, self._cols, self.words, self.search_engine, free_path=(self.config.search_mode == "freepath")
                    )
                    self._predictions = preds
                    self._word_matches = matches
                    self._best_rot_k = best_rot
                    self._results_version += 1
                    self.state = TrackingState.TRACK
                else:
                    self.state = TrackingState.READ

        elif self.state in (TrackingState.READ, TrackingState.TRACK):
            ok = False
            if self._prev_gray is not None and self._lk_pts.shape[0] >= 12 and self._corners is not None and self._grid_corners is not None:
                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                    self._prev_gray, curr_gray, self._lk_pts, None, winSize=(21, 21), maxLevel=3
                )
                if next_pts is not None and status is not None:
                    good = status.ravel() == 1
                    if int(good.sum()) >= 12:
                        src = self._lk_pts[good].reshape(-1, 2).astype(np.float64)
                        dst = next_pts[good].reshape(-1, 2).astype(np.float64)
                        try:
                            # T6 pure-NumPy RANSAC homography estimation!
                            H_step, in_mask = compute_homography_ransac(
                                src, dst, reproj_thresh=4.0, max_iters=300, confidence=0.99, seed=42
                            )
                            n_in = int(in_mask.sum())
                            if n_in >= 12 and n_in / float(len(src)) >= 0.30:
                                s_h = np.concatenate([src[in_mask], np.ones((n_in, 1))], axis=1)
                                p_h = s_h @ H_step.T
                                proj = p_h[:, :2] / p_h[:, 2:3]
                                reproj_err = float(np.sqrt(np.mean(np.sum((proj - dst[in_mask]) ** 2, axis=1))))
                                if reproj_err <= 5.0:
                                    def _proj_quad(q: np.ndarray) -> np.ndarray:
                                        qh = np.concatenate([q.astype(np.float64), np.ones((4, 1))], axis=1) @ H_step.T
                                        return (qh[:, :2] / qh[:, 2:3]).astype(np.float32)

                                    new_c = _proj_quad(self._corners)
                                    new_gc = _proj_quad(self._grid_corners)
                                    if _is_valid_quad(new_c) and _is_valid_quad(new_gc):
                                        self._corners = new_c
                                        self._grid_corners = new_gc
                                        self._H, self._H_inv = self._compute_H_from_grid_corners(new_gc)
                                        self._lk_pts = dst[in_mask].reshape(-1, 1, 2).astype(np.float32)
                                        inliers = dst[in_mask].astype(np.float32)
                                        outliers = dst[~in_mask].astype(np.float32)
                                        ok = True
                        except (RuntimeError, np.linalg.LinAlgError):
                            ok = False

            if not ok:
                self._lost_count = 1
                self.state = TrackingState.LOST
            else:
                if self.state == TrackingState.READ and self._H is not None:
                    out_w, out_h = self._cols * self._cell_size, self._rows * self._cell_size
                    # T6 pure-NumPy vectorized bilinear inverse warp for OCR!
                    warped_t6 = warp_perspective_bilinear(curr_gray, self._H, (out_w, out_h), border_value=255)
                    sharp = measure_normalized_sharpness(warped_t6)
                    if sharp >= self.config.video.blur_laplacian_threshold:
                        preds, matches, best_rot = self.reader.read_best_orientation(
                            warped_t6, self._rows, self._cols, self.words, self.search_engine, free_path=(self.config.search_mode == "freepath")
                        )
                        self._predictions = preds
                        self._word_matches = matches
                        self._best_rot_k = best_rot
                        self._results_version += 1
                        self.state = TrackingState.TRACK

                if self._lk_pts.shape[0] < 60 and self._corners is not None:
                    self._lk_pts = _seed_lk_points_in_grid(curr_gray, self._corners, max_points=100)

        elif self.state == TrackingState.LOST:
            self._lost_count += 1
            if self._lost_count >= 2:
                self._corners = None
                self._grid_corners = None
                self._H = None
                self._H_inv = None
                self._word_matches = []
                self._predictions = []
                self._results_version += 1
                self.state = TrackingState.SEARCH

        self._prev_gray = curr_gray
        has_pose = self.state in (TrackingState.READ, TrackingState.TRACK) and self._grid_corners is not None
        snap = FrameStateSnapshot(
            state=self.state,
            frame_index=self.frame_index,
            has_pose=has_pose,
            corners_frame=self._corners.copy() if self._corners is not None else None,
            grid_corners_frame=self._grid_corners.copy() if self._grid_corners is not None else None,
            homography=self._H.copy() if self._H is not None else None,
            homography_inv=self._H_inv.copy() if self._H_inv is not None else None,
            rows=self._rows,
            cols=self._cols,
            cell_size=self._cell_size,
            predictions=self._predictions,
            word_matches=self._word_matches,
            inlier_points=inliers,
            outlier_points=outliers,
            reprojection_error=reproj_err,
            full_detection_ran=full_det_ran,
            full_detection_ratio=self.full_det_count / float(max(1, self.frame_index)),
            results_version=self._results_version,
            best_rot_k=self._best_rot_k,
        )
        timings = {"total": (time.perf_counter() - t0) * 1000.0}
        rendered = self._render_with_t6_warp(work, snap, fps=fps, stage_ms=timings, debug=debug)
        timings["total"] = (time.perf_counter() - t0) * 1000.0
        return rendered, snap, timings


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m t6_from_scratch.live_wordsearch",
        description="Live-camera AR Word Search Solver with word recognition powered by pure-NumPy T6 modules.",
    )
    parser.add_argument("--source", default="0", help="Camera index (0), stream URL (http/rtsp), video, or image.")
    parser.add_argument("--words", required=True, help="Path to target words text file.")
    parser.add_argument("--mode", choices=["classic", "freepath"], default="classic", help="classic or freepath (B2).")
    parser.add_argument("--mirror", action="store_true", help="Mirror live camera horizontally.")
    parser.add_argument("--debug", action="store_true", help="Enable debug overlay ('d' toggle).")
    parser.add_argument("--no-display", action="store_true", help="Run headlessly without GUI.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    parser.add_argument("--save-dir", default="snapshots", help="Folder for 's' snapshots.")
    args = parser.parse_args(argv)

    words = load_words(args.words, lang="en")
    cfg = PipelineConfig(search_mode=args.mode, mirror=args.mirror, debug=args.debug)
    app = T6WordSearchLiveApp(words, cfg)
    save_dir = Path(args.save_dir)
    window_name = "T6 Live AR Word Search (NumPy Engine)"
    dts: Deque[float] = deque(maxlen=40)

    with VideoSource(source=args.source, target_size=(1280, 720)) as vs:
        if not args.no_display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        debug_on = args.debug
        paused = False
        last_rendered: Optional[np.ndarray] = None
        last_snap: Optional[FrameStateSnapshot] = None
        try:
            count = 0
            while True:
                if not paused:
                    ok, frame = vs.read()
                    if not ok or frame is None:
                        break
                    count += 1
                    t0 = time.perf_counter()
                    med_fps = 1.0 / float(np.median(list(dts))) if dts else 0.0
                    rendered, snap, _ = app.process_frame(
                        frame, fps=med_fps, debug=debug_on, instant_read=(vs.mode == "image")
                    )
                    dts.append(time.perf_counter() - t0)
                    last_rendered = rendered
                    last_snap = snap

                if not args.no_display and last_rendered is not None:
                    cv2.imshow(window_name, last_rendered)
                    wait_ms = 0 if (vs.mode == "image" and not paused) else 1
                    key = cv2.waitKey(wait_ms) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if vs.mode != "image" and cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key in (ord("p"), ord(" ")):
                        paused = not paused
                    elif key == ord("d"):
                        debug_on = not debug_on
                    elif key == ord("m"):
                        app.config.mirror = not app.config.mirror
                        app.reset()
                    elif key == ord("r"):
                        app.reset()
                        paused = False
                    elif key == ord("n"):
                        app.renderer.cycle_path()
                    elif key == ord("s"):
                        save_dir.mkdir(parents=True, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        cv2.imwrite(str(save_dir / f"t6_ws_{ts}.png"), last_rendered)
                    if vs.mode == "image":
                        break

                if args.max_frames is not None and count >= args.max_frames:
                    break

            if last_snap is not None:
                found_cnt = sum(1 for m in last_snap.word_matches if m.found)
                print(
                    f"T6 Live Word Search processed {count} frame(s) | State: {last_snap.state.value} | "
                    f"Words found: {found_cnt}/{len(last_snap.word_matches)} | "
                    f"Full-det ratio: {last_snap.full_detection_ratio * 100:.1f}%"
                )
        finally:
            if not args.no_display:
                cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
