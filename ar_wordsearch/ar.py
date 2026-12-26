

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from pathlib import Path
import arabic_reshaper
from bidi.algorithm import get_display
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .config import ARConfig
from .search import WordMatchResult
from .tracker import FrameStateSnapshot, TrackingState

STATE_COLORS_BGR: Dict[TrackingState, Tuple[int, int, int]] = {
    TrackingState.SEARCH: (220, 180, 40),
    TrackingState.LOCK: (40, 200, 235),
    TrackingState.READ: (255, 165, 50),
    TrackingState.TRACK: (80, 210, 80),
    TrackingState.LOST: (60, 60, 235),
}


class ARRenderer:
    

    def __init__(self, config: Optional[ARConfig] = None, language: str = "en") -> None:
        self.config = config or ARConfig(language=language)
        self._cached_version: int = -1
        self._cached_occ_bytes: Optional[bytes] = None
        self._cached_shape: Tuple[int, int] = (0, 0)
        self._cached_path_idx: int = -1
        self._overlay_bgr: Optional[np.ndarray] = None
        self._overlay_alpha: Optional[np.ndarray] = None
        self._word_colors: Dict[str, Tuple[int, int, int]] = {}
        self._smoothed_grid_corners: Optional[np.ndarray] = None
        self._last_results_version: int = -1
        self.active_path_index: int = 0
        self.language = language

    def cycle_path(self) -> int:
        
        self.active_path_index += 1
        return self.active_path_index

    def reset(self) -> None:
        self._cached_version = -1
        self._cached_occ_bytes = None
        self._cached_path_idx = -1
        self._overlay_bgr = None
        self._overlay_alpha = None
        self._smoothed_grid_corners = None
        self._last_results_version = -1
        self.active_path_index = 0

    def _assign_word_colors(self, words: Sequence[str]) -> None:
        palette = self.config.palette_bgr
        for idx, w in enumerate(words):
            if w not in self._word_colors:
                self._word_colors[w] = palette[idx % len(palette)]

    def _build_overlay_canvas(
        self,
        rows: int,
        cols: int,
        cell_size: int,
        matches: Sequence[WordMatchResult],
        occluded_mask: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        out_h = rows * cell_size
        out_w = cols * cell_size
        bgr = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        alpha = np.zeros((out_h, out_w), dtype=np.uint8)

        thickness = max(8, int(round(cell_size * self.config.line_thickness_ratio)))
        radius = max(4, thickness // 2)
        alpha_val = int(round(255 * self.config.line_alpha))

        for idx, m in enumerate(matches):
            if not m.found or not m.cells:
                continue
            color = self._word_colors.get(
                m.word, self.config.palette_bgr[idx % len(self.config.palette_bgr)]
            )

            occs = m.all_occurrences if m.all_occurrences else []
            if not occs:
                continue

            
            is_free = occs[0].direction_name == "FREE"
            to_draw = [occs[self.active_path_index % len(occs)]] if is_free else occs

            for occ in to_draw:
                if not occ.cells:
                    continue
                pts = [
                    (
                        int(round((c + 0.5) * cell_size)),
                        int(round((r + 0.5) * cell_size)),
                    )
                    for r, c in occ.cells
                ]

                stroke_mask = np.zeros((out_h, out_w), dtype=np.uint8)
                if is_free and len(pts) >= 2:
                    poly_thick = max(6, int(round(cell_size * min(0.42, self.config.line_thickness_ratio))))
                    poly_rad = max(4, poly_thick // 2)
                    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(stroke_mask, [arr], False, 255, thickness=poly_thick, lineType=cv2.LINE_AA)
                    for pt in pts:
                        cv2.circle(stroke_mask, pt, poly_rad, 255, thickness=-1, lineType=cv2.LINE_AA)
                else:
                    cv2.line(stroke_mask, pts[0], pts[-1], 255, thickness=thickness, lineType=cv2.LINE_AA)
                    cv2.circle(stroke_mask, pts[0], radius, 255, thickness=-1, lineType=cv2.LINE_AA)
                    cv2.circle(stroke_mask, pts[-1], radius, 255, thickness=-1, lineType=cv2.LINE_AA)

                mask_bool = stroke_mask > 0
                existing = alpha > 0
                inter = mask_bool & existing
                fresh = mask_bool & (~existing)
                bgr[fresh] = color
                if inter.any():
                    bgr[inter] = (
                        0.5 * bgr[inter].astype(np.float32)
                        + 0.5 * np.array(color, dtype=np.float32)
                    ).astype(np.uint8)
                alpha = np.maximum(alpha, ((stroke_mask.astype(np.float32) / 255.0) * alpha_val).astype(np.uint8))

                
                if is_free and len(pts) >= 2:
                    cv2.arrowedLine(
                        bgr, pts[-2], pts[-1], (255, 255, 255), thickness=2, tipLength=0.35, line_type=cv2.LINE_AA
                    )
                    cv2.arrowedLine(
                        alpha, pts[-2], pts[-1], min(255, alpha_val + 115), thickness=2, tipLength=0.35, line_type=cv2.LINE_AA
                    )
                    badge_r = max(7, int(cell_size * 0.22))
                    for step_i, pt in enumerate(pts, start=1):
                        bx = pt[0] - int(cell_size * 0.24)
                        by = pt[1] - int(cell_size * 0.24)
                        cv2.circle(bgr, (bx, by), badge_r, color, -1, cv2.LINE_AA)
                        cv2.circle(bgr, (bx, by), badge_r, (255, 255, 255), 1, cv2.LINE_AA)
                        cv2.circle(alpha, (bx, by), badge_r, 235, -1, cv2.LINE_AA)
                        label = str(step_i)
                        fscale = 0.34 if len(label) == 1 else 0.27
                        cv2.putText(
                            bgr, label, (bx - 4 * len(label), by + 4), cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), 1, cv2.LINE_AA
                        )

                
                if occ.uncertain and occ.substitutions:
                    for (sr, sc), _, _ in occ.substitutions:
                        sc_pt = (
                            int(round((sc + 0.5) * cell_size)),
                            int(round((sr + 0.5) * cell_size)),
                        )
                        cv2.circle(
                            bgr, sc_pt, max(4, int(0.36 * cell_size)), (255, 255, 255), 2, cv2.LINE_AA
                        )
                        cv2.circle(
                            alpha,
                            sc_pt,
                            max(4, int(0.36 * cell_size)),
                            min(255, alpha_val + 70),
                            2,
                            cv2.LINE_AA,
                        )

        
        if occluded_mask is not None and occluded_mask.shape == (rows, cols) and occluded_mask.any():
            occ_canvas = np.ones((out_h, out_w), dtype=np.float32)
            for r in range(rows):
                for c in range(cols):
                    if occluded_mask[r, c]:
                        y0 = r * cell_size
                        y1 = (r + 1) * cell_size
                        x0 = c * cell_size
                        x1 = (c + 1) * cell_size
                        occ_canvas[y0:y1, x0:x1] = 0.0
            
            occ_canvas = cv2.erode(occ_canvas, np.ones((9, 9), dtype=np.float32), iterations=1)
            occ_canvas = cv2.GaussianBlur(occ_canvas, (5, 5), 0)
            alpha = (alpha.astype(np.float32) * occ_canvas).astype(np.uint8)

        return bgr, alpha

    def _smooth_pose(
        self,
        grid_corners: np.ndarray,
        results_version: int,
    ) -> np.ndarray:
        if (
            self._smoothed_grid_corners is None
            or results_version != self._last_results_version
        ):
            self._smoothed_grid_corners = grid_corners.astype(np.float32).copy()
            self._last_results_version = results_version
            return self._smoothed_grid_corners

        delta = float(
            np.max(np.linalg.norm(grid_corners - self._smoothed_grid_corners, axis=1))
        )
        if delta < 3.0:
            alpha = 0.30
        elif delta < 18.0:
            alpha = self.config.pose_ema_alpha
        else:
            alpha = 0.92

        self._smoothed_grid_corners = (
            alpha * grid_corners.astype(np.float32)
            + (1.0 - alpha) * self._smoothed_grid_corners
        )
        return self._smoothed_grid_corners

    def _draw_status_bar(
        self,
        canvas: np.ndarray,
        snapshot: FrameStateSnapshot,
        words: Sequence[str],
        fps: float,
        stage_ms: Dict[str, float],
    ) -> None:
        h, w = canvas.shape[:2]
        bar_h = min(self.config.hud_height, max(72, h // 7))

        overlay = canvas[:bar_h, :].copy()
        cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 22, 28), -1)
        canvas[:bar_h, :] = cv2.addWeighted(overlay, 0.78, canvas[:bar_h, :], 0.22, 0)

        
        state_color = STATE_COLORS_BGR.get(snapshot.state, (200, 200, 200))
        cv2.rectangle(canvas, (12, 12), (126, 44), state_color, -1)
        cv2.putText(
            canvas,
            snapshot.state.value,
            (22, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

        
        grid_str = (
            f"{snapshot.rows}x{snapshot.cols}" if snapshot.rows > 0 and snapshot.cols > 0 else "No Grid"
        )
        total_ms = stage_ms.get("total", 0.0)
        info_txt = f"FPS: {fps:4.1f} | {total_ms:4.1f}ms | Grid: {grid_str}"
        if snapshot.is_blurred:
            info_txt += " | BLUR"
        cv2.putText(
            canvas,
            info_txt,
            (12, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (225, 230, 235),
            1,
            cv2.LINE_AA,
        )

        
        match_by_word: Dict[str, WordMatchResult] = {m.word: m for m in snapshot.word_matches}
        start_x = 345
        avail_w = max(200, w - start_x - 16)
        n_words = max(1, len(words))
        cols_layout = min(5, max(1, (n_words + 1) // 2)) if n_words > 4 else n_words
        col_step = avail_w // max(1, cols_layout)

        for idx, word in enumerate(words):
            r_idx = idx // cols_layout
            c_idx = idx % cols_layout
            x = start_x + c_idx * col_step
            y = 32 if r_idx == 0 else 66
            if y > bar_h - 10:
                continue

            m = match_by_word.get(word)
            is_ascii = all(ord(ch) < 128 for ch in word)
            display_word = word.strip() or f"W{idx + 1}"
            if m is not None and m.found:
                w_color = self._word_colors.get(
                    word, self.config.palette_bgr[idx % len(self.config.palette_bgr)]
                )
                cv2.circle(canvas, (x + 6, y - 6), 6, w_color, -1, cv2.LINE_AA)
                suffix = ""
                if m.uncertain:
                    suffix = " (?)"
                elif m.all_occurrences and m.all_occurrences[0].direction_name == "FREE" and len(m.all_occurrences) > 1:
                    k_disp = (self.active_path_index % len(m.all_occurrences)) + 1
                    suffix = f" [{k_disp}/{len(m.all_occurrences)}]"
                label = f"{display_word}{suffix}"
                cv2.putText(
                    canvas,
                    label,
                    (x + 18, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    w_color,
                    2,
                    cv2.LINE_AA,
                )
            else:
                if self.language == "en":
                    cv2.circle(canvas, (x + 6, y - 6), 5, (110, 110, 125), 1, cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        display_word,
                        (x + 18, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (135, 135, 150),
                        1,
                        cv2.LINE_AA,
                    )
                else:
                    # رسم دائرة المؤشر عبر OpenCV كما في الفرع الإنجليزي
                    cv2.circle(canvas, (x + 6, y - 6), 5, (110, 110, 125), 1, cv2.LINE_AA)

                    clean_word = (display_word or "").strip() or f"W{idx + 1}"
                    try:
                        import arabic_reshaper
                        from bidi.algorithm import get_display

                        shaped_word = get_display(arabic_reshaper.reshape(clean_word))
                    except Exception:
                        shaped_word = clean_word

                    font_size = 18
                    font = getattr(self, "_ar_font_cache", {}).get(font_size) if hasattr(self, "_ar_font_cache") else None
                    if font is None:
                        font_path = next(
                            (
                                p
                                for p in (
                                    "C:/Windows/Fonts/arial.ttf",
                                    "C:/Windows/Fonts/tahoma.ttf",
                                    "C:/Windows/Fonts/segoeui.ttf",
                                    "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
                                )
                                if Path(p).exists()
                            ),
                            None,
                        )
                        font = ImageFont.truetype(font_path, size=font_size) if font_path else ImageFont.load_default()
                        if not hasattr(self, "_ar_font_cache"):
                            self._ar_font_cache = {}
                        self._ar_font_cache[font_size] = font

                    pil_canvas = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                    draw = ImageDraw.Draw(pil_canvas)
                    bbox = draw.textbbox((0, 0), shaped_word, font=font)
                    text_h = bbox[3] - bbox[1]
                    draw_y = max(0, y - int(text_h * 0.78))
                    draw.text((x + 18, draw_y), shaped_word, font=font, fill=(150, 135, 135))
                    np.copyto(canvas, cv2.cvtColor(np.array(pil_canvas), cv2.COLOR_RGB2BGR))


    def render(
        self,
        frame_bgr: np.ndarray,
        snapshot: FrameStateSnapshot,
        words: Sequence[str],
        fps: float,
        stage_ms: Dict[str, float],

    ) -> np.ndarray:
        
        self._assign_word_colors(words)
        out = frame_bgr.copy()
        h, w = out.shape[:2]
        smoothed_gc: Optional[np.ndarray] = None

        if not snapshot.has_pose or snapshot.grid_corners_frame is None:
            self._smoothed_grid_corners = None
        else:
            smoothed_gc = self._smooth_pose(
                snapshot.grid_corners_frame, snapshot.results_version
            )

            if snapshot.word_matches and snapshot.rows > 0 and snapshot.cols > 0:
                occ_bytes = (
                    snapshot.occluded_mask.tobytes()
                    if snapshot.occluded_mask is not None
                    else b""
                )
                shape_key = (snapshot.rows, snapshot.cols)
                if (
                    self._overlay_bgr is None
                    or self._cached_version != snapshot.results_version
                    or self._cached_occ_bytes != occ_bytes
                    or self._cached_shape != shape_key
                    or self._cached_path_idx != self.active_path_index
                ):
                    self._overlay_bgr, self._overlay_alpha = self._build_overlay_canvas(
                        snapshot.rows,
                        snapshot.cols,
                        snapshot.cell_size,
                        snapshot.word_matches,
                        snapshot.occluded_mask,
                    )
                    self._cached_version = snapshot.results_version
                    self._cached_occ_bytes = occ_bytes
                    self._cached_shape = shape_key
                    self._cached_path_idx = self.active_path_index

                if self._overlay_bgr is not None and self._overlay_alpha is not None:
                    out_w = snapshot.cols * snapshot.cell_size
                    out_h = snapshot.rows * snapshot.cell_size
                    
                    rx0 = max(0, int(np.floor(smoothed_gc[:, 0].min())) - 4)
                    ry0 = max(0, int(np.floor(smoothed_gc[:, 1].min())) - 4)
                    rx1 = min(w, int(np.ceil(smoothed_gc[:, 0].max())) + 4)
                    ry1 = min(h, int(np.ceil(smoothed_gc[:, 1].max())) + 4)
                    rw = rx1 - rx0
                    rh = ry1 - ry0
                    if rw > 0 and rh > 0:
                        src_rect = np.array(
                            [[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]],
                            dtype=np.float32,
                        )
                        dst_roi = smoothed_gc.astype(np.float32) - np.array([rx0, ry0], dtype=np.float32)
                        H_inv_roi = cv2.getPerspectiveTransform(src_rect, dst_roi)
                        warped_bgr = cv2.warpPerspective(
                            self._overlay_bgr, H_inv_roi, (rw, rh), flags=cv2.INTER_LINEAR
                        )
                        warped_alpha = cv2.warpPerspective(
                            self._overlay_alpha,
                            H_inv_roi,
                            (rw, rh),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT,
                            borderValue=0,
                        )

                        roi = out[ry0:ry1, rx0:rx1]
                        mask = warped_alpha > 1
                        if mask.any():
                            a = (warped_alpha[mask].astype(np.float32) / 255.0)[:, None]
                            fg = warped_bgr[mask].astype(np.float32)
                            bg = roi[mask].astype(np.float32)
                            roi[mask] = np.clip(a * fg + (1.0 - a) * bg, 0, 255).astype(np.uint8)




        self._draw_status_bar(out, snapshot, words, fps, stage_ms)
        return out


    def render_display_word(
        img_bgr: np.ndarray,
        word: str,
        idx: int,
        xy: tuple[int, int],
        font_path: str = "C:/Windows/Fonts/arial.ttf",
        font_size: int = 26,
        color_bgr: tuple[int, int, int] = (255, 255, 255),
    ) -> np.ndarray:
        display_word = word.strip() or f"W{idx + 1}"

        # إذا كان النص يحتوي أحرفًا غير ASCII (مثل العربية) نطبّق التشكيل والاتجاه
        if not display_word.isascii():
            text = get_display(arabic_reshaper.reshape(display_word))
        else:
            text = display_word

        pil_img = Image.fromarray(img_bgr[:, :, ::-1])
        draw = ImageDraw.Draw(pil_img)

        if Path(font_path).exists():
            font = ImageFont.truetype(font_path, size=font_size)
        else:
            font = ImageFont.load_default()

        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        draw.text(xy, text, font=font, fill=color_rgb)
        return np.asarray(pil_img)[:, :, ::-1].copy()

