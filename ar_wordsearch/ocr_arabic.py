"""Two-step classical Arabic isolated-letter OCR: Body Template Matching + Dot Count/Position (B1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import OCRConfig
from .grid import _detect_and_remove_internal_lines
from .ocr import _isolate_and_normalize_glyph, _rotate_coords_to_canonical, _rotate_image
from .search import CellPrediction, WordMatchResult, WordOccurrence, WordSearchEngine
from .video import FramePreprocessor

ARABIC_LETTERS = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")

# Body-shape families matching the B1 specification (letters sharing base body form)
ARABIC_FAMILIES: Dict[str, Tuple[str, ...]] = {
    "alif": ("ا",),
    "baa_group": ("ب", "ت", "ث", "ن", "ي"),
    "jeem_group": ("ج", "ح", "خ"),
    "dal_group": ("د", "ذ"),
    "ra_group": ("ر", "ز"),
    "seen_group": ("س", "ش"),
    "sad_group": ("ص", "ض"),
    "ta_group": ("ط", "ظ"),
    "ain_group": ("ع", "غ"),
    "fa_qaf_group": ("ف", "ق"),
    "kaf": ("ك",),
    "lam": ("ل",),
    "meem": ("م",),
    "ha": ("ه",),
    "waw": ("و",),
}

LETTER_TO_FAMILY: Dict[str, str] = {
    ch: fam for fam, chars in ARABIC_FAMILIES.items() for ch in chars
}

# Canonical (dot_count, dot_position) signature per isolated Arabic letter
ARABIC_DOT_SIGNATURES: Dict[str, Tuple[int, str]] = {
    "ا": (0, "none"),
    "ب": (1, "below"),
    "ت": (2, "above"),
    "ث": (3, "above"),
    "ن": (1, "above"),
    "ي": (2, "below"),
    "ج": (1, "below"),
    "ح": (0, "none"),
    "خ": (1, "above"),
    "د": (0, "none"),
    "ذ": (1, "above"),
    "ر": (0, "none"),
    "ز": (1, "above"),
    "س": (0, "none"),
    "ش": (3, "above"),
    "ص": (0, "none"),
    "ض": (1, "above"),
    "ط": (0, "none"),
    "ظ": (1, "above"),
    "ع": (0, "none"),
    "غ": (1, "above"),
    "ف": (1, "above"),
    "ق": (2, "above"),
    "ك": (0, "none"),
    "ل": (0, "none"),
    "م": (0, "none"),
    "ه": (0, "none"),
    "و": (0, "none"),
}


ARABIC_EXPECTED_HOLES: Dict[str, int] = {
    "ص": 1,
    "ض": 1,
    "ط": 1,
    "ظ": 1,
    "ف": 1,
    "ق": 1,
    "م": 1,
    "و": 1,
    "ه": 1,
}


@dataclass
class BodyAndDots:
    """Result of Connected Components separation of Arabic letter body from dots."""

    valid: bool
    body_mask: np.ndarray
    dots_mask: np.ndarray
    dot_count: int
    dot_position: str  # "none" | "above" | "below"
    dot_component_count: int
    body_canvas: np.ndarray
    body_aspect: float = 1.0
    body_holes: int = 0
    body_area: float = 0.0
    dot_loss_suspected: bool = False


def separate_body_and_dots(
    bin_patch: np.ndarray,
    canvas_size: int = 36,
    inner_box: int = 24,
) -> BodyAndDots:
    """Separate Arabic letter body (largest central CC) from dots using Connected Components.

    Also handles merged horizontal/triangular dot clusters (common in Arial/Times or slight blur)
    by estimating dot multiplicity from cluster area and width/height ratio relative to the body.
    Note: preserves the internal hamza-like kaf mark inside 'ك' with the body so it is not
    miscounted as a dot.
    """
    ph, pw = bin_patch.shape[:2]
    empty = np.zeros((ph, pw), dtype=np.uint8)
    zero_canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    if ph < 6 or pw < 6 or not bin_patch.any():
        return BodyAndDots(False, empty, empty, 0, "none", 0, zero_canvas)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        bin_patch, connectivity=8
    )
    if num_labels <= 1:
        return BodyAndDots(False, empty, empty, 0, "none", 0, zero_canvas)

    cx_mid, cy_mid = pw * 0.5, ph * 0.5
    candidates: List[Tuple[int, float]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < 2:
            continue
        # Reject thin border line fragments hugging the edge
        touches_border = x <= 0 or y <= 0 or (x + bw) >= pw or (y + bh) >= ph
        is_line = (bw > 0.85 * pw and bh <= max(3, int(0.14 * ph))) or (
            bh > 0.85 * ph and bw <= max(3, int(0.14 * pw))
        )
        if touches_border and is_line:
            continue
        dist = abs(centroids[lbl, 0] - cx_mid) / max(pw, 1.0) + abs(
            centroids[lbl, 1] - cy_mid
        ) / max(ph, 1.0)
        if touches_border and dist > 0.72 and area < 0.08 * ph * pw:
            continue
        candidates.append((lbl, float(area) / (1.0 + 0.9 * dist)))

    if not candidates:
        return BodyAndDots(False, empty, empty, 0, "none", 0, zero_canvas)

    candidates.sort(key=lambda item: item[1], reverse=True)
    body_lbl = candidates[0][0]
    body_area = float(stats[body_lbl, cv2.CC_STAT_AREA])
    bx0 = int(stats[body_lbl, cv2.CC_STAT_LEFT])
    by0 = int(stats[body_lbl, cv2.CC_STAT_TOP])
    bbw = int(stats[body_lbl, cv2.CC_STAT_WIDTH])
    bbh = int(stats[body_lbl, cv2.CC_STAT_HEIGHT])
    bx1 = bx0 + bbw
    by1 = by0 + bbh
    body_cy = float(centroids[body_lbl, 1])

    body_mask = (labels == body_lbl).astype(np.uint8) * 255
    dots_mask = np.zeros_like(body_mask)

    # Identify dot components vs kaf's inner hamza mark (larger & taller mark inside 'ك')
    dot_entries: List[Tuple[int, float, float, int, int, int]] = []
    # Dynamic size bounds relative to body size
    max_dot_dim = max(6, int(0.55 * max(bbw, bbh)))
    pad_x = max(5, int(0.40 * bbw))
    pad_y = max(10, int(1.25 * bbh))

    for lbl, _ in candidates[1:]:
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        dcx = float(centroids[lbl, 0])
        dcy = float(centroids[lbl, 1])

        # Ignore distant dust outside neighborhood of the letter body
        if not (bx0 - pad_x <= dcx <= bx1 + pad_x and by0 - pad_y <= dcy <= by1 + pad_y):
            continue

        # Keep ك's inner kaf-hamza attached to body (taller mark inside ك's crook, ~10-40% of body area)
        is_kaf_mark = (
            area >= 0.095 * body_area
            and bh >= max(7, int(bw * 1.10))
            and by0 <= dcy <= by1
            and bx0 <= dcx <= bx1
            and bbh >= 20
        )
        if is_kaf_mark:
            body_mask[labels == lbl] = 255
            continue

        if area > 0.25 * body_area or max(bw, bh) > max_dot_dim:
            continue

        # Tiny 1-2px isolated speckles far from body vertically
        if area <= 2 and (dcy < by0 - 0.8 * bbh or dcy > by1 + 0.8 * bbh):
            continue

        dot_entries.append((lbl, dcx, dcy, bw, bh, area))
        dots_mask[labels == lbl] = 255

    # Estimate true dot count (splitting merged 2-dot bars / 3-dot triangles when fonts touch dots)
    raw_cc_dots = len(dot_entries)
    dot_count = 0
    dot_pos = "none"

    if dot_entries:
        avg_dcy = float(np.mean([d[2] for d in dot_entries]))
        dot_pos = "below" if avg_dcy > body_cy else "above"

        areas = [d[5] for d in dot_entries]
        min_area = min(areas)

        for _, _, _, bw, bh, area in dot_entries:
            aspect = bw / float(max(bh, 1))
            if raw_cc_dots == 1:
                # In Arabic fonts, a single dot is nearly square/round (aspect <= 1.25).
                # A horizontally merged 2-dot bar has aspect >= 1.32 and width >= 0.24 * body_w.
                # A fully merged 3-dot triangle is both wider and taller than a 2-dot bar.
                if aspect >= 1.32 and bw >= max(7, int(0.26 * bbw)):
                    est = 3 if bh >= max(9, int(0.45 * bbh)) else 2
                elif bh >= max(9, int(0.42 * bbh)) and bw >= max(9, int(0.32 * bbw)):
                    est = 3
                else:
                    est = 1
            elif raw_cc_dots == 2:
                # In Arial/Times, ش and ث render as 1 single dot + 1 merged 2-dot bar
                if (aspect >= 1.32 and area >= 1.45 * min_area) or area >= 1.85 * min_area:
                    est = 2
                else:
                    est = 1
            else:
                est = 1
            dot_count += est

        dot_count = min(3, max(1, dot_count))

    # Normalize body mask (permissive min_area_frac keeps thin isolated 'ا')
    feat = _isolate_and_normalize_glyph(body_mask, canvas_size, inner_box, min_area_frac=0.004)
    # Flag suspected dot loss when cell height is very small
    dot_loss_suspected = bbh < 16

    return BodyAndDots(
        valid=feat.valid,
        body_mask=body_mask,
        dots_mask=dots_mask,
        dot_count=dot_count,
        dot_position=dot_pos,
        dot_component_count=raw_cc_dots,
        body_canvas=feat.canvas,
        body_aspect=feat.aspect_ratio,
        body_holes=feat.holes,
        body_area=body_area,
        dot_loss_suspected=dot_loss_suspected,
    )


class ArabicLetterReader:
    """Two-step Arabic isolated-letter reader: Step 1 Body Template -> Step 2 Dot Count/Position (B1)."""

    def __init__(
        self,
        config: Optional[OCRConfig] = None,
        assets_path: Optional[Path] = None,
        use_clean_body_fonts: bool = True,
    ) -> None:
        self.config = config or OCRConfig()
        self.font_names: List[str] = []
        # Store body templates keyed by (font_name, family_name, canonical_letter, canvas)
        self.body_templates: List[Tuple[str, str, str, np.ndarray]] = []
        self._load_templates(assets_path, use_clean_body_fonts=use_clean_body_fonts)

    def _load_templates(
        self,
        assets_path: Optional[Path],
        use_clean_body_fonts: bool = True,
    ) -> None:
        if assets_path is None:
            assets_path = Path(__file__).resolve().parent / "assets" / "arabic_glyphs.npz"
        if not assets_path.exists():
            raise FileNotFoundError(
                f"Arabic glyph archive missing: {assets_path}. Run experiments/build_arabic_templates.py."
            )

        data = np.load(assets_path, allow_pickle=False)
        fonts = [str(f) for f in data["fonts"]]
        letters = [str(ch) for ch in data["letters"]]
        glyphs = data["glyphs"]

        tmpl_sz = self.config.template_size
        inner = self.config.inner_box_size

        # Fonts with cleanly separated dots produce the cleanest body templates
        clean_set = {"tahoma", "tahoma_bold", "segoe_ui", "segoe_ui_bold", "times", "times_bold"}
        for fi, fname in enumerate(fonts):
            if use_clean_body_fonts and fname not in clean_set:
                continue
            self.font_names.append(fname)
            for li, ch in enumerate(letters):
                raw = glyphs[fi, li]
                _, bw = cv2.threshold(raw, 100, 255, cv2.THRESH_BINARY)
                sep = separate_body_and_dots(bw, canvas_size=tmpl_sz, inner_box=inner)
                if not sep.valid:
                    continue
                # Guard: for fonts where dots touch the body (e.g. arial 'غ'/'ي'), skip corrupted template
                exp_dots, _ = ARABIC_DOT_SIGNATURES[ch]
                if exp_dots > 0 and sep.dot_component_count == 0:
                    continue
                fam = LETTER_TO_FAMILY[ch]
                self.body_templates.append((fname, fam, ch, sep.body_canvas))

    def _classify_from_body_and_dots(
        self,
        body_scores_by_letter: Dict[str, float],
        sep: BodyAndDots,
    ) -> List[Tuple[str, float]]:
        """Two-step resolution: Step 1 select family from body templates, Step 2 disambiguate via dots."""
        # Step 1: family score = max body NCC among members of that family
        family_scores: Dict[str, float] = {}
        for fam, members in ARABIC_FAMILIES.items():
            family_scores[fam] = max(body_scores_by_letter.get(ch, 0.0) for ch in members)

        # Step 2: combine family body score with dot-signature compatibility
        final_scores: Dict[str, float] = {}
        for ch in ARABIC_LETTERS:
            fam = LETTER_TO_FAMILY[ch]
            fam_sc = family_scores[fam]
            own_sc = body_scores_by_letter.get(ch, fam_sc)
            # Blend family score with own exact body shape (keeps ب/ت/ث/ن/ي grouped while
            # letting ن/ي bowl geometry serve as a secondary tie-breaker when dots blur)
            base = 0.65 * fam_sc + 0.35 * own_sc

            exp_cnt, exp_pos = ARABIC_DOT_SIGNATURES[ch]
            if sep.dot_count == exp_cnt and sep.dot_position == exp_pos:
                dot_adj = 0.16
            elif exp_cnt > 0 and sep.dot_count > 0 and sep.dot_position == exp_pos:
                # Same side (above/below) but slightly off count (e.g. 2 vs 3 merged dots)
                diff = abs(sep.dot_count - exp_cnt)
                dot_adj = -0.06 * diff
            elif exp_cnt == 0 and sep.dot_count == 0:
                dot_adj = 0.16
            elif exp_cnt > 0 and sep.dot_count == 0:
                # Penalize missing dot, slightly softer if low resolution makes dot loss plausible
                dot_adj = -0.14 if sep.dot_loss_suspected else -0.22
            elif exp_cnt == 0 and sep.dot_count > 0:
                dot_adj = -0.24
            else:
                # Wrong side (above vs below) -> strong penalty
                dot_adj = -0.32

            # Body hole-count consistency separates ص/ط/ف/ق/م/و/ه (1 hole) from س/ش/ل/ح (0 holes)
            hole_adj = 0.0
            if not sep.dot_loss_suspected:
                exp_h = ARABIC_EXPECTED_HOLES.get(ch, 0)
                if sep.body_holes == exp_h:
                    hole_adj = 0.05
                elif abs(sep.body_holes - exp_h) >= 1 and ch != "ه":
                    hole_adj = -0.07

            final_scores[ch] = float(np.clip(base + dot_adj + hole_adj, 0.0, 1.0))

        ranked = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[: self.config.top_k]

    def read_cell_patch(
        self,
        cell_bin: np.ndarray,
        row: int = 0,
        col: int = 0,
    ) -> Tuple[CellPrediction, BodyAndDots]:
        """Classify a single binary white-on-black Arabic cell patch."""
        sep = separate_body_and_dots(
            cell_bin, canvas_size=self.config.canvas_size, inner_box=self.config.inner_box_size
        )
        if not sep.valid:
            pred = CellPrediction(
                row=row, col=col, char="?", confidence=0.0, candidates=[("?", 0.0)], is_empty=True
            )
            return pred, sep

        raw_scores: Dict[str, float] = {ch: 0.0 for ch in ARABIC_LETTERS}
        for _, _, ch, tmpl in self.body_templates:
            res = cv2.matchTemplate(sep.body_canvas, tmpl, cv2.TM_CCOEFF_NORMED)
            sc = float(np.clip(res.max(), 0.0, 1.0))
            if sc > raw_scores[ch]:
                raw_scores[ch] = sc

        raw_top = max(raw_scores.items(), key=lambda kv: kv[1])
        top_k = self._classify_from_body_and_dots(raw_scores, sep)
        pred = CellPrediction(
            row=row,
            col=col,
            char=top_k[0][0],
            confidence=top_k[0][1],
            candidates=top_k,
            holes=sep.dot_count,
            aspect_ratio=sep.body_aspect,
            raw_char=raw_top[0],
            raw_confidence=raw_top[1],
            is_empty=False,
        )
        return pred, sep

    def _binarize_warped_grid(self, warped_gray: np.ndarray, rows: int, cols: int) -> np.ndarray:
        norm = FramePreprocessor.background_normalization(warped_gray, kernel_scale=0.18)
        h, w = norm.shape[:2]
        cell_px = max(10, min(h // max(rows, 1), w // max(cols, 1)))
        block_sz = max(13, int(round(cell_px * 0.65)) | 1)
        ink = FramePreprocessor.binarize(
            norm, method="adaptive", invert=True, block_size=block_sz, c_val=7
        )
        ink_clean, _ = _detect_and_remove_internal_lines(
            ink, min_n=min(rows, cols), max_n=max(rows, cols)
        )
        return ink_clean

    def read_grid(
        self,
        warped_gray: np.ndarray,
        rows: int,
        cols: int,
        use_secondary_features: bool = True,
    ) -> List[List[CellPrediction]]:
        """Read all RxC Arabic cells using batched OpenCV matchTemplate on isolated bodies + dots."""
        h, w = warped_gray.shape[:2]
        ink = self._binarize_warped_grid(warped_gray, rows, cols)

        cell_h = h / float(rows)
        cell_w = w / float(cols)
        canvas_sz = self.config.canvas_size
        tmpl_sz = self.config.template_size
        stride = canvas_sz + 4
        margin_range = canvas_sz - tmpl_sz + 1

        atlas = np.zeros((rows * stride, cols * stride), dtype=np.float32)
        seps: List[List[BodyAndDots]] = []

        for r in range(rows):
            row_seps: List[BodyAndDots] = []
            # Slight vertical overlap padding catches dots sitting near top/bottom cell borders
            y_pad = max(2, int(round(cell_h * 0.08)))
            y0 = max(0, int(round(r * cell_h)) - y_pad)
            y1 = min(h, int(round((r + 1) * cell_h)) + y_pad)
            for c in range(cols):
                x0 = int(round(c * cell_w))
                x1 = int(round((c + 1) * cell_w))
                gray_patch = warped_gray[y0:y1, x0:x1]
                if gray_patch.size == 0 or (float(gray_patch.max()) - float(gray_patch.min())) < 10.0:
                    sep = BodyAndDots(
                        False,
                        np.zeros((max(1, y1 - y0), max(1, x1 - x0)), dtype=np.uint8),
                        np.zeros((max(1, y1 - y0), max(1, x1 - x0)), dtype=np.uint8),
                        0,
                        "none",
                        0,
                        np.zeros((canvas_sz, canvas_sz), dtype=np.float32),
                    )
                else:
                    sep = separate_body_and_dots(
                        ink[y0:y1, x0:x1],
                        canvas_size=canvas_sz,
                        inner_box=self.config.inner_box_size,
                    )
                row_seps.append(sep)
                if sep.valid:
                    ay = r * stride
                    ax = c * stride
                    atlas[ay : ay + canvas_sz, ax : ax + canvas_sz] = sep.body_canvas
            seps.append(row_seps)

        raw_matrix = np.zeros((rows, cols, len(ARABIC_LETTERS)), dtype=np.float32)
        l_idx = {ch: i for i, ch in enumerate(ARABIC_LETTERS)}

        for _, _, ch, tmpl in self.body_templates:
            res = cv2.matchTemplate(atlas, tmpl, cv2.TM_CCOEFF_NORMED)
            li = l_idx[ch]
            for r in range(rows):
                ry = r * stride
                for c in range(cols):
                    if not seps[r][c].valid:
                        continue
                    rx = c * stride
                    val = float(res[ry : ry + margin_range, rx : rx + margin_range].max())
                    if val > raw_matrix[r, c, li]:
                        raw_matrix[r, c, li] = val

        predictions: List[List[CellPrediction]] = []
        for r in range(rows):
            pred_row: List[CellPrediction] = []
            for c in range(cols):
                sep = seps[r][c]
                if not sep.valid:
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
                    ARABIC_LETTERS[i]: float(np.clip(raw_matrix[r, c, i], 0.0, 1.0))
                    for i in range(len(ARABIC_LETTERS))
                }
                raw_top = max(raw_scores.items(), key=lambda kv: kv[1])
                top_k = self._classify_from_body_and_dots(raw_scores, sep)
                pred_row.append(
                    CellPrediction(
                        row=r,
                        col=c,
                        char=top_k[0][0],
                        confidence=top_k[0][1],
                        candidates=top_k,
                        holes=sep.dot_count,
                        aspect_ratio=sep.body_aspect,
                        raw_char=raw_top[0],
                        raw_confidence=raw_top[1],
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
        """Try all 4 rotations and pick orientation maximizing found Arabic words."""
        best_score = -1.0
        best_rot_k = 0
        best_preds_rot: Optional[List[List[CellPrediction]]] = None
        best_matches_rot: Optional[List[WordMatchResult]] = None

        for rot_k in range(4):
            rot_img = _rotate_image(warped_gray, rot_k)
            rot_rows, rot_cols = (rows, cols) if rot_k % 2 == 0 else (cols, rows)
            preds_rot = self.read_grid(rot_img, rot_rows, rot_cols)
            matches_rot = search_engine.search_all(
                preds_rot, words, allow_tolerant=allow_tolerant, free_path=free_path
            )

            exact_count = sum(1 for m in matches_rot if m.found and not m.uncertain)
            uncertain_count = sum(1 for m in matches_rot if m.found and m.uncertain)
            word_conf_sum = sum(m.score for m in matches_rot if m.found)
            cell_confs = [c.confidence for row in preds_rot for c in row if not c.is_empty]
            mean_cell_conf = float(np.mean(cell_confs)) if cell_confs else 0.0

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

        final_preds = [[cell for cell in row if cell is not None] for row in canon_preds]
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
                c_dir = (
                    (c_cells[1][0] - c_cells[0][0], c_cells[1][1] - c_cells[0][1])
                    if len(c_cells) >= 2
                    else occ.direction
                )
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
