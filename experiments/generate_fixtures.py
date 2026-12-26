

from __future__ import annotations

import math
from pathlib import Path
import random
import string
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Exact 12x12 puzzle from the project specification PDF (Pages 1 & 4)
PDF_REF_GRID: List[str] = [
    "MINTPJQFXCEH",
    "PRUTTCIGGXAC",
    "IPNOHRENROCB",
    "BICAMERAFJLB",
    "QXSECKLEOKLV",
    "XEWEQSEESUBA",
    "PLLGWJRRRBAT",
    "UCPDCEXHNJKE",
    "CCOETRLXCEBX",
    "XWELZKLCVTLP",
    "CNIZAPSATVAM",
    "MFSATCCCUDIM",
]
PDF_REF_WORDS: List[str] = [
    "CAMERA",
    "PIXEL",
    "KERNEL",
    "FILTER",
    "CORNER",
    "EDGE",
    "BLUR",
    "MATCH",
]


def render_sheet_image(
    grid_rows: Sequence[str],
    words: Sequence[str],
    title: str = "WORD SEARCH",
    font_path: str = r"C:\Windows\Fonts\arialbd.ttf",
    cell_px: int = 56,
    internal_lines: bool = False,
    border_thickness: int = 5,
    paper_width: int = 960,
    paper_height: int = 1240,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Render a crisp printable Word Search sheet (white paper with title, black grid frame, and word list).

    Returns (bgr_image, grid_frame_bbox_xyxy).
    """
    rows = len(grid_rows)
    cols = len(grid_rows[0])
    img = Image.new("RGB", (paper_width, paper_height), (248, 247, 243))
    draw = ImageDraw.Draw(img)

    if not Path(font_path).exists():
        font_path = r"C:\Windows\Fonts\arial.ttf"

    title_font = ImageFont.truetype(font_path, 42)
    cell_font = ImageFont.truetype(font_path, int(cell_px * 0.62))
    sub_font = ImageFont.truetype(font_path, 24)


    tb = draw.textbbox((0, 0), title, font=title_font)
    tw = tb[2] - tb[0]
    draw.text(((paper_width - tw) // 2, 54), title, fill=(25, 25, 25), font=title_font)

    grid_w = cols * cell_px
    grid_h = rows * cell_px
    pad = max(10, cell_px // 4)
    gx0 = (paper_width - (grid_w + 2 * pad)) // 2
    gy0 = 138
    gx1 = gx0 + grid_w + 2 * pad
    gy1 = gy0 + grid_h + 2 * pad


    draw.rectangle([gx0, gy0, gx1, gy1], outline=(18, 18, 18), width=border_thickness)


    if internal_lines:
        for r in range(1, rows):
            y = gy0 + pad + r * cell_px
            draw.line([(gx0, y), (gx1, y)], fill=(45, 45, 45), width=2)
        for c in range(1, cols):
            x = gx0 + pad + c * cell_px
            draw.line([(x, gy0), (x, gy1)], fill=(45, 45, 45), width=2)


    for r, row_str in enumerate(grid_rows):
        for c, ch in enumerate(row_str):
            cx = gx0 + pad + int((c + 0.5) * cell_px)
            cy = gy0 + pad + int((r + 0.5) * cell_px)
            lb = draw.textbbox((0, 0), ch, font=cell_font)
            lw = lb[2] - lb[0]
            lh = lb[3] - lb[1]
            draw.text(
                (cx - lw // 2 - lb[0], cy - lh // 2 - lb[1]),
                ch,
                fill=(20, 20, 20),
                font=cell_font,
            )


    list_y = gy1 + 42
    if list_y + 120 < paper_height:
        draw.text((gx0, list_y), "FIND THESE WORDS", fill=(35, 35, 35), font=sub_font)
        col_gap = max(220, (gx1 - gx0) // 2)
        for idx, w in enumerate(words):
            c_idx = idx // 4
            r_idx = idx % 4
            wx = gx0 + c_idx * col_gap
            wy = list_y + 38 + r_idx * 32
            if wy < paper_height - 25:
                draw.text((wx, wy), w, fill=(40, 40, 40), font=sub_font)

    bgr = cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    return bgr, (gx0, gy0, gx1, gy1)


def project_sheet_onto_desk(
    sheet_bgr: np.ndarray,
    grid_bbox: Tuple[int, int, int, int],
    out_size: Tuple[int, int] = (1280, 720),
    angle_deg: float = 0.0,
    tilt_x: float = 0.0,
    tilt_y: float = 0.0,
    scale: float = 0.55,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    desk_color: Tuple[int, int, int] = (72, 95, 118),
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp a printed sheet onto a textured desk background via 3D-like projective homography.

    Returns (scene_bgr, gt_grid_corners_4x2).
    """
    sw, sh = sheet_bgr.shape[1], sheet_bgr.shape[0]
    dw, dh = out_size


    rng = np.random.default_rng(42)
    desk = np.full((dh, dw, 3), desk_color, dtype=np.int16)
    tex = rng.normal(0, 6.0, size=(dh, dw, 1)).astype(np.int16)
    desk = np.clip(desk + tex, 0, 255).astype(np.uint8)


    aspect = sw / float(sh)
    pts_3d = np.array(
        [[-aspect, -1.0, 0.0], [aspect, -1.0, 0.0], [aspect, 1.0, 0.0], [-aspect, 1.0, 0.0]],
        dtype=np.float32,
    )


    rz = math.radians(angle_deg)
    rx = math.radians(tilt_x)
    ry = math.radians(tilt_y)

    Rz = np.array(
        [[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]],
        dtype=np.float32,
    )
    Rx = np.array(
        [[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]],
        dtype=np.float32,
    )
    Ry = np.array(
        [[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]],
        dtype=np.float32,
    )
    R = Ry @ Rx @ Rz
    rot_pts = (pts_3d @ R.T)


    focal = 2.6
    z_cam = focal / max(0.2, scale)
    proj_2d = np.zeros((4, 2), dtype=np.float32)
    for i in range(4):
        z = z_cam + rot_pts[i, 2]
        u = (rot_pts[i, 0] * focal / z) * (dh * 0.5) + dw * 0.5 + offset_xy[0]
        v = (rot_pts[i, 1] * focal / z) * (dh * 0.5) + dh * 0.5 + offset_xy[1]
        proj_2d[i] = [u, v]

    src_paper = np.array([[0, 0], [sw, 0], [sw, sh], [0, sh]], dtype=np.float32)
    H_sheet = cv2.getPerspectiveTransform(src_paper, proj_2d)

    warped_sheet = cv2.warpPerspective(
        sheet_bgr, H_sheet, (dw, dh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    mask = np.full((sh, sw), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(mask, H_sheet, (dw, dh), flags=cv2.INTER_NEAREST)

    scene = desk.copy()
    m_bool = warped_mask > 0
    scene[m_bool] = warped_sheet[m_bool]

    gx0, gy0, gx1, gy1 = grid_bbox
    gt_grid = np.array([[gx0, gy0], [gx1, gy0], [gx1, gy1], [gx0, gy1]], dtype=np.float32)
    gt_grid_proj = cv2.perspectiveTransform(gt_grid.reshape(-1, 1, 2), H_sheet).reshape(4, 2)
    return scene, gt_grid_proj


def build_synthetic_grid(
    rows: int,
    cols: int,
    words: Sequence[str],
    seed: int = 123,
) -> List[str]:
    
    rng = random.Random(seed)
    board: List[List[Optional[str]]] = [[None for _ in range(cols)] for _ in range(rows)]
    dirs = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]

    for word in words:
        placed = False
        for _ in range(300):
            dr, dc = rng.choice(dirs)
            r0 = rng.randrange(rows)
            c0 = rng.randrange(cols)
            r1 = r0 + (len(word) - 1) * dr
            c1 = c0 + (len(word) - 1) * dc
            if not (0 <= r1 < rows and 0 <= c1 < cols):
                continue
            ok = True
            for i, ch in enumerate(word):
                cur = board[r0 + i * dr][c0 + i * dc]
                if cur is not None and cur != ch:
                    ok = False
                    break
            if ok:
                for i, ch in enumerate(word):
                    board[r0 + i * dr][c0 + i * dc] = ch
                placed = True
                break
        if not placed:
            raise RuntimeError(f"Could not place word '{word}' in {rows}x{cols} grid")

    letters = string.ascii_uppercase
    return [
        "".join(ch if ch is not None else rng.choice(letters) for ch in row)
        for row in board
    ]


def render_text_distractor_page(out_size: Tuple[int, int] = (1280, 720)) -> np.ndarray:
    
    w, h = out_size
    page = np.full((h, w, 3), 240, dtype=np.uint8)
    cv2.rectangle(page, (220, 40), (1060, 680), (252, 252, 250), -1)
    cv2.rectangle(page, (220, 40), (1060, 680), (40, 40, 40), 3)
    lines = [
        "COMPUTER VISION COURSE PROJECT REPORT",
        "Classical Computer Vision relies on deterministic geometric",
        "and photometric pipelines without deep neural networks.",
        "This paragraph of prose text has horizontal line spacing",
        "but lacks periodic vertical columns or square grid cells.",
        "Therefore the grid detector must reject this frame cleanly",
        "instead of hallucinating a false word search puzzle.",
        "Testing non-grid rejection across diverse text layouts.",
    ]
    for i, line in enumerate(lines):
        cv2.putText(
            page, line, (260, 120 + i * 62), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2, cv2.LINE_AA
        )
    return page


# B1 Reference Arabic 9x9 isolated-letter grid (RTL & 8 directions)
ARABIC_REF_WORDS: List[str] = [
    "قمر",
    "شمس",
    "بحر",
    "نجم",
    "كتاب",
    "قلم",
    "ورد",
    "جبل",
]

ARABIC_REF_GRID: List[str] = [
    "سضطغرمقظع",
    "فزخذشصثنه",
    "حكجتمفبظص",
    "خدلجبغحذز",
    "صقطسأرثعك".replace("أ", "ا"),
    "ضرحمقلفيو",
    "طزجبدعصشث",
    "غخوذرنسهط",
    "قشثتخضظلج",
]

# B2 Reference 9x9 Free-Path (Wasla-style) grid from PDF Page 8
FREEPATH_REF_GRID: List[str] = [
    "FNWNUJPGZ",
    "PCAFQQHZA",
    "ALSMCEZYH",
    "HWBEXYNTO",
    "BARPWDULA",
    "EXCDZAOFR",
    "XKMPEFVBP",
    "HCPIXELVY",
    "YSXCDRPRM",
]
FREEPATH_REF_WORDS: List[str] = [
    "CAMERA",
    "PIXEL",
    "BAR",
    "MAP",
    "CODE",
]


def _verify_and_build_arabic_ref_grid() -> List[str]:
    
    alphabet = list("ابتثجحخدذرزسشصضطظعغفقكلمنهوي")
    rng = random.Random(2026)
    board: List[List[Optional[str]]] = [[None] * 9 for _ in range(9)]
    placements = [
        ("قمر", (0, 7), (0, -1)),
        ("شمس", (1, 1), (1, 0)),
        ("بحر", (2, 8), (0, -1)),
        ("نجم", (4, 5), (1, -1)),
        ("كتاب", (6, 7), (0, -1)),
        ("قلم", (8, 7), (0, -1)),
        ("ورد", (7, 4), (0, -1)),
        ("جبل", (2, 4), (1, 0)),
    ]
    for word, (r0, c0), (dr, dc) in placements:
        for i, ch in enumerate(word):
            r, c = r0 + i * dr, c0 + i * dc
            assert board[r][c] in (None, ch), f"Conflict at {(r, c)} for {word}"
            board[r][c] = ch
    return [
        "".join(ch if ch is not None else rng.choice(alphabet) for ch in row)
        for row in board
    ]


def render_arabic_sheet_image(
    grid_rows: Sequence[str],
    words: Sequence[str],
    font_path: str = r"C:\Windows\Fonts\tahoma.ttf",
    cell_px: int = 72,
    internal_lines: bool = False,
    border_thickness: int = 5,
    paper_width: int = 960,
    paper_height: int = 1240,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    
    rows = len(grid_rows)
    cols = len(grid_rows[0])
    img = Image.new("RGB", (paper_width, paper_height), (248, 247, 243))
    draw = ImageDraw.Draw(img)

    if not Path(font_path).exists():
        font_path = r"C:\Windows\Fonts\tahoma.ttf"
    title_font = ImageFont.truetype(font_path, 38)
    cell_font = ImageFont.truetype(font_path, int(cell_px * 0.56))
    sub_font = ImageFont.truetype(font_path, 26)

    draw.text((paper_width // 2, 74), "WORD SEARCH (ARABIC)", fill=(25, 25, 25), font=title_font, anchor="mm")

    grid_w = cols * cell_px
    grid_h = rows * cell_px
    pad = max(14, cell_px // 3)
    gx0 = (paper_width - (grid_w + 2 * pad)) // 2
    gy0 = 140
    gx1 = gx0 + grid_w + 2 * pad
    gy1 = gy0 + grid_h + 2 * pad

    draw.rectangle([gx0, gy0, gx1, gy1], outline=(18, 18, 18), width=border_thickness)

    if internal_lines:
        for r in range(1, rows):
            y = gy0 + pad + r * cell_px
            draw.line([(gx0, y), (gx1, y)], fill=(50, 50, 50), width=2)
        for c in range(1, cols):
            x = gx0 + pad + c * cell_px
            draw.line([(x, gy0), (x, gy1)], fill=(50, 50, 50), width=2)

    for r, row_str in enumerate(grid_rows):
        for c, ch in enumerate(row_str):
            cx = gx0 + pad + int((c + 0.5) * cell_px)
            cy = gy0 + pad + int((r + 0.5) * cell_px)
            draw.text((cx, cy), ch, fill=(20, 20, 20), font=cell_font, anchor="mm")

    list_y = gy1 + 48
    if list_y + 120 < paper_height:
        draw.text((gx0, list_y), "FIND THESE WORDS (UTF-8 RTL)", fill=(35, 35, 35), font=sub_font)
        col_gap = max(220, (gx1 - gx0) // 2)
        for idx, w in enumerate(words):
            c_idx = idx // 4
            r_idx = idx % 4
            wx = gx0 + c_idx * col_gap + 40
            wy = list_y + 52 + r_idx * 38
            if wy < paper_height - 25:
                draw.text((wx, wy), w[::-1], fill=(40, 40, 40), font=sub_font)

    bgr = cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    return bgr, (gx0, gy0, gx1, gy1)


def generate_printable_samples(out_dir: Path | str = "sample_data") -> None:
    
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)


    ref_img, _ = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS, title="WORD SEARCH")
    cv2.imwrite(str(out / "sheet_12x12_reference.png"), ref_img)


    words_8 = ["PYTHON", "OPENCV", "MATRIX", "FILTER", "TRACK"]
    grid_8 = build_synthetic_grid(8, 8, words_8, seed=7)
    img_8, _ = render_sheet_image(grid_8, words_8, title="WORD SEARCH 8X8", cell_px=68, internal_lines=True)
    cv2.imwrite(str(out / "sheet_8x8_ruled.png"), img_8)
    (out / "words_8x8.txt").write_text("\n".join(words_8) + "\n", encoding="utf-8")


    words_16 = ["HOMOGRAPHY", "PERSPECTIVE", "TEMPLATE", "CONTOUR", "LAPLACIAN", "ROTATION", "SEARCH", "CORNER"]
    grid_16 = build_synthetic_grid(16, 16, words_16, seed=99)
    img_16, _ = render_sheet_image(grid_16, words_16, title="WORD SEARCH 16X16", cell_px=44, internal_lines=False)
    cv2.imwrite(str(out / "sheet_16x16_large.png"), img_16)
    (out / "words_16x16.txt").write_text("\n".join(words_16) + "\n", encoding="utf-8")


    ar_grid = _verify_and_build_arabic_ref_grid()
    ar_img, _ = render_arabic_sheet_image(ar_grid, ARABIC_REF_WORDS)
    cv2.imwrite(str(out / "sheet_arabic_9x9.png"), ar_img)
    (out / "words_ar.txt").write_text("\n".join(ARABIC_REF_WORDS) + "\n", encoding="utf-8")


    fp_words = ["CAMERA", "PIXEL", "BAR", "ALPS", "CAMP"]





    fp_words = ["CAMERA", "PIXEL", "WAR", "ARC", "LAMP"]









    fp_words = ["CAMERA", "PIXEL", "BARE", "WARP", "SCAM"]
    fp_img, _ = render_sheet_image(FREEPATH_REF_GRID, fp_words, title="FREE-PATH SEARCH", cell_px=64, internal_lines=True)
    cv2.imwrite(str(out / "sheet_freepath_9x9.png"), fp_img)
    (out / "words_freepath.txt").write_text("\n".join(fp_words) + "\n", encoding="utf-8")


if __name__ == "__main__":
    generate_printable_samples()
    print("Generated printable sample sheets in sample_data/")
