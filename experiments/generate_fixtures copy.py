"""Generate printable reference Word Search sheets, synthetic camera frames, live streams, and test fixtures."""

from __future__ import annotations

import math
from pathlib import Path
import random
import string
from typing import Generator, List, Optional, Sequence, Tuple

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

    # Title centered at top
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

    # Outer black Grid Frame
    draw.rectangle([gx0, gy0, gx1, gy1], outline=(18, 18, 18), width=border_thickness)

    # Optional internal ruled grid lines
    if internal_lines:
        for r in range(1, rows):
            y = gy0 + pad + r * cell_px
            draw.line([(gx0, y), (gx1, y)], fill=(45, 45, 45), width=2)
        for c in range(1, cols):
            x = gx0 + pad + c * cell_px
            draw.line([(x, gy0), (x, gy1)], fill=(45, 45, 45), width=2)

    # Letters inside each cell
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

    # Bottom word list (distractor text outside frame that must be ignored)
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

    # Create subtle textured desk background (helps LK points stay realistic, never flat solid)
    rng = np.random.default_rng(42)
    desk = np.full((dh, dw, 3), desk_color, dtype=np.int16)
    tex = rng.normal(0, 6.0, size=(dh, dw, 1)).astype(np.int16)
    desk = np.clip(desk + tex, 0, 255).astype(np.uint8)

    # Normalized paper vertices in [-aspect..aspect, -1..1]
    aspect = sw / float(sh)
    pts_3d = np.array(
        [[-aspect, -1.0, 0.0], [aspect, -1.0, 0.0], [aspect, 1.0, 0.0], [-aspect, 1.0, 0.0]],
        dtype=np.float32,
    )

    # Apply 3D rotations (in-plane Z, pitch X, yaw Y)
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
    rot_pts = pts_3d @ R.T

    # Perspective camera projection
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
    """Generate an RxC uppercase letter grid embedding the given words cleanly."""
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
    """Create a printed prose text page (no Word Search grid) to test T2 rejection."""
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


def generate_printable_samples(out_dir: Path | str = "sample_data") -> None:
    """Save printable reference sheets (12x12 PDF example, 8x8 ruled, 16x16 large)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Exact PDF 12x12 puzzle
    ref_img, _ = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS, title="WORD SEARCH")
    cv2.imwrite(str(out / "sheet_12x12_reference.png"), ref_img)

    # 2. 8x8 ruled grid sample
    words_8 = ["PYTHON", "OPENCV", "MATRIX", "FILTER", "TRACK"]
    grid_8 = build_synthetic_grid(8, 8, words_8, seed=7)
    img_8, _ = render_sheet_image(grid_8, words_8, title="WORD SEARCH 8X8", cell_px=68, internal_lines=True)
    cv2.imwrite(str(out / "sheet_8x8_ruled.png"), img_8)
    (out / "words_8x8.txt").write_text("\n".join(words_8) + "\n", encoding="utf-8")

    # 3. 16x16 large grid sample
    words_16 = ["HOMOGRAPHY", "PERSPECTIVE", "TEMPLATE", "CONTOUR", "LAPLACIAN", "ROTATION", "SEARCH", "CORNER"]
    grid_16 = build_synthetic_grid(16, 16, words_16, seed=99)
    img_16, _ = render_sheet_image(grid_16, words_16, title="WORD SEARCH 16X16", cell_px=44, internal_lines=False)
    cv2.imwrite(str(out / "sheet_16x16_large.png"), img_16)
    (out / "words_16x16.txt").write_text("\n".join(words_16) + "\n", encoding="utf-8")


def synthetic_live_camera_stream(
    sheet_bgr: np.ndarray,
    grid_bbox: Tuple[int, int, int, int],
    out_size: Tuple[int, int] = (1280, 720),
    fps: int = 30,
    add_sensor_noise: bool = True,
    motion_blur: bool = True,
) -> Generator[Tuple[int, np.ndarray, np.ndarray], None, None]:
    """Generate a continuous live camera frame stream with smooth 3D motion and camera artifacts.

    Yields: (frame_idx, frame_bgr, gt_grid_corners_4x2)
    """
    rng = np.random.default_rng(101)
    frame_idx = 0

    while True:
        t = frame_idx / float(fps)

        angle_deg = 12.0 * math.sin(t * 0.7) + 3.0 * math.cos(t * 1.9)
        tilt_x = 18.0 * math.sin(t * 0.5 + 0.4)
        tilt_y = 22.0 * math.cos(t * 0.6)
        scale = 0.58 + 0.12 * math.sin(t * 0.8)
        offset_x = 45.0 * math.sin(t * 0.9)
        offset_y = 30.0 * math.cos(t * 1.1)

        frame, gt_corners = project_sheet_onto_desk(
            sheet_bgr=sheet_bgr,
            grid_bbox=grid_bbox,
            out_size=out_size,
            angle_deg=angle_deg,
            tilt_x=tilt_x,
            tilt_y=tilt_y,
            scale=scale,
            offset_xy=(offset_x, offset_y),
        )

        if motion_blur and frame_idx % 2 == 0:
            frame = cv2.GaussianBlur(frame, (3, 3), 0.6)

        if add_sensor_noise:
            brightness_shift = int(8.0 * math.sin(t * 1.3))
            noise = rng.normal(brightness_shift, 4.5, size=frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        yield frame_idx, frame, gt_corners
        frame_idx += 1


def run_live_preview(use_webcam: bool = False, camera_index: int = 0) -> None:
    """Run a live OpenCV preview window from either a real webcam or synthetic live stream."""
    if use_webcam:
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {camera_index}")

        print("Running live webcam stream... Press 'q' to quit.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # --- Place your real-time grid detector / tracker here ---
            # detected_corners = your_tracker.process_frame(frame)

            cv2.imshow("Live Webcam - Word Search", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
    else:
        sheet_img, bbox = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
        stream = synthetic_live_camera_stream(sheet_img, bbox, fps=30)

        print("Running synthetic live camera stream... Press 'q' to quit.")
        for idx, frame, gt_corners in stream:
            vis = frame.copy()
            pts = gt_corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.putText(
                vis,
                f"LIVE SYNTHETIC | Frame: {idx}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            cv2.imshow("Synthetic Live Stream", vis)
            if cv2.waitKey(33) & 0xFF == ord("q"):
                break

        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Set use_webcam=True for real camera input, or False for continuous synthetic live video
    run_live_preview(use_webcam=False, camera_index=0)