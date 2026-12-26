"""Live camera demo running all 4 pure-NumPy T6 algorithms in real time.

Usage:
    python -m t6_from_scratch.live_demo --source 0
    python -m t6_from_scratch.live_demo --source http://192.168.1.5:8080/video
    python -m t6_from_scratch.live_demo --source sample_data/sheet_12x12_reference.png --max-frames 1 --no-display

Keys:
    q / ESC  Quit
    1/2/3/4  Switch morphology op: erode / dilate / opening / closing
    t        Capture center ROI as live NCC template
    m        Toggle horizontal mirror
    s        Save snapshot to snapshots/
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Deque, List, Optional

import cv2
import numpy as np

from ar_wordsearch.video import VideoSource
from .homography import compute_homography_dlt
from .morphology import (
    closing,
    connected_components_labeling,
    dilate,
    erode,
    opening,
)
from .template_matching import match_template_ncc
from .warping import warp_perspective_bilinear

MORPH_OPS = {
    "erode": erode,
    "dilate": dilate,
    "opening": opening,
    "closing": closing,
}


def _colorize_labels(labels: np.ndarray, num_labels: int) -> np.ndarray:
    """Map integer CCL labels to bright BGR colors (0 -> black background)."""
    h, w = labels.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    if num_labels <= 1:
        return out
    rng = np.random.default_rng(12345)
    palette = rng.integers(60, 255, size=(num_labels, 3), dtype=np.uint8)
    palette[0] = (0, 0, 0)
    return palette[labels]


def process_t6_frame(
    frame_bgr: np.ndarray,
    morph_name: str = "opening",
    template_gray: Optional[np.ndarray] = None,
    panel_size: tuple[int, int] = (320, 240),
) -> tuple[np.ndarray, int, float]:
    """Process one frame through all 4 pure-NumPy T6 modules into a 2x2 BGR dashboard."""
    pw, ph = panel_size
    small_bgr = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

    # Panel 1 (TL): Pure-NumPy Morphology on adaptive binary mask
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8
    )
    k3 = np.ones((3, 3), dtype=np.uint8)
    morph_out = MORPH_OPS[morph_name](binary, k3)
    p_morph = cv2.cvtColor(morph_out, cv2.COLOR_GRAY2BGR)
    cv2.putText(
        p_morph, f"T6 Morph: {morph_name} (1-4)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA
    )

    # Panel 2 (TR): Pure-NumPy Two-Pass Connected Components Labeling (8-conn)
    ccl_h, ccl_w = 180, 240
    ccl_bin = cv2.resize(morph_out, (ccl_w, ccl_h), interpolation=cv2.INTER_NEAREST)
    num_labels, labels = connected_components_labeling(ccl_bin, connectivity=8)
    p_ccl = cv2.resize(_colorize_labels(labels, num_labels), (pw, ph), interpolation=cv2.INTER_NEAREST)
    cv2.putText(
        p_ccl, f"T6 CCL (8-conn): {num_labels - 1} objs", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA
    )

    # Panel 3 (BL): Pure-NumPy Normalized DLT Homography + Vectorized Bilinear Inverse Warp
    src_quad = np.array(
        [[pw * 0.14, ph * 0.16], [pw * 0.86, ph * 0.10], [pw * 0.90, ph * 0.88], [pw * 0.08, ph * 0.82]],
        dtype=np.float64,
    )
    dst_quad = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float64)
    H_dlt = compute_homography_dlt(src_quad, dst_quad)
    p_warp = warp_perspective_bilinear(small_bgr, H_dlt, (pw, ph), border_value=(18, 18, 24))
    cv2.putText(
        p_warp, "T6 DLT + Bilinear Warp", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 255, 120), 1, cv2.LINE_AA
    )

    # Panel 4 (BR): Pure-NumPy FFT+PrefixSum NCC Template Matching
    if template_gray is None:
        ty0, tx0, th, tw = ph // 2 - 20, pw // 2 - 20, 40, 40
        tmpl = gray[ty0 : ty0 + th, tx0 : tx0 + tw]
    else:
        tmpl = template_gray
    ncc_map = match_template_ncc(gray, tmpl)
    peak_y, peak_x = np.unravel_index(int(np.argmax(ncc_map)), ncc_map.shape)
    peak_val = float(ncc_map[peak_y, peak_x])
    heat_u8 = np.clip((ncc_map + 1.0) * 127.5, 0, 255).astype(np.uint8)
    p_ncc = cv2.resize(cv2.applyColorMap(heat_u8, cv2.COLORMAP_VIRIDIS), (pw, ph), interpolation=cv2.INTER_LINEAR)
    sx = pw / float(max(1, ncc_map.shape[1]))
    sy = ph / float(max(1, ncc_map.shape[0]))
    cv2.circle(p_ncc, (int(round(peak_x * sx)), int(round(peak_y * sy))), 6, (0, 255, 255), 2)
    cv2.putText(
        p_ncc, f"T6 NCC peak={peak_val:.2f} ('t' cap)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA
    )

    # Assemble 2x2 grid
    top = np.hstack([p_morph, p_ccl])
    bot = np.hstack([p_warp, p_ncc])
    dashboard = np.vstack([top, bot])
    return dashboard, num_labels - 1, peak_val


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m t6_from_scratch.live_demo",
        description="Real-time live camera dashboard running pure-NumPy T6 algorithms.",
    )
    parser.add_argument("--source", default="0", help="Camera index (0), stream URL, video, or image.")
    parser.add_argument("--mirror", action="store_true", help="Mirror camera frame horizontally.")
    parser.add_argument("--no-display", action="store_true", help="Run headlessly without GUI.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames.")
    parser.add_argument("--save-dir", default="snapshots", help="Snapshot output folder ('s' key).")
    args = parser.parse_args(argv)

    morph_names = list(MORPH_OPS.keys())
    morph_idx = 2  # start with "opening"
    mirror = args.mirror
    template_gray: Optional[np.ndarray] = None
    frame_dts: Deque[float] = deque(maxlen=30)
    window_name = "T6 From-Scratch Live Camera Demo"
    save_dir = Path(args.save_dir)

    with VideoSource(source=args.source, target_size=(640, 480)) as vs:
        if not args.no_display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        try:
            count = 0
            while True:
                t0 = time.perf_counter()
                ok, frame = vs.read()
                if not ok or frame is None:
                    break
                count += 1
                if mirror:
                    frame = cv2.flip(frame, 1)

                dashboard, n_objs, peak = process_t6_frame(
                    frame,
                    morph_name=morph_names[morph_idx],
                    template_gray=template_gray,
                )
                dt = time.perf_counter() - t0
                frame_dts.append(dt)
                med_fps = 1.0 / float(np.median(list(frame_dts))) if frame_dts else 0.0

                cv2.rectangle(dashboard, (0, dashboard.shape[0] - 28), (dashboard.shape[1], dashboard.shape[0]), (18, 22, 28), -1)
                cv2.putText(
                    dashboard,
                    f"FPS: {med_fps:4.1f} | [1-4] morph | [t] capture NCC tmpl | [m] mirror | [s] snap | [q] quit",
                    (10, dashboard.shape[0] - 9),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (220, 230, 240),
                    1,
                    cv2.LINE_AA,
                )

                if not args.no_display:
                    cv2.imshow(window_name, dashboard)
                    wait_ms = 0 if vs.mode == "image" else 1
                    key = cv2.waitKey(wait_ms) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                        morph_idx = int(chr(key)) - 1
                    elif key == ord("m"):
                        mirror = not mirror
                    elif key == ord("t"):
                        sg = cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2GRAY)
                        template_gray = sg[100:140, 140:180].copy()
                    elif key == ord("s"):
                        save_dir.mkdir(parents=True, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        cv2.imwrite(str(save_dir / f"t6_live_{ts}.png"), dashboard)

                if args.max_frames is not None and count >= args.max_frames:
                    break

            if args.no_display:
                print(f"T6 live demo processed {count} frame(s) | last objs={n_objs} | peak NCC={peak:.3f}")
        finally:
            if not args.no_display:
                cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
