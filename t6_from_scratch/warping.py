"""Pure-NumPy vectorized Inverse Perspective Warping with Bilinear Interpolation (T6)."""

from __future__ import annotations

from typing import Tuple, Union

import numpy as np


def warp_perspective_bilinear(
    img: np.ndarray,
    H: np.ndarray,
    out_size: Tuple[int, int],
    border_value: Union[int, float, Tuple[int, ...]] = 0,
) -> np.ndarray:
    """Warp an image via homography ``H`` (src -> dst) using vectorized inverse bilinear sampling.

    Contains NO Python loops over pixels.

    Args:
        img: Source 2D grayscale ``(H, W)`` or 3D color ``(H, W, C)`` array.
        H: 3x3 homography mapping source ``(x, y)`` to destination ``(x', y')``.
        out_size: ``(out_w, out_h)`` matching OpenCV's ``dsize`` convention.
        border_value: Fill value for output pixels mapped outside source bounds.
    """
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {img.shape}")
    H = np.asarray(H, dtype=np.float64)
    if H.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) homography, got {H.shape}")

    out_w, out_h = int(out_size[0]), int(out_size[1])
    src_h, src_w = img.shape[:2]
    is_color = img.ndim == 3

    H_inv = np.linalg.inv(H)

    # Vectorized destination pixel coordinate grid
    xs = np.arange(out_w, dtype=np.float64)
    ys = np.arange(out_h, dtype=np.float64)
    dst_x, dst_y = np.meshgrid(xs, ys)  # (out_h, out_w)

    # Apply H_inv in homogeneous coordinates: [u, v, w]^T = H_inv @ [dst_x, dst_y, 1]^T
    u = H_inv[0, 0] * dst_x + H_inv[0, 1] * dst_y + H_inv[0, 2]
    v = H_inv[1, 0] * dst_x + H_inv[1, 1] * dst_y + H_inv[1, 2]
    w = H_inv[2, 0] * dst_x + H_inv[2, 1] * dst_y + H_inv[2, 2]

    safe_w = np.where(np.abs(w) > 1e-12, w, 1.0)
    src_x = np.where(np.abs(w) > 1e-12, u / safe_w, -1.0)
    src_y = np.where(np.abs(w) > 1e-12, v / safe_w, -1.0)

    # Valid pixels strictly within source [0, W-1] x [0, H-1]
    valid = (src_x >= 0.0) & (src_x <= src_w - 1.0) & (src_y >= 0.0) & (src_y <= src_h - 1.0)

    # Bilinear neighbor coordinates (clamped so indexing is safe everywhere)
    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    x1 = x0 + 1
    y1 = y0 + 1

    fx = src_x - x0
    fy = src_y - y0

    x0_c = np.clip(x0, 0, src_w - 1)
    x1_c = np.clip(x1, 0, src_w - 1)
    y0_c = np.clip(y0, 0, src_h - 1)
    y1_c = np.clip(y1, 0, src_h - 1)

    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    src_f = img.astype(np.float64)
    if is_color:
        out_shape = (out_h, out_w, img.shape[2])
        w00 = w00[:, :, None]
        w10 = w10[:, :, None]
        w01 = w01[:, :, None]
        w11 = w11[:, :, None]
        valid_b = valid[:, :, None]
        fill = np.broadcast_to(np.asarray(border_value, dtype=np.float64), out_shape)
    else:
        out_shape = (out_h, out_w)
        valid_b = valid
        fill = float(border_value) if not isinstance(border_value, tuple) else float(border_value[0])

    sampled = (
        w00 * src_f[y0_c, x0_c]
        + w10 * src_f[y0_c, x1_c]
        + w01 * src_f[y1_c, x0_c]
        + w11 * src_f[y1_c, x1_c]
    )
    out = np.where(valid_b, sampled, fill)

    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        return np.clip(np.rint(out), info.min, info.max).astype(img.dtype)
    return out.astype(img.dtype)
