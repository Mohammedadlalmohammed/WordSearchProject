"""Pure-NumPy Morphological operations and Two-Pass Connected Components Labeling (T6)."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _normalize_kernel(kernel: Optional[np.ndarray]) -> np.ndarray:
    if kernel is None:
        return np.ones((3, 3), dtype=bool)
    k = np.asarray(kernel)
    if k.ndim != 2:
        raise ValueError(f"Expected 2D structuring element, got shape {k.shape}")
    mask = k != 0
    if not mask.any():
        raise ValueError("Structuring element must have at least one non-zero entry")
    return mask


def erode(img: np.ndarray, kernel: Optional[np.ndarray] = None) -> np.ndarray:
    """Grayscale/binary morphological erosion using shifted NumPy views (no pixel loops)."""
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image array, got shape {img.shape}")
    k = _normalize_kernel(kernel)
    kh, kw = k.shape
    anchor_y, anchor_x = kh // 2, kw // 2
    pad_top, pad_bot = anchor_y, kh - 1 - anchor_y
    pad_left, pad_right = anchor_x, kw - 1 - anchor_x

    fill_val = np.iinfo(img.dtype).max if np.issubdtype(img.dtype, np.integer) else np.inf
    padded = np.pad(
        img,
        ((pad_top, pad_bot), (pad_left, pad_right)),
        mode="constant",
        constant_values=fill_val,
    )
    h, w = img.shape
    out = np.full((h, w), fill_val, dtype=img.dtype)
    ys, xs = np.where(k)
    for ky, kx in zip(ys, xs):
        np.minimum(out, padded[ky : ky + h, kx : kx + w], out=out)
    return out


def dilate(img: np.ndarray, kernel: Optional[np.ndarray] = None) -> np.ndarray:
    """Grayscale/binary morphological dilation using shifted NumPy views (no pixel loops)."""
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image array, got shape {img.shape}")
    k = _normalize_kernel(kernel)
    kh, kw = k.shape
    anchor_y, anchor_x = kh // 2, kw // 2
    pad_top, pad_bot = anchor_y, kh - 1 - anchor_y
    pad_left, pad_right = anchor_x, kw - 1 - anchor_x

    fill_val = np.iinfo(img.dtype).min if np.issubdtype(img.dtype, np.integer) else -np.inf
    padded = np.pad(
        img,
        ((pad_top, pad_bot), (pad_left, pad_right)),
        mode="constant",
        constant_values=fill_val,
    )
    h, w = img.shape
    out = np.full((h, w), fill_val, dtype=img.dtype)
    ys, xs = np.where(k)
    for ky, kx in zip(ys, xs):
        np.maximum(out, padded[ky : ky + h, kx : kx + w], out=out)
    return out


def opening(img: np.ndarray, kernel: Optional[np.ndarray] = None) -> np.ndarray:
    """Morphological opening: erosion followed by dilation."""
    return dilate(erode(img, kernel), kernel)


def closing(img: np.ndarray, kernel: Optional[np.ndarray] = None) -> np.ndarray:
    """Morphological closing: dilation followed by erosion."""
    return erode(dilate(img, kernel), kernel)


def connected_components_labeling(
    binary: np.ndarray,
    connectivity: int = 8,
) -> Tuple[int, np.ndarray]:
    """Two-pass Connected Components Labeling with Union-Find (path compression).

    Args:
        binary: 2D array where non-zero pixels are foreground.
        connectivity: ``4`` or ``8``.

    Returns:
        ``(num_labels, labels)`` where ``num_labels`` includes background ``0``,
        matching ``cv2.connectedComponents``.
    """
    if binary.ndim != 2:
        raise ValueError(f"Expected 2D binary image, got shape {binary.shape}")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    fg = binary != 0
    h, w = fg.shape
    labels = np.zeros((h, w), dtype=np.int32)
    if not fg.any():
        return 1, labels

    # Union-Find parent array (1-indexed labels; 0 reserved for background)
    parent = [0]

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(a: int, b: int) -> int:
        ra = find(a)
        rb = find(b)
        if ra == rb:
            return ra
        if ra < rb:
            parent[rb] = ra
            return ra
        parent[ra] = rb
        return rb

    next_label = 1
    # Pass 1: raster scan checking already-visited causal neighbors
    for r in range(h):
        row_fg = fg[r]
        if not row_fg.any():
            continue
        row_lbl = labels[r]
        prev_row = labels[r - 1] if r > 0 else None
        for c in range(w):
            if not row_fg[c]:
                continue
            nbrs = []
            if c > 0 and row_lbl[c - 1] > 0:
                nbrs.append(int(row_lbl[c - 1]))
            if prev_row is not None:
                if prev_row[c] > 0:
                    nbrs.append(int(prev_row[c]))
                if connectivity == 8:
                    if c > 0 and prev_row[c - 1] > 0:
                        nbrs.append(int(prev_row[c - 1]))
                    if c + 1 < w and prev_row[c + 1] > 0:
                        nbrs.append(int(prev_row[c + 1]))

            if not nbrs:
                row_lbl[c] = next_label
                parent.append(next_label)
                next_label += 1
            else:
                root = nbrs[0]
                for nb in nbrs[1:]:
                    root = union(root, nb)
                row_lbl[c] = root

    # Pass 2: flatten union-find tree and compact labels to 1..K (in raster discovery order)
    lut = np.zeros(next_label, dtype=np.int32)
    remap = np.zeros(next_label, dtype=np.int32)
    out_count = 1
    for lbl in range(1, next_label):
        r = find(lbl)
        if remap[r] == 0:
            remap[r] = out_count
            out_count += 1
        lut[lbl] = remap[r]

    labels = lut[labels]
    return out_count, labels
