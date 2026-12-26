"""Pure-NumPy Template Matching: Zero-mean Normalized Cross-Correlation (NCC) and SSD (T6)."""

from __future__ import annotations

import numpy as np


def _window_sums_2d(arr: np.ndarray, win_h: int, win_w: int) -> np.ndarray:
    """Compute exact sum over every (win_h, win_w) valid window using a 2D prefix sum."""
    h, w = arr.shape
    padded = np.zeros((h + 1, w + 1), dtype=np.float64)
    padded[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return (
        padded[win_h:, win_w:]
        - padded[:-win_h, win_w:]
        - padded[win_h:, :-win_w]
        + padded[:-win_h, :-win_w]
    )


def _cross_correlate_valid_fft(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Compute exact valid 2D linear cross-correlation ``sum(I[y+j, x+i] * T[j, i])`` via FFT."""
    ih, iw = image.shape
    th, tw = template.shape
    fft_h = 1 << int(np.ceil(np.log2(ih + th - 1)))
    fft_w = 1 << int(np.ceil(np.log2(iw + tw - 1)))

    # Flip template so convolution equals cross-correlation
    t_flip = template[::-1, ::-1]
    conv = np.fft.irfft2(
        np.fft.rfft2(image, s=(fft_h, fft_w)) * np.fft.rfft2(t_flip, s=(fft_h, fft_w)),
        s=(fft_h, fft_w),
    )
    # Valid region starts at (th - 1, tw - 1)
    out_h = ih - th + 1
    out_w = iw - tw + 1
    return conv[th - 1 : th - 1 + out_h, tw - 1 : tw - 1 + out_w]


def _prepare_gray_pair(image: np.ndarray, template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if image.ndim != 2 or template.ndim != 2:
        raise ValueError("Expected 2D grayscale image and template arrays")
    th, tw = template.shape
    ih, iw = image.shape
    if th > ih or tw > iw:
        raise ValueError(f"Template {template.shape} must not exceed image {image.shape}")
    return image.astype(np.float64), template.astype(np.float64)


def match_template_ncc(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Compute zero-mean Normalized Cross-Correlation equivalent to ``cv2.TM_CCOEFF_NORMED``.

    Output shape is ``(H - h_t + 1, W - w_t + 1)``, float32 in ``[-1.0, 1.0]``.
    """
    img, tmpl = _prepare_gray_pair(image, template)
    th, tw = tmpl.shape
    n_pix = float(th * tw)

    t_zero = tmpl - tmpl.mean()
    t_energy = float(np.sum(t_zero * t_zero))
    if t_energy <= 1e-12:
        return np.zeros((img.shape[0] - th + 1, img.shape[1] - tw + 1), dtype=np.float32)

    # Numerator: sum((I - I_bar) * (T - T_bar)) == sum(I * T_zero) since sum(T_zero) == 0
    numer = _cross_correlate_valid_fft(img, t_zero)

    # Denominator: sqrt(t_energy * (sum(I^2) - sum(I)^2 / N))
    s1 = _window_sums_2d(img, th, tw)
    s2 = _window_sums_2d(img * img, th, tw)
    i_var = np.maximum(0.0, s2 - (s1 * s1) / n_pix)
    denom = np.sqrt(t_energy * i_var)

    ncc = np.where(denom > 1e-9, numer / np.maximum(denom, 1e-9), 0.0)
    return np.clip(ncc, -1.0, 1.0).astype(np.float32)


def match_template_ssd(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Compute Sum of Squared Differences (SSD) for lighting-invariance comparison vs NCC."""
    img, tmpl = _prepare_gray_pair(image, template)
    th, tw = tmpl.shape
    s2 = _window_sums_2d(img * img, th, tw)
    t2 = float(np.sum(tmpl * tmpl))
    cross = _cross_correlate_valid_fft(img, tmpl)
    ssd = np.maximum(0.0, s2 - 2.0 * cross + t2)
    return ssd.astype(np.float32)
