"""Video capture, preprocessing, synthetic degradation, and timing utilities (T1)."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import math
from pathlib import Path
import re
import time
from typing import Deque, Dict, Iterator, List, Optional, Tuple, Union

import cv2
import numpy as np

from .config import VideoConfig

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
STREAM_PREFIXES = ("http://", "https://", "rtsp://", "rtsps://", "udp://")


def list_available_cameras(max_index: int = 5) -> List[int]:
    """Probe camera indices ``0..max_index-1`` and return those that deliver a frame."""
    available: List[int] = []
    prev_level = cv2.getLogLevel() if hasattr(cv2, "getLogLevel") else None
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(0)
    try:
        for idx in range(max_index):
            for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    ok, frame = cap.read()
                    cap.release()
                    if ok and frame is not None:
                        available.append(idx)
                        break
                else:
                    cap.release()
    finally:
        if prev_level is not None and hasattr(cv2, "setLogLevel"):
            cv2.setLogLevel(prev_level)
    return available


def _natural_sort_key(path: Path) -> List[Union[int, str]]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def resize_aspect_fit(
    frame: np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    """Resize frame to fit inside (target_width, target_height) preserving aspect ratio."""
    h, w = frame.shape[:2]
    if w == target_width and h == target_height:
        return frame
    scale = min(target_width / float(w), target_height / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    if new_w == target_width and new_h == target_height:
        return resized

    if frame.ndim == 2:
        canvas = np.zeros((target_height, target_width), dtype=frame.dtype)
    else:
        canvas = np.zeros((target_height, target_width, frame.shape[2]), dtype=frame.dtype)
    x0 = (target_width - new_w) // 2
    y0 = (target_height - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def downscale_for_detection(
    frame: np.ndarray,
    target_width: int = 640,
) -> Tuple[np.ndarray, float]:
    """Return a downscaled frame and the scale factor (small / full)."""
    h, w = frame.shape[:2]
    if w <= target_width:
        return frame, 1.0
    scale = target_width / float(w)
    new_h = max(1, int(round(h * scale)))
    small = cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_AREA)
    return small, scale


class VideoSource:
    """Unified source interface for live camera, video file, image folder, or image file."""

    def __init__(
        self,
        source: Union[int, str, Path] = 0,
        target_size: Optional[Tuple[int, int]] = (1280, 720),
        loop: bool = False,
    ) -> None:
        self.raw_source = source
        self.target_size = target_size
        self.loop = loop

        self._cap: Optional[cv2.VideoCapture] = None
        self._image_paths: List[Path] = []
        self._image_index: int = 0
        self.mode: str = ""
        self.is_live: bool = False
        self.source_fps: float = 30.0
        self.frame_count: int = -1

        self._open_source(source)

    def _open_source(self, source: Union[int, str, Path]) -> None:
        if isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit()):
            cam_idx = int(source)
            self.mode = "camera"
            self.is_live = True
            cap: Optional[cv2.VideoCapture] = None
            for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
                cand = cv2.VideoCapture(cam_idx, backend)
                if cand.isOpened():
                    cap = cand
                    break
                cand.release()
            if cap is None:
                raise RuntimeError(
                    f"Could not open camera index {cam_idx}. "
                    "Try --list-cameras, another index (e.g. --source 1), or a phone IP stream URL (http://...)."
                )
            # Prefer MJPG + minimal buffer for low-latency 1280x720@30fps on USB webcams
            cap.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG")))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
            if self.target_size is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.target_size[0]))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.target_size[1]))
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.source_fps = fps if fps and fps > 1.0 else 30.0
            self._cap = cap
            return

        if isinstance(source, str) and source.strip().lower().startswith(STREAM_PREFIXES):
            url = source.strip()
            self.mode = "stream"
            self.is_live = True
            cap = cv2.VideoCapture(url)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"Could not open live camera stream URL: {url}")
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.source_fps = fps if fps and fps > 1.0 else 30.0
            self._cap = cap
            return

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Video source path does not exist: {path}")

        if path.is_dir():
            self.mode = "folder"
            files = [
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]
            files.sort(key=_natural_sort_key)
            if not files:
                raise ValueError(f"No image files found in folder: {path}")
            self._image_paths = files
            self.frame_count = len(files)
            self.source_fps = 15.0
            return

        if path.suffix.lower() in IMAGE_EXTENSIONS:
            self.mode = "image"
            self._image_paths = [path]
            self.frame_count = 1
            self.source_fps = 15.0
            return

        self.mode = "video"
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.source_fps = fps if fps and fps > 1.0 else 30.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._cap = cap

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read next frame, optionally normalized to target_size."""
        frame: Optional[np.ndarray] = None

        if self.mode in ("camera", "stream", "video"):
            assert self._cap is not None
            ok, frame = self._cap.read()
            if not ok and self.mode in ("camera", "stream"):
                # Tolerate brief USB/Wi-Fi dropped frames on live cameras
                for _ in range(5):
                    time.sleep(0.02)
                    ok, frame = self._cap.read()
                    if ok and frame is not None:
                        break
            elif not ok and self.mode == "video" and self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            if not ok or frame is None:
                return False, None
        else:
            if self._image_index >= len(self._image_paths):
                if self.loop and self._image_paths:
                    self._image_index = 0
                else:
                    return False, None
            img_path = self._image_paths[self._image_index]
            self._image_index += 1
            frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if frame is None:
                return False, None

        if self.target_size is not None:
            frame = resize_aspect_fit(frame, self.target_size[0], self.target_size[1])
        return True, frame

    @property
    def current_name(self) -> str:
        if self._image_paths and 0 < self._image_index <= len(self._image_paths):
            return self._image_paths[self._image_index - 1].name
        return str(self.raw_source)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


class FramePreprocessor:
    """Classical preprocessing tools for noise removal, illumination handling, and thresholding."""

    def __init__(self, config: Optional[VideoConfig] = None) -> None:
        self.config = config or VideoConfig()
        self._clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=self.config.clahe_grid_size,
        )

    @staticmethod
    def to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def denoise(gray: np.ndarray, method: str = "gaussian", ksize: int = 5) -> np.ndarray:
        if method == "none":
            return gray
        k = ksize if ksize % 2 == 1 else ksize + 1
        if method == "gaussian":
            return cv2.GaussianBlur(gray, (k, k), 0)
        if method == "median":
            return cv2.medianBlur(gray, k)
        if method == "bilateral":
            return cv2.bilateralFilter(gray, d=k, sigmaColor=50, sigmaSpace=50)
        raise ValueError(f"Unsupported denoise method: {method}")

    @staticmethod
    def background_normalization(gray: np.ndarray, kernel_scale: float = 0.12) -> np.ndarray:
        """Divide image by smoothed illumination estimate to suppress shadows and gradients."""
        h, w = gray.shape[:2]
        k = max(21, int(min(h, w) * kernel_scale) | 1)
        bg = cv2.GaussianBlur(gray, (k, k), 0)
        bg = np.maximum(bg, 1)
        norm = cv2.divide(gray, bg, scale=255.0)
        return np.clip(norm, 0, 255).astype(np.uint8)

    def enhance_gray(self, gray: np.ndarray) -> np.ndarray:
        """Apply configured denoising, background normalization, and CLAHE."""
        out = self.denoise(gray, self.config.denoise_method, ksize=3)
        if self.config.use_bg_normalization:
            out = self.background_normalization(out)
        if self.config.use_clahe:
            out = self._clahe.apply(out)
        return out

    @staticmethod
    def binarize(
        gray: np.ndarray,
        method: str = "adaptive",
        invert: bool = True,
        block_size: Optional[int] = None,
        c_val: int = 11,
    ) -> np.ndarray:
        """Threshold grayscale image into foreground (255 if invert=True) vs background (0)."""
        h, w = gray.shape[:2]
        if block_size is None:
            block_size = max(15, (min(h, w) // 16) | 1)
        elif block_size % 2 == 0:
            block_size += 1

        if method == "otsu":
            flag = (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY) | cv2.THRESH_OTSU
            _, binary = cv2.threshold(gray, 0, 255, flag)
            return binary

        if method == "adaptive":
            flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
            return cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                flag,
                block_size,
                c_val,
            )

        if method == "adaptive_mean":
            flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
            return cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_MEAN_C,
                flag,
                block_size,
                c_val,
            )

        raise ValueError(f"Unsupported thresholding method: {method}")


def measure_blur_laplacian(gray: np.ndarray) -> float:
    """Return raw variance of Laplacian (higher means sharper edges)."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def measure_normalized_sharpness(gray: np.ndarray) -> float:
    """Contrast-normalized sharpness metric robust to global brightness changes."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    stretched = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return measure_blur_laplacian(stretched)


def compute_psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two uint8 images."""
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 100.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def add_gaussian_noise(
    img: np.ndarray,
    sigma: float = 15.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Add zero-mean Gaussian noise to an image."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=img.shape)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255)
    return noisy.astype(np.uint8)


def add_salt_pepper_noise(
    img: np.ndarray,
    amount: float = 0.02,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Add salt-and-pepper impulse noise to an image."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < amount * 0.5] = 0
    out[mask > 1.0 - amount * 0.5] = 255
    return out


def add_motion_blur(
    img: np.ndarray,
    kernel_size: int = 15,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Apply directional linear motion blur to simulate camera/paper shake."""
    if kernel_size <= 1:
        return img.copy()
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    center = (k / 2.0 - 0.5, k / 2.0 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(kernel.sum())
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def add_uneven_lighting(
    img: np.ndarray,
    min_gain: float = 0.35,
    max_gain: float = 1.15,
    angle_deg: float = 35.0,
) -> np.ndarray:
    """Apply smooth directional illumination gradient / shadow."""
    h, w = img.shape[:2]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)
    theta = math.radians(angle_deg)
    proj = xv * math.cos(theta) + yv * math.sin(theta)
    proj_norm = (proj - proj.min()) / max(1e-6, float(proj.max() - proj.min()))
    gain = min_gain + (max_gain - min_gain) * proj_norm
    if img.ndim == 3:
        gain = gain[:, :, None]
    lit = np.clip(img.astype(np.float32) * gain, 0, 255)
    return lit.astype(np.uint8)


class StageTimer:
    """Tracks per-stage execution durations in milliseconds."""

    def __init__(self) -> None:
        self.timings_ms: Dict[str, float] = {}

    @contextmanager
    def measure(self, stage_name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.timings_ms[stage_name] = (time.perf_counter() - t0) * 1000.0

    def reset(self) -> None:
        self.timings_ms.clear()


class FPSCounter:
    """Maintains rolling instantaneous and median FPS over recent frames."""

    def __init__(self, window_size: int = 60) -> None:
        self._timestamps: Deque[float] = deque(maxlen=window_size)
        self._frame_times: Deque[float] = deque(maxlen=window_size)
        self._last_t: Optional[float] = None

    def tick(self) -> float:
        now = time.perf_counter()
        self._timestamps.append(now)
        if self._last_t is not None:
            dt = now - self._last_t
            if dt > 0:
                self._frame_times.append(dt)
        self._last_t = now
        return self.median_fps

    @property
    def median_fps(self) -> float:
        if not self._frame_times:
            return 0.0
        med_dt = float(np.median(list(self._frame_times)))
        return 1.0 / med_dt if med_dt > 1e-6 else 0.0

    @property
    def instant_fps(self) -> float:
        if not self._frame_times:
            return 0.0
        dt = self._frame_times[-1]
        return 1.0 / dt if dt > 1e-6 else 0.0
