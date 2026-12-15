"""Unit tests for T1: VideoSource, preprocessing, synthetic noise/blur, PSNR, and timing."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
import pytest

from ar_wordsearch.video import (
    FPSCounter,
    FramePreprocessor,
    StageTimer,
    VideoSource,
    add_gaussian_noise,
    add_motion_blur,
    add_salt_pepper_noise,
    add_uneven_lighting,
    compute_psnr,
    downscale_for_detection,
    measure_normalized_sharpness,
    resize_aspect_fit,
)


def test_video_source_image_and_folder_and_video(tmp_path: Path) -> None:
    # 1. Single image
    img = np.full((600, 800, 3), 128, dtype=np.uint8)
    img_path = tmp_path / "single.png"
    cv2.imwrite(str(img_path), img)
    with VideoSource(img_path, target_size=(1280, 720)) as vs:
        assert vs.mode == "image"
        ok, frame = vs.read()
        assert ok and frame is not None
        assert frame.shape == (720, 1280, 3)
        ok2, _ = vs.read()
        assert not ok2

    # 2. Image folder (natural sorting: frame2 before frame10)
    folder = tmp_path / "frames"
    folder.mkdir()
    for idx, val in [(10, 200), (2, 100), (1, 50)]:
        arr = np.full((720, 1280, 3), val, dtype=np.uint8)
        cv2.imwrite(str(folder / f"frame{idx}.png"), arr)

    with VideoSource(folder, target_size=(1280, 720)) as vs:
        assert vs.mode == "folder"
        means = []
        while True:
            ok, f = vs.read()
            if not ok:
                break
            means.append(int(f[0, 0, 0]))
        assert means == [50, 100, 200]

    # 3. Video file
    vid_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
    for k in range(5):
        writer.write(np.full((360, 640, 3), 30 * (k + 1), dtype=np.uint8))
    writer.release()

    with VideoSource(vid_path, target_size=(1280, 720)) as vs:
        assert vs.mode == "video"
        count = 0
        while True:
            ok, f = vs.read()
            if not ok:
                break
            assert f.shape == (720, 1280, 3)
            count += 1
        assert count == 5


def test_video_source_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        VideoSource(tmp_path / "missing.mp4")


def test_downscale_and_aspect_fit() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    small, scale = downscale_for_detection(frame, target_width=640)
    assert small.shape == (360, 640, 3)
    assert pytest.approx(scale, rel=1e-3) == 0.5

    portrait = np.full((800, 400, 3), 200, dtype=np.uint8)
    fit = resize_aspect_fit(portrait, 1280, 720)
    assert fit.shape == (720, 1280, 3)
    # Left/right padded bars are black, center has content
    assert fit[360, 0, 0] == 0
    assert fit[360, 640, 0] == 200


def test_preprocessing_denoise_lighting_blur_psnr() -> None:
    clean = np.full((240, 240), 235, dtype=np.uint8)
    cv2.putText(clean, "Q", (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 4.5, 20, 8, cv2.LINE_AA)

    noisy = add_gaussian_noise(clean, sigma=22.0, seed=0)
    assert compute_psnr(clean, noisy) < 28.0

    for method in ("gaussian", "median", "bilateral"):
        den = FramePreprocessor.denoise(noisy, method=method, ksize=5)
        assert compute_psnr(clean, den) > compute_psnr(clean, noisy)

    sp_noisy = add_salt_pepper_noise(clean, amount=0.05, seed=1)
    den_med = FramePreprocessor.denoise(sp_noisy, method="median", ksize=3)
    assert compute_psnr(clean, den_med) > compute_psnr(clean, sp_noisy) + 5.0

    # Uneven lighting: background normalization + adaptive outperforms raw Otsu
    lit = add_uneven_lighting(clean, min_gain=0.25, max_gain=1.15, angle_deg=0.0)
    otsu = FramePreprocessor.binarize(lit, method="otsu", invert=True)
    norm = FramePreprocessor.background_normalization(lit)
    adap = FramePreprocessor.binarize(norm, method="adaptive", invert=True)
    # Clean letter is inside central box [40:200, 40:200], outer background should stay mostly 0
    assert (adap[:30, :] > 0).mean() < 0.05
    assert (otsu[:, :40] > 0).mean() > 0.5  # Otsu turns dark shadow region black/foreground

    # Motion blur sharply lowers normalized sharpness
    blurred = add_motion_blur(clean, kernel_size=15, angle_deg=15.0)
    assert measure_normalized_sharpness(blurred) < 0.4 * measure_normalized_sharpness(clean)


def test_stage_timer_and_fps_counter() -> None:
    timer = StageTimer()
    with timer.measure("work"):
        time.sleep(0.01)
    assert timer.timings_ms["work"] >= 5.0

    fps = FPSCounter(window_size=10)
    for _ in range(4):
        time.sleep(0.01)
        fps.tick()
    assert 10.0 <= fps.median_fps <= 250.0
