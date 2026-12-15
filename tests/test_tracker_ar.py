"""Integration tests for T4 & T5: State machine, <=20% full detection, blur gate, occlusion, sheet swap, AR, and CLI."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.__main__ import main as cli_main
from ar_wordsearch.app import ARWordSearchApp
from ar_wordsearch.config import PipelineConfig
from ar_wordsearch.tracker import TrackingState, TrackingStateMachine
from ar_wordsearch.video import add_motion_blur
from experiments.generate_fixtures import (
    PDF_REF_GRID,
    PDF_REF_WORDS,
    build_synthetic_grid,
    project_sheet_onto_desk,
    render_sheet_image,
)


def test_tracking_state_machine_lifecycle_and_low_full_detection_rate() -> None:
    sheet, bb = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
    cfg = PipelineConfig()
    cfg.tracker.lock_stable_frames = 2
    cfg.tracker.read_vote_frames = 3
    sm = TrackingStateMachine(cfg, PDF_REF_WORDS)

    states_seen = []
    # Feed 45 smooth trajectory frames (slight pan/rotation)
    for idx in range(45):
        # Hold steady for first 6 frames during lock+read, then smoothly move
        t = max(0, idx - 6)
        angle = 2.0 + 0.35 * t
        tx = 8.0 + 0.25 * t
        ox = 1.8 * t
        oy = 0.8 * t
        scene, _ = project_sheet_onto_desk(
            sheet, bb, angle_deg=angle, tilt_x=tx, scale=0.65, offset_xy=(ox, oy)
        )
        snap = sm.step(scene)
        states_seen.append(snap.state)

    assert TrackingState.LOCK in states_seen
    assert TrackingState.READ in states_seen
    assert TrackingState.TRACK in states_seen
    final_snap = snap
    assert final_snap.state == TrackingState.TRACK
    assert final_snap.full_detection_ratio <= 0.20
    assert sum(1 for m in final_snap.word_matches if m.found) == len(PDF_REF_WORDS)

    # Now make grid disappear (blank desk) -> must enter LOST and recover to SEARCH
    blank = np.full((720, 1280, 3), 180, dtype=np.uint8)
    post_states = [sm.step(blank).state for _ in range(5)]
    assert TrackingState.LOST in post_states
    assert TrackingState.SEARCH in post_states


def test_motion_blur_gate_delays_read_until_sharp() -> None:
    sheet, bb = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
    cfg = PipelineConfig()
    cfg.tracker.lock_stable_frames = 1
    cfg.tracker.read_vote_frames = 2
    # Explicitly disable single-frame shortcut by setting lock=2 so READ sees blurred frame
    cfg.tracker.lock_stable_frames = 2
    sm = TrackingStateMachine(cfg, PDF_REF_WORDS)

    sharp_scene, _ = project_sheet_onto_desk(sheet, bb, angle_deg=0.0, scale=0.65)
    assert sm.step(sharp_scene).state == TrackingState.LOCK
    assert sm.step(sharp_scene).state == TrackingState.READ

    # Feed heavily motion-blurred frame -> must NOT finish READ
    blurred = add_motion_blur(sharp_scene, kernel_size=19, angle_deg=10.0)
    s_blur = sm.step(blurred)
    assert s_blur.is_blurred
    assert s_blur.state == TrackingState.READ

    # Feed 2 sharp frames -> completes voting and transitions to TRACK
    assert sm.step(sharp_scene).state == TrackingState.READ
    s_done = sm.step(sharp_scene)
    assert s_done.state == TrackingState.TRACK
    assert sum(1 for m in s_done.word_matches if m.found) == len(PDF_REF_WORDS)


def test_partial_occlusion_survives_tracking_and_suppresses_ar_overlay() -> None:
    sheet, bb = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
    cfg = PipelineConfig()
    cfg.tracker.lock_stable_frames = 2
    cfg.tracker.read_vote_frames = 2
    app = ARWordSearchApp(PDF_REF_WORDS, cfg)

    clean_scene, gt_corners = project_sheet_onto_desk(sheet, bb, angle_deg=5.0, scale=0.65)
    for _ in range(4):
        rendered_clean, snap_clean, _ = app.process_frame(clean_scene, debug=False)
    assert snap_clean.state == TrackingState.TRACK

    # Cover ~20% of grid (covering CAMERA on row 3 cols 2..7) with a synthetic skin-colored hand patch
    occ_scene = clean_scene.copy()
    x_min = int(gt_corners[:, 0].min())
    x_max = int(gt_corners[:, 0].max())
    y_min = int(gt_corners[:, 1].min())
    y_max = int(gt_corners[:, 1].max())
    # Patch covering left-center ~22% of grid area
    px0 = x_min + int(0.15 * (x_max - x_min))
    px1 = x_min + int(0.55 * (x_max - x_min))
    py0 = y_min + int(0.20 * (y_max - y_min))
    py1 = y_min + int(0.45 * (y_max - y_min))
    cv2.rectangle(occ_scene, (px0, py0), (px1, py1), (135, 165, 210), -1)

    rendered_occ, snap_occ, _ = app.process_frame(occ_scene, debug=False)
    assert snap_occ.state == TrackingState.TRACK
    assert snap_occ.occluded_mask is not None
    assert 0.08 <= snap_occ.occlusion_ratio <= 0.45

    # Inside occluded hand region, rendered pixel color must match skin patch (AR line stopped!)
    patch_diff = np.abs(
        rendered_occ[py0 + 10 : py1 - 10, px0 + 10 : px1 - 10].astype(np.int16)
        - occ_scene[py0 + 10 : py1 - 10, px0 + 10 : px1 - 10].astype(np.int16)
    ).max()
    assert patch_diff <= 5


def test_sheet_replacement_triggers_reread() -> None:
    sheet1, bb1 = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
    words2 = ["ALPHA", "BRAVO", "DELTA", "GAMMA", "OMEGA"]
    grid2 = build_synthetic_grid(8, 8, words2, seed=21)
    sheet2, bb2 = render_sheet_image(grid2, words2, cell_px=68)

    all_words = PDF_REF_WORDS + words2
    cfg = PipelineConfig()
    cfg.tracker.lock_stable_frames = 2
    cfg.tracker.read_vote_frames = 2
    sm = TrackingStateMachine(cfg, all_words)

    sc1, _ = project_sheet_onto_desk(sheet1, bb1, scale=0.65)
    for _ in range(5):
        s1 = sm.step(sc1)
    assert s1.state == TrackingState.TRACK
    assert {m.word for m in s1.word_matches if m.found} >= set(PDF_REF_WORDS)

    # Swap in sheet 2 at nearly the same location
    sc2, _ = project_sheet_onto_desk(sheet2, bb2, scale=0.65)
    states_after_swap = []
    for _ in range(7):
        s2 = sm.step(sc2)
        states_after_swap.append(s2.state)
    assert TrackingState.SEARCH in states_after_swap
    assert s2.state == TrackingState.TRACK
    assert (s2.rows, s2.cols) == (8, 8)
    assert {m.word for m in s2.word_matches if m.found} >= set(words2)


def test_cli_end_to_end_mirror_and_output_video(tmp_path: Path) -> None:
    sheet, bb = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
    scene, _ = project_sheet_onto_desk(sheet, bb, scale=0.65)
    mirrored_input = cv2.flip(scene, 1)  # Simulate mirrored webcam

    vid_path = tmp_path / "mirrored.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 720))
    for _ in range(8):
        writer.write(mirrored_input)
    writer.release()

    out_vid = tmp_path / "out.mp4"
    rc = cli_main(
        [
            "--source",
            str(vid_path),
            "--words",
            "sample_data/words.txt",
            "--mirror",
            "--debug",
            "--no-display",
            "--output",
            str(out_vid),
        ]
    )
    assert rc == 0
    assert out_vid.exists() and out_vid.stat().st_size > 10000
