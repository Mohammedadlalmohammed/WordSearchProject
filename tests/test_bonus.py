"""Unit and integration tests for Bonus Tasks B1 (Arabic) and B2 (Free-Path Wasla Style)."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.__main__ import main as cli_main
from ar_wordsearch.ar import ARRenderer
from ar_wordsearch.config import GridConfig, PipelineConfig
from ar_wordsearch.grid import GridDetector
from ar_wordsearch.ocr_arabic import (
    ARABIC_DOT_SIGNATURES,
    ARABIC_LETTERS,
    ArabicLetterReader,
    separate_body_and_dots,
)
from ar_wordsearch.search import CellPrediction, WordSearchEngine, load_words
from ar_wordsearch.tracker import FrameStateSnapshot, TrackingState
from experiments.generate_fixtures import (
    ARABIC_REF_WORDS,
    FREEPATH_REF_GRID,
    _verify_and_build_arabic_ref_grid,
    build_synthetic_grid,
    render_arabic_sheet_image,
)


def _pred_grid(rows: list[str], conf: float = 0.95) -> list[list[CellPrediction]]:
    return [
        [
            CellPrediction(row=r, col=c, char=ch, confidence=conf, candidates=[(ch, conf)])
            for c, ch in enumerate(row_s)
        ]
        for r, row_s in enumerate(rows)
    ]


def test_b1_arabic_body_dots_separation_and_28_letter_accuracy() -> None:
    font = ImageFont.truetype(r"C:\Windows\Fonts\tahoma.ttf", 48)
    reader = ArabicLetterReader()
    correct = 0
    for ch in ARABIC_LETTERS:
        img = Image.new("L", (80, 80), 0)
        draw = ImageDraw.Draw(img)
        draw.text((40, 40), ch, fill=255, font=font, anchor="mm")
        bw = (np.array(img, dtype=np.uint8) > 100).astype(np.uint8) * 255
        sep = separate_body_and_dots(bw)
        assert sep.valid
        exp_cnt, exp_pos = ARABIC_DOT_SIGNATURES[ch]
        assert sep.dot_count == exp_cnt, f"{ch}: got {sep.dot_count} expected {exp_cnt}"
        assert sep.dot_position == exp_pos, f"{ch}: got {sep.dot_position} expected {exp_pos}"
        pred, _ = reader.read_cell_patch(bw)
        if pred.char == ch:
            correct += 1
    assert correct == 28


def test_b1_arabic_utf8_words_and_rtl_sheet_detection(tmp_path: Path) -> None:
    wfile = tmp_path / "words_ar.txt"
    # Include UTF-8 BOM + tashkeel + alef variant to verify robust normalization
    wfile.write_text("\ufeffقَمَر\nأَمَل\nشمس\n#comment\n", encoding="utf-8")
    loaded = load_words(wfile, lang="ar")
    assert loaded == ["قمر", "امل", "شمس"]

    ar_grid = _verify_and_build_arabic_ref_grid()
    sheet, _ = render_arabic_sheet_image(ar_grid, ARABIC_REF_WORDS)
    det = GridDetector(GridConfig(warp_cell_size=64)).detect(sheet)
    assert det.found and (det.rows, det.cols) == (9, 9)

    reader = ArabicLetterReader()
    engine = WordSearchEngine(lang="ar")
    for cv_rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
        warped = det.warped_gray if cv_rot is None else cv2.rotate(det.warped_gray, cv_rot)
        preds, matches, _ = reader.read_best_orientation(
            warped, det.rows, det.cols, ARABIC_REF_WORDS, engine
        )
        found = sum(1 for m in matches if m.found)
        assert found == len(ARABIC_REF_WORDS)
        for m in matches:
            spelled = "".join(preds[r][c].char for r, c in m.cells)
            if not m.uncertain:
                assert spelled == m.word
            else:
                assert len(m.substitutions) >= 1
                sub_map = {pos: new_c for pos, _, new_c in m.substitutions}
                corrected = "".join(
                    sub_map.get((r, c), preds[r][c].char) for r, c in m.cells
                )
                assert corrected == m.word


def test_b2_freepath_trie_multiple_paths_and_no_reuse() -> None:
    engine = WordSearchEngine()
    # PDF Page 8 reference grid: CAMERA bends, PIXEL straight, BAR has multiple paths
    grid = _pred_grid(FREEPATH_REF_GRID)
    matches = engine.search_free_paths(grid, ["CAMERA", "PIXEL", "BARE", "ZZZZZ"], allow_tolerant=False)
    by_w = {m.word: m for m in matches}

    cam = by_w["CAMERA"]
    assert cam.found
    assert cam.direction_name == "FREE"
    assert len(set(cam.cells)) == len(cam.cells)  # No cell reused
    assert "".join(grid[r][c].char for r, c in cam.cells) == "CAMERA"
    assert not by_w["ZZZZZ"].found

    # Construct a grid with 2 distinct paths for "CAT" and ensure cycle_path changes rendered overlay
    dup_grid = _pred_grid(["CAXX", "XTXX", "XXXX", "XXXX"])
    # (0,0)C -> (0,1)A -> (1,1)T  AND? Add another T at (0,2):
    dup_grid = _pred_grid(["CATX", "XTXX", "XXXX", "XXXX"])
    dup_matches = engine.search_free_paths(dup_grid, ["CAT"], allow_tolerant=False)
    assert len(dup_matches[0].all_occurrences) == 2

    # Ensure cells cannot be reused (e.g. "ACA" requires a second 'A', not bouncing C->A->C)
    no_reuse = engine.search_free_paths(_pred_grid(["CAXX", "XXXX", "XXXX", "XXXX"]), ["CAC"], allow_tolerant=False)
    assert not no_reuse[0].found

    # Verify ARRenderer cycles between the 2 paths when cycle_path() ('n' key) is called
    renderer = ARRenderer()
    snap = FrameStateSnapshot(
        state=TrackingState.TRACK,
        frame_index=1,
        has_pose=True,
        grid_corners_frame=np.array([[100, 100], [300, 100], [300, 300], [100, 300]], dtype=np.float32),
        rows=4,
        cols=4,
        cell_size=48,
        word_matches=dup_matches,
        results_version=1,
    )
    blank = np.full((500, 500, 3), 240, dtype=np.uint8)
    img0 = renderer.render(blank, snap, ["CAT"], fps=30.0, stage_ms={})
    renderer.cycle_path()
    img1 = renderer.render(blank, snap, ["CAT"], fps=30.0, stage_ms={})
    assert not np.array_equal(img0, img1)


def test_b2_freepath_16x16_ten_words_within_one_frame() -> None:
    words_10 = [
        "HOMOGRAPHY",
        "PERSPECTIVE",
        "TEMPLATE",
        "CONTOUR",
        "LAPLACIAN",
        "ROTATION",
        "SEARCH",
        "CORNER",
        "OPTICAL",
        "FILTER",
    ]
    rows = build_synthetic_grid(16, 16, words_10, seed=77)
    grid = _pred_grid(rows)
    engine = WordSearchEngine()

    t0 = time.perf_counter()
    res = engine.search_free_paths(grid, words_10, allow_tolerant=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert all(m.found for m in res)
    assert elapsed_ms < 33.3, f"Free-path 16x16 search too slow: {elapsed_ms:.2f}ms"


def test_b1_and_b2_cli_smoke(tmp_path: Path) -> None:
    out_ar = tmp_path / "ar_out.png"
    rc_ar = cli_main(
        [
            "--source",
            "sample_data/sheet_arabic_9x9.png",
            "--words",
            "sample_data/words_ar.txt",
            "--lang",
            "ar",
            "--no-display",
        ]
    )
    assert rc_ar == 0

    rc_fp = cli_main(
        [
            "--source",
            "sample_data/sheet_freepath_9x9.png",
            "--words",
            "sample_data/words_freepath.txt",
            "--mode",
            "freepath",
            "--no-display",
        ]
    )
    assert rc_fp == 0
    _ = out_ar
