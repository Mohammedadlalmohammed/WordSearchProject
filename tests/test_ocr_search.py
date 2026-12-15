"""Unit tests for T3: Template Matching OCR, secondary features, 4-orientation, and Word Search."""

from __future__ import annotations

from pathlib import Path
import string

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.grid import GridDetector
from ar_wordsearch.ocr import LetterReader
from ar_wordsearch.search import CellPrediction, WordSearchEngine, load_words
from experiments.generate_fixtures import PDF_REF_GRID, PDF_REF_WORDS, render_sheet_image


def _pred_grid_from_strings(rows: list[str], conf: float = 0.95) -> list[list[CellPrediction]]:
    return [
        [
            CellPrediction(row=r, col=c, char=ch, confidence=conf, candidates=[(ch, conf)])
            for c, ch in enumerate(row_s)
        ]
        for r, row_s in enumerate(rows)
    ]


def test_letter_reader_multi_font_and_top3() -> None:
    reader = LetterReader()
    assert len(reader.font_names) >= 4

    # Render A-Z with Arial and Times New Roman and verify high accuracy + top-3 returned
    for font_path in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\timesbd.ttf"):
        font = ImageFont.truetype(font_path, 40)
        correct = 0
        for ch in string.ascii_uppercase:
            img = Image.new("L", (56, 56), 0)
            draw = ImageDraw.Draw(img)
            bb = draw.textbbox((0, 0), ch, font=font)
            x = (56 - (bb[2] - bb[0])) // 2 - bb[0]
            y = (56 - (bb[3] - bb[1])) // 2 - bb[1]
            draw.text((x, y), ch, fill=255, font=font)
            arr = np.array(img, dtype=np.uint8)
            pred = reader.read_cell_patch(arr)
            assert len(pred.candidates) == 3
            if pred.char == ch:
                correct += 1
        assert correct >= 24  # >= 92%+ even on tricky serif/sans glyphs


def test_secondary_features_separate_confusable_letters() -> None:
    reader = LetterReader()
    font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 44)
    feats = {}
    for ch in ("O", "Q", "D", "I", "L", "U", "V", "B"):
        img = Image.new("L", (64, 64), 0)
        draw = ImageDraw.Draw(img)
        bb = draw.textbbox((0, 0), ch, font=font)
        x = (64 - (bb[2] - bb[0])) // 2 - bb[0]
        y = (64 - (bb[3] - bb[1])) // 2 - bb[1]
        draw.text((x, y), ch, fill=255, font=font)
        feats[ch] = reader.read_cell_patch(np.array(img, dtype=np.uint8))

    assert feats["O"].holes == 1
    assert feats["D"].holes == 1
    assert feats["B"].holes == 2
    assert feats["I"].holes == 0
    assert feats["I"].aspect_ratio < 0.45
    assert feats["L"].aspect_ratio > 0.50
    for ch in ("O", "Q", "D", "I", "L", "U", "V", "B"):
        assert feats[ch].char == ch


def test_four_orientation_resolution_on_ambiguous_180_letters() -> None:
    # Grid containing words plus 180-symmetric letters (N, S, Z, H, O, X)
    grid = [
        "HNSZXOHNSZ",
        "ONOXSHZNXO",
        "ZSHCAMERAQ",
        "XONHZSNOXH",
        "NSZOHXNSZO",
        "HXONZSHXON",
        "SZHPIXELOX",
        "OXNZSHOXNZ",
        "NHZSXONHZS",
        "ZXOHNSZXOH",
    ]
    words = ["CAMERA", "PIXEL"]
    sheet, _ = render_sheet_image(grid, words, cell_px=52)
    det = GridDetector().detect(sheet)
    assert det.found

    reader = LetterReader()
    engine = WordSearchEngine()
    # Test all 4 physical rotations of the warped grid
    for rot_k, cv_rot in [
        (0, None),
        (1, cv2.ROTATE_90_CLOCKWISE),
        (2, cv2.ROTATE_180),
        (3, cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]:
        warped = det.warped_gray if cv_rot is None else cv2.rotate(det.warped_gray, cv_rot)
        preds, matches, picked_rot = reader.read_best_orientation(
            warped, det.rows, det.cols, words, engine
        )
        assert all(m.found for m in matches)
        # Verify returned word cell coords actually spell CAMERA / PIXEL in canonical preds
        for m in matches:
            spelled = "".join(preds[r][c].char for r, c in m.cells)
            assert spelled == m.word


def test_word_search_8dirs_palindrome_repeated_intersecting_tolerant(tmp_path: Path) -> None:
    wfile = tmp_path / "words.txt"
    wfile.write_text("LEVEL\nCAT\nDOG\nMISSING\n#comment\n", encoding="utf-8")
    loaded = load_words(wfile)
    assert loaded == ["LEVEL", "CAT", "DOG", "MISSING"]

    # Grid with:
    # - Palindrome LEVEL (row 0 cols 0..4) -> should have 1 occurrence, not 2 reverse mirrors
    # - Repeated CAT (col 1 down at (1,1)(2,1)(3,1) and diagonal NW from (4,4))
    # - Intersecting DOG sharing 'A'/'O' etc.
    rows = [
        "LEVELX",
        "XCXXXX",
        "XAXTXX",
        "XTXXAX",
        "XDXXCX",
        "XXOXXX",
    ]
    # Wait: place DOG cleanly diagonal up-right from (5,2)=D? Check: (5,2)=O -> put D at (4,1), O at (5,2)? Let's use explicit clean 6x6:
    rows = [
        "LEVELX",
        "XCDXXX",
        "XAOXXX",
        "XTXGXX",
        "XXXXCX",
        "XXTAXX",
    ]
    # Check:
    # LEVEL: (0,0)-(0,4) E (palindrome)
    # CAT #1: (1,1)=C, (2,1)=A, (3,1)=T (vertical S)
    # CAT #2: (4,4)=C, (5,3)=A, (5,2)=T? Wait (4,4)=C, (5,3)=A... let's make CAT #2 diagonal SW or W at row 5 cols 4..2:
    rows = [
        "LEVELX",
        "XCDXXX",
        "XAOXXX",
        "XTXGXX",
        "XXXXXX",
        "XXTACO",
    ]
    # Row 5: (5,4)=C, (5,3)=A, (5,2)=T -> CAT W!
    # DOG: (1,2)=D, (2,2)=O, (3,3)=G? No, straight line: (1,2)=D, (2,2)=O, (3,2)=G ->
    rows[3] = "XTGXXX"
    grid = _pred_grid_from_strings(rows, conf=0.95)
    engine = WordSearchEngine()
    res = engine.search_all(grid, loaded, allow_tolerant=False)
    by_w = {m.word: m for m in res}

    assert by_w["LEVEL"].found and len(by_w["LEVEL"].all_occurrences) == 1
    assert by_w["CAT"].found and len(by_w["CAT"].all_occurrences) == 2
    assert by_w["DOG"].found
    assert not by_w["MISSING"].found

    # Tolerant search test: corrupt 'C' in DOG->X? No, corrupt 'O' in DOG at (2,2) to 'Q' with low conf
    # while 'O' is candidate #2 -> DOG becomes FOUND_UNCERTAIN; MISSING stays NOT_FOUND!
    rows_tol = [
        "LEVELX",
        "XCDXXX",
        "XAQXXX",
        "XTGXXX",
        "XXXXXX",
        "XXTACO",
    ]
    grid_tol = _pred_grid_from_strings(rows_tol, conf=0.95)
    grid_tol[2][2] = CellPrediction(
        row=2, col=2, char="Q", confidence=0.64, candidates=[("Q", 0.64), ("O", 0.61), ("D", 0.50)]
    )
    res_tol = engine.search_all(grid_tol, ["DOG", "MISSING", "ZZZZZ"], allow_tolerant=True)
    by_t = {m.word: m for m in res_tol}
    assert by_t["DOG"].status == "FOUND_UNCERTAIN"
    assert by_t["DOG"].uncertain
    assert by_t["MISSING"].status == "NOT_FOUND"
    assert by_t["ZZZZZ"].status == "NOT_FOUND"
