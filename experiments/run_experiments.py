"""Comprehensive quantitative experiments & benchmarks for T1-T5.

Generates structured JSON/CSV metrics, PNG charts in ``results/``, and
10 multi-condition test snapshots + annotated outputs in ``snapshots/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import string
import time
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.app import ARWordSearchApp
from ar_wordsearch.config import PipelineConfig
from ar_wordsearch.grid import GridDetector, order_corners_clockwise
from ar_wordsearch.ocr import LETTERS, LetterReader
from ar_wordsearch.search import WordSearchEngine
from ar_wordsearch.video import (
    FramePreprocessor,
    add_gaussian_noise,
    add_motion_blur,
    add_salt_pepper_noise,
    add_uneven_lighting,
    compute_psnr,
    measure_normalized_sharpness,
)
from experiments.generate_fixtures import (
    PDF_REF_GRID,
    PDF_REF_WORDS,
    project_sheet_onto_desk,
    render_sheet_image,
)

RESULTS_DIR = Path("results")
SNAPSHOTS_DIR = Path("snapshots")


def _letter_accuracy_any_rot(
    preds: List[List[Any]],
    gt_grid: List[str],
) -> float:
    """Compute best cell accuracy across the 4 90-degree rotations (handles rotated test shots)."""
    rows = len(gt_grid)
    cols = len(gt_grid[0])
    if len(preds) != rows or len(preds[0]) != cols:
        return 0.0
    pred_arr = np.array([[c.char for c in row] for row in preds])
    gt_arr = np.array([list(r) for r in gt_grid])
    best = 0.0
    for k in range(4):
        rot_gt = np.rot90(gt_arr, k=-k)
        if rot_gt.shape == pred_arr.shape:
            acc = float((pred_arr == rot_gt).mean())
            if acc > best:
                best = acc
    return best


def run_t1_denoise_and_threshold_experiments(
    reader: LetterReader,
    engine: WordSearchEngine,
) -> Dict[str, Any]:
    """T1: Compare Gaussian vs Median vs Bilateral (PSNR, runtime, OCR acc) and Otsu vs Adaptive."""
    sheet, bb = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
    scene, _ = project_sheet_onto_desk(sheet, bb, angle_deg=8.0, tilt_x=10.0, scale=0.70)
    det_clean = GridDetector().detect(scene)
    assert det_clean.found and det_clean.warped_gray is not None
    clean_warp = det_clean.warped_gray

    # 1. Denoise comparison under Gaussian noise (sigma=20) and Salt & Pepper noise (amount=0.03)
    denoise_results: List[Dict[str, Any]] = []
    for noise_name, noisy_img in [
        ("gaussian_sigma20", add_gaussian_noise(clean_warp, sigma=20.0, seed=42)),
        ("salt_pepper_3pct", add_salt_pepper_noise(clean_warp, amount=0.03, seed=42)),
    ]:
        for method in ("none", "gaussian", "median", "bilateral"):
            t0 = time.perf_counter()
            for _ in range(10):
                filtered = FramePreprocessor.denoise(noisy_img, method=method, ksize=5)
            runtime_ms = (time.perf_counter() - t0) * 100.0  # per frame ms
            psnr = compute_psnr(clean_warp, filtered)
            preds = reader.read_grid(filtered, 12, 12)
            acc = _letter_accuracy_any_rot(preds, PDF_REF_GRID)
            words_found = sum(m.found for m in engine.search_all(preds, PDF_REF_WORDS))
            denoise_results.append(
                {
                    "noise": noise_name,
                    "filter": method,
                    "psnr_db": round(psnr, 2),
                    "runtime_ms": round(runtime_ms, 2),
                    "letter_acc": round(acc, 4),
                    "words_found": words_found,
                }
            )

    # 2. Otsu vs Adaptive vs BG-Normalized Adaptive under uneven lighting
    lit_warp = add_uneven_lighting(clean_warp, min_gain=0.22, max_gain=1.15, angle_deg=30.0)
    thresh_results: List[Dict[str, Any]] = []
    for label, prep_img, thr_method in [
        ("otsu_raw", lit_warp, "otsu"),
        ("adaptive_raw", lit_warp, "adaptive"),
        ("bg_norm_adaptive", FramePreprocessor.background_normalization(lit_warp), "adaptive"),
    ]:
        t0 = time.perf_counter()
        bin_img = FramePreprocessor.binarize(prep_img, method=thr_method, invert=True, block_size=29, c_val=11)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Read individual cell patches from binary map
        ch = bin_img.shape[0] // 12
        cw = bin_img.shape[1] // 12
        preds = [
            [
                reader.read_cell_patch(bin_img[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw], r, c)
                for c in range(12)
            ]
            for r in range(12)
        ]
        acc = _letter_accuracy_any_rot(preds, PDF_REF_GRID)
        words_found = sum(m.found for m in engine.search_all(preds, PDF_REF_WORDS))
        thresh_results.append(
            {
                "method": label,
                "runtime_ms": round(dt_ms, 2),
                "letter_acc": round(acc, 4),
                "words_found": words_found,
            }
        )

    # 3. Synthetic Motion Blur sweep
    blur_results: List[Dict[str, Any]] = []
    for ksize in (1, 5, 9, 13, 17, 21):
        blurred = add_motion_blur(clean_warp, kernel_size=ksize, angle_deg=15.0)
        sharpness = measure_normalized_sharpness(blurred)
        preds = reader.read_grid(blurred, 12, 12)
        acc = _letter_accuracy_any_rot(preds, PDF_REF_GRID)
        words_found = sum(m.found for m in engine.search_all(preds, PDF_REF_WORDS))
        blur_results.append(
            {
                "kernel_size": ksize,
                "sharpness_score": round(sharpness, 2),
                "letter_acc": round(acc, 4),
                "words_found": words_found,
            }
        )

    return {
        "denoise": denoise_results,
        "thresholding": thresh_results,
        "motion_blur": blur_results,
    }


def run_t1_t2_snapshots_experiment() -> List[Dict[str, Any]]:
    """Generate 10 diverse snapshots (angles, scales, lighting, blur, occlusion) and evaluate."""
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    sheet, bb = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)

    specs = [
        ("snap_01_upright", 0.0, 0.0, 0.0, 0.70, "clean"),
        ("snap_02_rot45", 45.0, 12.0, -10.0, 0.65, "clean"),
        ("snap_03_rot90", 90.0, 0.0, 0.0, 0.65, "clean"),
        ("snap_04_rot180", 180.0, 15.0, 18.0, 0.65, "clean"),
        ("snap_05_rot270", 270.0, -15.0, 12.0, 0.60, "clean"),
        ("snap_06_far_small", -12.0, 8.0, -6.0, 0.42, "clean"),
        ("snap_07_near_large", 8.0, -10.0, 8.0, 0.88, "clean"),
        ("snap_08_steep_tilt", 15.0, 32.0, 22.0, 0.65, "clean"),
        ("snap_09_uneven_shadow", 20.0, 16.0, -12.0, 0.65, "uneven_light"),
        ("snap_10_noisy", -25.0, 10.0, 14.0, 0.65, "noise"),
    ]

    cfg = PipelineConfig()
    cfg.tracker.lock_stable_frames = 1
    cfg.tracker.read_vote_frames = 1
    results: List[Dict[str, Any]] = []

    for name, ang, tx, ty, sc, fx in specs:
        scene, gt_corners = project_sheet_onto_desk(
            sheet, bb, angle_deg=ang, tilt_x=tx, tilt_y=ty, scale=sc
        )
        if fx == "uneven_light":
            scene = add_uneven_lighting(scene, min_gain=0.28, max_gain=1.15, angle_deg=35.0)
        elif fx == "noise":
            scene = add_gaussian_noise(scene, sigma=14.0, seed=7)

        cv2.imwrite(str(SNAPSHOTS_DIR / f"{name}.png"), scene)

        app = ARWordSearchApp(PDF_REF_WORDS, cfg)
        rendered, snap, timings = app.process_frame(scene, debug=True)
        cv2.imwrite(str(SNAPSHOTS_DIR / f"{name}_ar.png"), rendered)

        acc = _letter_accuracy_any_rot(snap.predictions, PDF_REF_GRID) if snap.predictions else 0.0
        words_found = sum(1 for m in snap.word_matches if m.found)
        corner_err = 999.0
        if snap.corners_frame is not None:
            gt_ord = order_corners_clockwise(gt_corners)
            dists = [np.min(np.linalg.norm(gt_ord - c, axis=1)) for c in snap.corners_frame]
            corner_err = float(np.mean(dists))

        results.append(
            {
                "snapshot": name,
                "angle_deg": ang,
                "tilt": f"({tx},{ty})",
                "scale": sc,
                "condition": fx,
                "grid_found": snap.has_pose,
                "rows": snap.rows,
                "cols": snap.cols,
                "corner_err_px": round(corner_err, 2),
                "letter_acc": round(acc, 4),
                "words_found": words_found,
                "time_ms": round(timings.get("total", 0.0), 2),
            }
        )
    return results


def run_t3_confusion_and_feature_experiment(
    reader: LetterReader,
) -> Dict[str, Any]:
    """T3: Build 26x26 Confusion Matrix across degraded multi-font samples & analyze >=5 errors."""
    test_fonts = [
        ("arial", r"C:\Windows\Fonts\arial.ttf"),
        ("arialbd", r"C:\Windows\Fonts\arialbd.ttf"),
        ("calibri", r"C:\Windows\Fonts\calibri.ttf"),
        ("times", r"C:\Windows\Fonts\times.ttf"),
        ("timesbd", r"C:\Windows\Fonts\timesbd.ttf"),
        ("cour", r"C:\Windows\Fonts\cour.ttf"),
        ("georgia", r"C:\Windows\Fonts\georgia.ttf"),
        ("cambria", r"C:\Windows\Fonts\cambria.ttc"),
    ]
    # Challenging realistic perturbations (downsampled 22px, blurred, noisy, slight rotation)
    # so genuine confusions (O/Q/D, I/L, U/V, B/R, C/G) are exposed for quantitative analysis.
    rng = np.random.default_rng(123)
    cm_baseline = np.zeros((26, 26), dtype=int)
    cm_secondary = np.zeros((26, 26), dtype=int)
    idx_of = {ch: i for i, ch in enumerate(LETTERS)}

    error_examples: List[Dict[str, Any]] = []
    total = 0

    for fname, fpath in test_fonts:
        if not Path(fpath).exists():
            continue
        font = ImageFont.truetype(fpath, 20)
        for ch in LETTERS:
            for trial in range(4):
                img = Image.new("L", (30, 30), 240)
                draw = ImageDraw.Draw(img)
                bb = draw.textbbox((0, 0), ch, font=font)
                w = bb[2] - bb[0]
                h = bb[3] - bb[1]
                x = (30 - w) // 2 - bb[0]
                y = (30 - h) // 2 - bb[1]
                draw.text((x, y), ch, fill=25, font=font)
                arr = np.array(img, dtype=np.uint8)
                # Rotate slightly & add mild blur + noise on trials 1..3
                if trial > 0:
                    ang = float(rng.uniform(-7.0, 7.0))
                    M = cv2.getRotationMatrix2D((15, 15), ang, 1.0)
                    arr = cv2.warpAffine(arr, M, (30, 30), borderValue=240)
                    if trial >= 2:
                        arr = cv2.GaussianBlur(arr, (3, 3), 0.75)
                    arr = add_gaussian_noise(arr, sigma=10.0 * trial, seed=int(rng.integers(10000)))

                _, binary = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
                pred_base = reader.read_cell_patch(binary, use_secondary_features=False)
                pred_sec = reader.read_cell_patch(binary, use_secondary_features=True)

                gt_i = idx_of[ch]
                if pred_base.char in idx_of:
                    cm_baseline[gt_i, idx_of[pred_base.char]] += 1
                if pred_sec.char in idx_of:
                    cm_secondary[gt_i, idx_of[pred_sec.char]] += 1
                total += 1

                if pred_sec.char != ch:
                    error_examples.append(
                        {
                            "gt": ch,
                            "pred": pred_sec.char,
                            "font": fname,
                            "trial": trial,
                            "holes": pred_sec.holes,
                            "aspect_ratio": round(pred_sec.aspect_ratio, 3),
                            "top3": [(c, round(s, 3)) for c, s in pred_sec.candidates],
                        }
                    )

    base_acc = float(np.trace(cm_baseline)) / max(1, total)
    sec_acc = float(np.trace(cm_secondary)) / max(1, total)

    # Find top confused pairs in baseline & secondary
    def _top_confusions(cm: np.ndarray, k: int = 8) -> List[Dict[str, Any]]:
        pairs = []
        for i in range(26):
            for j in range(26):
                if i != j and cm[i, j] > 0:
                    pairs.append({"gt": LETTERS[i], "pred": LETTERS[j], "count": int(cm[i, j])})
        pairs.sort(key=lambda d: d["count"], reverse=True)
        return pairs[:k]

    # Save Confusion Matrix CSV
    cm_csv = RESULTS_DIR / "confusion_matrix.csv"
    with cm_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["GT/Pred"] + LETTERS)
        for i, ch in enumerate(LETTERS):
            writer.writerow([ch] + cm_secondary[i].tolist())

    return {
        "total_samples": total,
        "baseline_accuracy": round(base_acc, 4),
        "secondary_features_accuracy": round(sec_acc, 4),
        "top_confusions_baseline": _top_confusions(cm_baseline),
        "top_confusions_secondary": _top_confusions(cm_secondary),
        "sample_errors": error_examples[:12],
        "cm_secondary": cm_secondary.tolist(),
    }


def run_t4_t5_tracking_and_limits_experiments(
    reader: LetterReader,
    engine: WordSearchEngine,
) -> Dict[str, Any]:
    """T4 & T5: Real-time FPS, <=20% full detection, min cell size, max tilt, occlusion & reproj error."""
    sheet, bb = render_sheet_image(PDF_REF_GRID, PDF_REF_WORDS)
    cfg = PipelineConfig()
    app = ARWordSearchApp(PDF_REF_WORDS, cfg)

    # 1. 120-frame realistic camera trajectory (static -> pan/rotate -> 22% occlusion -> clear)
    fps_list: List[float] = []
    full_det_count = 0
    reproj_errors: List[float] = []
    corner_proj_errors: List[float] = []
    occ_survived_frames = 0
    occ_total_frames = 0

    for i in range(120):
        t = max(0, i - 6)
        angle = 4.0 * np.sin(0.08 * t)
        tx = 10.0 + 8.0 * np.sin(0.05 * t)
        ox = 35.0 * np.sin(0.06 * t)
        oy = 20.0 * np.cos(0.05 * t)
        scene, gt_corners = project_sheet_onto_desk(
            sheet, bb, angle_deg=float(angle), tilt_x=float(tx), scale=0.65, offset_xy=(float(ox), float(oy))
        )
        # Apply ~20% hand occlusion on frames 70..95
        is_occ_frame = 70 <= i < 95
        if is_occ_frame:
            x_min, x_max = int(gt_corners[:, 0].min()), int(gt_corners[:, 0].max())
            y_min, y_max = int(gt_corners[:, 1].min()), int(gt_corners[:, 1].max())
            cv2.rectangle(
                scene,
                (x_min + int(0.15 * (x_max - x_min)), y_min + int(0.20 * (y_max - y_min))),
                (x_min + int(0.55 * (x_max - x_min)), y_min + int(0.45 * (y_max - y_min))),
                (135, 165, 210),
                -1,
            )

        _, snap, timings = app.process_frame(scene, debug=False)
        ms = timings.get("total", 1.0)
        if ms > 0:
            fps_list.append(1000.0 / ms)
        if snap.full_detection_ran:
            full_det_count += 1
        if snap.reprojection_error > 0:
            reproj_errors.append(snap.reprojection_error)
        if snap.corners_frame is not None:
            gt_ord = order_corners_clockwise(gt_corners)
            dists = [np.min(np.linalg.norm(gt_ord - c, axis=1)) for c in snap.corners_frame]
            corner_proj_errors.append(float(np.mean(dists)))
        if is_occ_frame:
            occ_total_frames += 1
            if snap.state.value == "TRACK":
                occ_survived_frames += 1

    # 2. Smallest readable cell size (in frame pixels)
    detector = GridDetector()
    cell_size_sweep: List[Dict[str, Any]] = []
    min_accurate_cell_px = None
    for sc in (0.90, 0.70, 0.55, 0.42, 0.34, 0.27, 0.22):
        scene, gt = project_sheet_onto_desk(sheet, bb, scale=sc)
        gt_w = float(np.linalg.norm(gt[1] - gt[0]))
        cell_px = gt_w / 12.0
        det = detector.detect(scene)
        acc = 0.0
        words_found = 0
        if det.found and det.warped_gray is not None:
            preds, matches, _ = reader.read_best_orientation(
                det.warped_gray, det.rows, det.cols, PDF_REF_WORDS, engine
            )
            acc = _letter_accuracy_any_rot(preds, PDF_REF_GRID)
            words_found = sum(1 for m in matches if m.found)
        cell_size_sweep.append(
            {
                "scale": sc,
                "cell_size_px": round(cell_px, 1),
                "grid_found": det.found,
                "dims": f"{det.rows}x{det.cols}",
                "letter_acc": round(acc, 4),
                "words_found": words_found,
            }
        )
        if det.found and acc >= 0.90 and words_found == len(PDF_REF_WORDS):
            min_accurate_cell_px = round(cell_px, 1)

    # 3. Maximum tolerated tilt angle
    tilt_sweep: List[Dict[str, Any]] = []
    max_tilt_deg = 0
    for tilt in (0, 15, 25, 35, 45, 55, 62):
        scene, _ = project_sheet_onto_desk(sheet, bb, angle_deg=10.0, tilt_x=float(tilt), scale=0.68)
        det = detector.detect(scene)
        acc = 0.0
        words_found = 0
        if det.found and det.warped_gray is not None:
            preds, matches, _ = reader.read_best_orientation(
                det.warped_gray, det.rows, det.cols, PDF_REF_WORDS, engine
            )
            acc = _letter_accuracy_any_rot(preds, PDF_REF_GRID)
            words_found = sum(1 for m in matches if m.found)
        tilt_sweep.append(
            {
                "tilt_deg": tilt,
                "grid_found": det.found,
                "dims": f"{det.rows}x{det.cols}",
                "letter_acc": round(acc, 4),
                "words_found": words_found,
            }
        )
        if det.found and acc >= 0.85 and words_found >= len(PDF_REF_WORDS) - 1:
            max_tilt_deg = tilt

    return {
        "trajectory_frames": 120,
        "median_fps": round(float(np.median(fps_list)), 2),
        "mean_fps": round(float(np.mean(fps_list)), 2),
        "full_detection_count": full_det_count,
        "full_detection_ratio": round(full_det_count / 120.0, 4),
        "median_lk_reproj_error_px": round(float(np.median(reproj_errors)) if reproj_errors else 0.0, 3),
        "median_corner_projection_error_px": round(
            float(np.median(corner_proj_errors)) if corner_proj_errors else 0.0, 3
        ),
        "occlusion_survival_rate": round(occ_survived_frames / max(1, occ_total_frames), 3),
        "min_accurate_cell_px": min_accurate_cell_px,
        "max_tolerated_tilt_deg": max_tilt_deg,
        "cell_size_sweep": cell_size_sweep,
        "tilt_sweep": tilt_sweep,
    }


def save_plots(report: Dict[str, Any]) -> None:
    """Save clean visualization charts into results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. T1 Denoising PSNR & Accuracy chart
    den = [d for d in report["t1"]["denoise"] if d["noise"] == "gaussian_sigma20"]
    filters = [d["filter"] for d in den]
    psnrs = [d["psnr_db"] for d in den]
    accs = [d["letter_acc"] * 100 for d in den]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    x = np.arange(len(filters))
    ax1.bar(x - 0.18, psnrs, 0.35, label="PSNR (dB)", color="#3b82f6")
    ax1.set_ylabel("PSNR (dB)", color="#1d4ed8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(filters)
    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, accs, 0.35, label="OCR Accuracy (%)", color="#10b981")
    ax2.set_ylabel("OCR Accuracy (%)", color="#047857")
    ax2.set_ylim(0, 108)
    plt.title("T1 Denoising Filters (Gaussian Noise sigma=20)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "t1_denoise_comparison.png", dpi=150)
    plt.close(fig)

    # 2. T3 Confusion Matrix Heatmap
    cm = np.array(report["t3"]["cm_secondary"])
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(26))
    ax.set_yticks(range(26))
    ax.set_xticklabels(LETTERS, fontsize=7)
    ax.set_yticklabels(LETTERS, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title(
        f"T3 Confusion Matrix (Acc: {report['t3']['secondary_features_accuracy']*100:.1f}% vs Base {report['t3']['baseline_accuracy']*100:.1f}%)"
    )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "t3_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. T4 Tilt & Cell Size Limits
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    cs_sweep = report["t4_t5"]["cell_size_sweep"]
    a1.plot([r["cell_size_px"] for r in cs_sweep], [r["letter_acc"] * 100 for r in cs_sweep], "o-", color="#2563eb")
    a1.set_xlabel("Cell Size (px)")
    a1.set_ylabel("Letter Accuracy (%)")
    a1.set_title("Min Readable Cell Size")
    a1.grid(True, alpha=0.3)

    t_sweep = report["t4_t5"]["tilt_sweep"]
    a2.plot([r["tilt_deg"] for r in t_sweep], [r["letter_acc"] * 100 for r in t_sweep], "s-", color="#dc2626")
    a2.set_xlabel("Tilt Angle (deg)")
    a2.set_ylabel("Letter Accuracy (%)")
    a2.set_title("Max Tolerated Perspective Tilt")
    a2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "t4_limits.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    reader = LetterReader()
    engine = WordSearchEngine()

    print("Running T1 preprocessing & blur experiments...")
    t1_res = run_t1_denoise_and_threshold_experiments(reader, engine)

    print("Running T1/T2 10-snapshot live test suite...")
    snap_res = run_t1_t2_snapshots_experiment()

    print("Running T3 confusion matrix & secondary feature comparison...")
    t3_res = run_t3_confusion_and_feature_experiment(reader)

    print("Running T4/T5 trajectory tracking, occlusion & physical limit experiments...")
    t4_res = run_t4_t5_tracking_and_limits_experiments(reader, engine)

    report = {
        "t1": t1_res,
        "snapshots": snap_res,
        "t3": t3_res,
        "t4_t5": t4_res,
    }

    with (RESULTS_DIR / "experiment_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with (RESULTS_DIR / "snapshots_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(snap_res[0].keys()))
        writer.writeheader()
        writer.writerows(snap_res)

    save_plots(report)
    print(f"Saved metrics, CSVs, and charts to {RESULTS_DIR}/ and {SNAPSHOTS_DIR}/")
    print(
        f"Summary -> Median FPS: {t4_res['median_fps']} | "
        f"Full-Det Ratio: {t4_res['full_detection_ratio']*100:.1f}% | "
        f"Corner Reproj Err: {t4_res['median_corner_projection_error_px']}px | "
        f"Min Cell: {t4_res['min_accurate_cell_px']}px | "
        f"Max Tilt: {t4_res['max_tolerated_tilt_deg']}deg"
    )


if __name__ == "__main__":
    main()
