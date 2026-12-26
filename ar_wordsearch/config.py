"""Configuration dataclasses for the AR Word Search Solver pipeline."""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class VideoConfig:
    """Video capture and preprocessing configuration (T1)."""

    target_width: int = 1280
    target_height: int = 720
    downscale_width: int = 640
    denoise_method: str = "gaussian"  # none | gaussian | median | bilateral
    threshold_method: str = "adaptive"  # adaptive | otsu
    use_clahe: bool = True
    use_bg_normalization: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    blur_laplacian_threshold: float = 180.0


@dataclass
class GridConfig:
    """Grid detection and perspective warp configuration (T2)."""

    min_grid_size: int = 8
    max_grid_size: int = 16
    warp_cell_size: int = 48
    min_area_ratio: float = 0.03
    max_area_ratio: float = 0.96
    subpix_win: Tuple[int, int] = (11, 11)
    min_candidate_score: float = 0.55


@dataclass
class OCRConfig:
    """Letter recognition and tolerant search configuration (T3)."""

    canvas_size: int = 36
    template_size: int = 32
    inner_box_size: int = 24
    top_k: int = 3
    tolerant_max_subs: int = 2
    low_conf_threshold: float = 0.72
    min_accept_conf: float = 0.46
    max_margin_for_sub: float = 0.16


@dataclass
class TrackerConfig:
    """Tracking and state machine configuration (T4)."""

    max_lk_points: int = 120
    lk_win_size: Tuple[int, int] = (21, 21)
    lk_max_level: int = 3
    ransac_reproj_thresh: float = 4.0
    max_reproj_error: float = 5.0
    min_inliers: int = 12
    min_inlier_ratio: float = 0.30
    lock_stable_frames: int = 2
    lock_corner_tol_px: float = 8.0
    read_vote_frames: int = 3
    lost_grace_frames: int = 3
    pose_ema_alpha: float = 0.65
    orb_refresh_interval: int = 12
    sheet_change_check_interval: int = 25
    sheet_change_corr_thresh: float = 0.42
    occlusion_corr_thresh: float = 0.45
    occlusion_diff_thresh: float = 0.22


@dataclass
class ARConfig:
    """AR overlay rendering and HUD configuration (T5)."""

    line_alpha: float = 0.44
    line_thickness_ratio: float = 0.56
    hud_height: int = 92
    pose_ema_alpha: float = 0.65
    palette_bgr: Tuple[Tuple[int, int, int], ...] = (
        (60, 120, 255),   # Orange-Red
        (255, 140, 50),   # Blue
        (70, 200, 90),    # Green
        (220, 90, 210),   # Magenta
        (40, 210, 230),   # Yellow-Gold
        (190, 190, 40),   # Cyan-Teal
        (110, 80, 235),   # Coral
        (255, 180, 110),  # Sky Blue
        (130, 230, 170),  # Mint
        (180, 120, 255),  # Rose
    )


@dataclass
class PipelineConfig:
    """Full pipeline configuration."""

    video: VideoConfig = field(default_factory=VideoConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    ar: ARConfig = field(default_factory=ARConfig)
    language: str = "en"        # en | ar (B1)
    search_mode: str = "classic"  # classic | freepath (B2)
    mirror: bool = False
    debug: bool = False
