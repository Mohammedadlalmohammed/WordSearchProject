"""Optional T6: Core Computer Vision algorithms implemented from scratch in pure NumPy.

Standalone from ``ar_wordsearch``; none of the algorithm modules call OpenCV.
"""

from .homography import (
    compute_homography_dlt,
    compute_homography_ransac,
    normalize_points,
)
from .morphology import (
    closing,
    connected_components_labeling,
    dilate,
    erode,
    opening,
)
from .template_matching import match_template_ncc, match_template_ssd
from .warping import warp_perspective_bilinear

__all__ = [
    "normalize_points",
    "compute_homography_dlt",
    "compute_homography_ransac",
    "warp_perspective_bilinear",
    "match_template_ncc",
    "match_template_ssd",
    "erode",
    "dilate",
    "opening",
    "closing",
    "connected_components_labeling",
]
