"""Command-line entry point: python -m ar_wordsearch --source 0 --words words.txt"""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .app import run_app
from .config import PipelineConfig


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m ar_wordsearch",
        description="Real-Time Classical Computer Vision AR Word Search Solver",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0), stream URL (http/rtsp), video file, image file, or image folder.",
    )
    parser.add_argument(
        "--words",
        default=None,
        help="Path to text file containing target words (one per line).",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe and print available local camera indices and exit.",
    )
    parser.add_argument(
        "--lang",
        choices=["en", "ar"],
        default="en",
        help="Grid language: 'en' (English A-Z) or 'ar' (B1 Arabic isolated 28 letters, UTF-8 words).",
    )
    parser.add_argument(
        "--mode",
        choices=["classic", "freepath"],
        default="classic",
        help="Search mode: 'classic' (8 straight directions) or 'freepath' (B2 Wasla-style Trie paths; press 'n' to cycle).",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        help="Mirror input frame horizontally (for mirrored webcams).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug visualization overlay (toggleable with 'd' key).",
    )
    parser.add_argument(
        "--denoise",
        choices=["none", "gaussian", "median", "bilateral"],
        default="gaussian",
        help="Denoising filter option.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to save annotated output video (.mp4).",
    )
    parser.add_argument(
        "--save-dir",
        default="snapshots",
        help="Directory for saving snapshots ('s' key).",
    )
    parser.add_argument(
        "--independent",
        action="store_true",
        help="Treat image folder files as independent snapshots instead of video sequence.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run headlessly without opening GUI display window.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit on number of frames processed.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.list_cameras:
        from .video import list_available_cameras

        cams = list_available_cameras()
        if cams:
            print(f"Available camera indices: {cams}")
        else:
            print("No local cameras detected (you can also use a phone IP stream URL like http://IP:PORT/video).")
        return 0

    if not args.words:
        print("Error: --words is required unless --list-cameras is specified.", file=sys.stderr)
        return 2

    config = PipelineConfig(
        language=args.lang,
        search_mode=args.mode,
        mirror=args.mirror,
        debug=args.debug,
    )
    config.video.denoise_method = args.denoise

    snapshots = run_app(
        source=args.source,
        words_path=args.words,
        config=config,
        display=not args.no_display,
        output_video=args.output,
        save_dir=args.save_dir,
        independent_frames=args.independent,
        max_frames=args.max_frames,
    )

    if snapshots:
        last = snapshots[-1]
        found_cnt = sum(1 for m in last.word_matches if m.found)
        print(
            f"Processed {len(snapshots)} frame(s) | Final state: {last.state.value} | "
            f"Words found: {found_cnt}/{len(last.word_matches)} | "
            f"Full detection ratio: {last.full_detection_ratio * 100:.1f}%"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
