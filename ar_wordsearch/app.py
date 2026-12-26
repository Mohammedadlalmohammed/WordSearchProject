

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import numpy as np

from .ar import ARRenderer
from .config import PipelineConfig
from .search import load_words
from .tracker import FrameStateSnapshot, TrackingStateMachine
from .video import FPSCounter, StageTimer, VideoSource


class ARWordSearchApp:
    

    def __init__(
        self,
        words: List[str],
        config: Optional[PipelineConfig] = None,
    ) -> None:
        self.config = deepcopy(config) if config is not None else PipelineConfig()
        self.words = list(words)
        self.tracker = TrackingStateMachine(self.config, self.words)
        self.renderer = ARRenderer(self.config.ar, language=self.config.language)
        self.fps_counter = FPSCounter(window_size=60)
        self.timer = StageTimer()

    def reset(self) -> None:
        self.tracker.reset()
        self.renderer.reset()

    def process_frame(
        self,
        frame_bgr: np.ndarray,

    ) -> tuple[np.ndarray, FrameStateSnapshot, Dict[str, float]]:
        
        self.timer.reset()


        with self.timer.measure("total"):
            if self.config.mirror:
                work_frame = cv2.flip(frame_bgr, 1)
            else:
                work_frame = frame_bgr

            with self.timer.measure("pipeline"):
                snapshot = self.tracker.step(work_frame)

            fps = self.fps_counter.tick()

            with self.timer.measure("render"):
                rendered = self.renderer.render(
                    work_frame,
                    snapshot,
                    self.words,
                    fps=fps,
                    stage_ms=dict(self.timer.timings_ms),

                )

        return rendered, snapshot, dict(self.timer.timings_ms)


def run_app(
    source: Union[int, str, Path],
    words_path: Union[str, Path],
    config: Optional[PipelineConfig] = None,
    display: bool = True,
    output_video: Optional[Union[str, Path]] = None,
    save_dir: Union[str, Path] = "snapshots",
    independent_frames: bool = False,
    max_frames: Optional[int] = None,
) -> List[FrameStateSnapshot]:
    
    cfg = deepcopy(config) if config is not None else PipelineConfig()
    words = load_words(words_path, lang=cfg.language)
    if not words:
        raise ValueError(f"No valid words loaded from {words_path}")
    save_path = Path(save_dir)
    snapshots_history: List[FrameStateSnapshot] = []
    writer: Optional[cv2.VideoWriter] = None

    with VideoSource(
        source=source,
        target_size=(cfg.video.target_width, cfg.video.target_height),
    ) as vs:
        if vs.mode == "image" or (vs.mode == "folder" and independent_frames):
            cfg.tracker.lock_stable_frames = 1
            cfg.tracker.read_vote_frames = 1

        app = ARWordSearchApp(words=words, config=cfg)

        paused = False
        quit_requested = False
        last_raw: Optional[np.ndarray] = None
        last_rendered: Optional[np.ndarray] = None
        last_snapshot: Optional[FrameStateSnapshot] = None
        last_timings: Dict[str, float] = {}
        window_name = "AR Word Search Solver"
        if display:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

        try:
            frame_idx = 0
            while True:
                if not paused:
                    ok, frame = vs.read()
                    if not ok or frame is None:
                        break
                    frame_idx += 1
                    if independent_frames and vs.mode == "folder":
                        app.reset()

                    last_raw = cv2.flip(frame, 1) if app.config.mirror else frame
                    rendered, snapshot, timings = app.process_frame(frame)
                    last_rendered = rendered
                    last_snapshot = snapshot
                    last_timings = timings
                    snapshots_history.append(snapshot)

                    if output_video is not None:
                        if writer is None:
                            out_p = Path(output_video)
                            out_p.parent.mkdir(parents=True, exist_ok=True)
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            h, w = rendered.shape[:2]
                            writer = cv2.VideoWriter(str(out_p), fourcc, vs.source_fps, (w, h))
                        writer.write(rendered)

                    if max_frames is not None and frame_idx >= max_frames:
                        break
                elif last_raw is not None and last_snapshot is not None:
                    
                    last_rendered = app.renderer.render(
                        last_raw,
                        last_snapshot,
                        words,
                        fps=app.fps_counter.median_fps,
                        stage_ms=last_timings,

                    )

                if display and last_rendered is not None and vs.mode != "image":
                    cv2.imshow(window_name, last_rendered)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        quit_requested = True
                        break
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        quit_requested = True
                        break
                    if key in (ord("p"), ord(" ")):
                        paused = not paused
                    elif key == ord("m"):
                        app.config.mirror = not app.config.mirror
                        app.reset()
                    elif key == ord("r"):
                        app.reset()
                        paused = False
                    elif key == ord("n"):
                        app.renderer.cycle_path()
                    elif key == ord("s"):
                        save_path.mkdir(parents=True, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        if last_raw is not None:
                            cv2.imwrite(str(save_path / f"raw_{ts}.png"), last_raw)
                        if last_rendered is not None:
                            cv2.imwrite(str(save_path / f"ar_{ts}.png"), last_rendered)

            
            if display and not quit_requested and vs.mode == "image" and last_rendered is not None:
                cv2.imshow(window_name, last_rendered)
                while cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1:
                    disp = app.renderer.render(
                        last_raw if last_raw is not None else last_rendered,
                        last_snapshot,  
                        words,
                        fps=app.fps_counter.median_fps,
                        stage_ms=last_timings,

                    )
                    cv2.imshow(window_name, disp)
                    key = cv2.waitKey(30) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    elif key == ord("n"):
                        app.renderer.cycle_path()
                    elif key == ord("s"):
                        save_path.mkdir(parents=True, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        if last_raw is not None:
                            cv2.imwrite(str(save_path / f"raw_{ts}.png"), last_raw)
                        cv2.imwrite(str(save_path / f"ar_{ts}.png"), disp)
        finally:
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()

    return snapshots_history
