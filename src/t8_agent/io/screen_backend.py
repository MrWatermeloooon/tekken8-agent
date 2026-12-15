from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from t8_agent.core.types import GameState, PlayerState
from t8_agent.io.state_backend import StateBackend


@dataclass(frozen=True)
class ScreenRegion:
    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def from_config(cls, data: list[int] | tuple[int, int, int, int] | None) -> "ScreenRegion | None":
        if data is None:
            return None
        if len(data) != 4:
            raise ValueError(f"screen region must be [left, top, right, bottom], got {data}")
        left, top, right, bottom = [int(value) for value in data]
        if right <= left or bottom <= top:
            raise ValueError(f"invalid screen region {data}")
        return cls(left=left, top=top, right=right, bottom=bottom)


class DxcamScreenStateBackend(StateBackend):
    """Screen capture backend with optional health-bar crop estimation."""

    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        output_idx: int = 0,
        max_health: float = 180.0,
        stage_half_width: float = 3.6,
        p1_on_left: bool = True,
        camera: Any | None = None,
    ) -> None:
        self.max_health = max_health
        self.stage_half_width = stage_half_width
        self.p1_on_left = bool(p1_on_left)
        self.config = _load_config(config_path)
        self.p1_health_region = ScreenRegion.from_config(self.config.get("p1_health_region"))
        self.p2_health_region = ScreenRegion.from_config(self.config.get("p2_health_region"))
        self.p1_body_region = ScreenRegion.from_config(self.config.get("p1_body_region"))
        self.p2_body_region = ScreenRegion.from_config(self.config.get("p2_body_region"))
        self.capture_fps = int(self.config.get("capture_fps", 60))
        self.position_sample_stride = max(1, int(self.config.get("position_sample_stride", 4)))
        self.position_distance_scale = max(0.05, min(4.0, float(self.config.get("position_distance_scale", 1.0))))
        self.position_distance_calibration = _load_distance_calibration(self.config)
        # position_source: pose finds the fighters with a pose model (t8_agent.io.pose_tracker);
        # the default pixel heuristic averages colourful pixels per screen half.
        self.pose = None
        if str(self.config.get("position_source", "pixels")) == "pose":
            from t8_agent.io.pose_tracker import PoseFighterTracker
            self.pose = PoseFighterTracker(self.config)
        # Pose distance in metres = slope * (gap between the fighters / their mean on-screen
        # height) + intercept: dividing by the height cancels Tekken's distance-dependent camera
        # zoom (scripts/record_distance_calibration.py measures it against Practice mode's
        # "Distance from Opponent"; 0.24 m RMS over 0.9-7 m on the first calibration).
        self.pose_distance_fit = None
        if "pose_distance_slope" in self.config:
            self.pose_distance_fit = (float(self.config["pose_distance_slope"]),
                                      float(self.config.get("pose_distance_intercept", 0.0)))
        self.last_frame: np.ndarray | None = None
        self.last_capture_at: float | None = None
        self.frame_id = 0
        if camera is None and sys.platform != "win32":
            from t8_agent.io.linux_backends import MssCamera
            camera = MssCamera(output_idx=output_idx, fps=self.capture_fps)
        if camera is None:
            try:
                import dxcam
            except ImportError as exc:
                raise RuntimeError(
                    "dxcam is not installed. Install live extras with: "
                    '.\\.venv\\Scripts\\python -m pip install -e ".[live]"'
                ) from exc
            camera = dxcam.create(output_idx=output_idx)
        self.camera = camera
        # grab() is nonblocking and returns None when no new frame is available.
        # A video-mode stream can duplicate frames or block while capture stalls.
        self.streaming = False

    def read(self) -> GameState:
        read_started = perf_counter()
        frame = self._capture_frame()
        fresh = frame is not None
        if fresh:
            self.last_capture_at = perf_counter()
            self.frame_id += 1
        if frame is None:
            frame = self.last_frame
        if frame is None:
            return GameState(
                p1=PlayerState(
                    health=self.max_health,
                    position_x=(-1 if self.p1_on_left else 1) * self.stage_half_width * 0.28,
                    facing=1 if self.p1_on_left else -1,
                ),
                p2=PlayerState(
                    health=self.max_health,
                    position_x=(1 if self.p1_on_left else -1) * self.stage_half_width * 0.28,
                    facing=-1 if self.p1_on_left else 1,
                ),
                round_timer=60.0,
                raw={
                    "screen_width": 0,
                    "screen_height": 0,
                    "p1_health_ratio": 1.0,
                    "p2_health_ratio": 1.0,
                    "p1_x": float(-self.stage_half_width * 0.28),
                    "p2_x": float(self.stage_half_width * 0.28),
                    "has_health_calibration": bool(self.p1_health_region and self.p2_health_region),
                    "has_position_calibration": bool(self.p1_body_region and self.p2_body_region),
                    "p1_on_left": self.p1_on_left,
                    "capture_valid": False,
                    "capture_fresh": False,
                    "frame_age_seconds": float("inf"),
                    "frame_id": self.frame_id,
                },
            )
        self.last_frame = frame
        p1_ratio = _estimate_health_ratio(frame, self.p1_health_region)
        p2_ratio = _estimate_health_ratio(frame, self.p2_health_region)
        pair = self.pose.update(frame) if self.pose is not None else None
        postures = ("unknown", "unknown")
        if pair is not None:
            width = max(1, frame.shape[1] - 1)
            left_x, right_x = (((fighter.x / width) * 2.0 - 1.0) * self.stage_half_width for fighter in pair)
            postures = (pair[0].posture, pair[1].posture)
        else:
            left_x, right_x = _estimate_fighter_positions(
                frame,
                self.stage_half_width,
                p1_region=self.p1_body_region,
                p2_region=self.p2_body_region,
                sample_stride=self.position_sample_stride,
            )
        center_x = (left_x + right_x) / 2.0
        raw_distance = right_x - left_x
        if pair is not None and self.pose_distance_fit is not None:
            heights = [fighter.box[3] - fighter.box[1] for fighter in pair]
            ratio = (pair[1].x - pair[0].x) / max(1.0, sum(heights) / 2.0)
            slope, intercept = self.pose_distance_fit
            calibrated_distance = max(0.0, min(self.stage_half_width * 2.0, slope * ratio + intercept))
        else:
            calibrated_distance = _calibrate_distance(
                raw_distance,
                self.position_distance_scale,
                self.position_distance_calibration,
                self.stage_half_width * 2.0,
            )
        half_distance = calibrated_distance / 2.0
        left_x = center_x - half_distance
        right_x = center_x + half_distance
        p1_x, p2_x = (left_x, right_x) if self.p1_on_left else (right_x, left_x)
        processing_ms = (perf_counter() - read_started) * 1000.0
        return GameState(
            p1=PlayerState(
                health=self.max_health * p1_ratio,
                position_x=p1_x,
                facing=1 if self.p1_on_left else -1,
            ),
            p2=PlayerState(
                health=self.max_health * p2_ratio,
                position_x=p2_x,
                facing=-1 if self.p1_on_left else 1,
            ),
            round_timer=60.0,
            raw={
                "screen_width": int(frame.shape[1]),
                "screen_height": int(frame.shape[0]),
                "p1_health_ratio": float(p1_ratio),
                "p2_health_ratio": float(p2_ratio),
                "p1_x": float(p1_x),
                "p2_x": float(p2_x),
                "position_distance_scale": self.position_distance_scale,
                "raw_position_distance": float(raw_distance),
                "position_source": "pose" if pair is not None else "pixels",
                "p1_posture": postures[0] if self.p1_on_left else postures[1],
                "p2_posture": postures[1] if self.p1_on_left else postures[0],
                "p1_keypoints": (pair[0].keypoints if self.p1_on_left else pair[1].keypoints) if pair is not None else None,
                "p2_keypoints": (pair[1].keypoints if self.p1_on_left else pair[0].keypoints) if pair is not None else None,
                "position_distance_calibrated": self.position_distance_calibration is not None,
                "has_health_calibration": bool(self.p1_health_region and self.p2_health_region),
                "has_position_calibration": bool(self.p1_body_region and self.p2_body_region),
                "p1_on_left": self.p1_on_left,
                "capture_valid": fresh,
                "capture_fresh": fresh,
                "frame_age_seconds": perf_counter() - self.last_capture_at,
                "frame_id": self.frame_id,
                "capture_processing_ms": float(processing_ms),
                "capture_fps_target": self.capture_fps,
            },
        )

    def _capture_frame(self) -> np.ndarray | None:
        frame = self.camera.grab()
        return None if frame is None else frame.copy()

    def close(self) -> None:
        if hasattr(self.camera, "stop"):
            self.camera.stop()

    def set_p1_on_left(self, p1_on_left: bool) -> None:
        """Keep detected fighter identity aligned after an in-game side switch."""
        self.p1_on_left = bool(p1_on_left)


def _load_config(config_path: str | Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"screen config must be a mapping, got {type(data).__name__}")
    return data


def _estimate_health_ratio(frame: np.ndarray, region: ScreenRegion | None) -> float:
    if region is None:
        return 1.0
    crop = frame[region.top : region.bottom, region.left : region.right]
    if crop.size == 0:
        return 1.0
    red = crop[:, :, 0].astype(np.int16)
    green = crop[:, :, 1].astype(np.int16)
    blue = crop[:, :, 2].astype(np.int16)
    warm_fill = (red > 100) & (green > 30) & (red > green + 10) & (red > blue + 20)
    filled_columns = warm_fill.mean(axis=0) > 0.12
    ratio = float(filled_columns.mean())
    return max(0.0, min(1.0, ratio))


def _estimate_fighter_positions(
    frame: np.ndarray,
    stage_half_width: float,
    *,
    p1_region: ScreenRegion | None,
    p2_region: ScreenRegion | None,
    sample_stride: int = 4,
) -> tuple[float, float]:
    height, width = frame.shape[:2]
    p1_default = -stage_half_width * 0.28
    p2_default = stage_half_width * 0.28
    if p1_region is None:
        p1_region = ScreenRegion(0, int(height * 0.35), width // 2, height)
    if p2_region is None:
        p2_region = ScreenRegion(width // 2, int(height * 0.35), width, height)
    p1_x = _estimate_position_x(frame, p1_region, stage_half_width, fallback=p1_default, sample_stride=sample_stride)
    p2_x = _estimate_position_x(frame, p2_region, stage_half_width, fallback=p2_default, sample_stride=sample_stride)
    if p2_x <= p1_x:
        center = (p1_x + p2_x) / 2.0
        p1_x = center - 0.22
        p2_x = center + 0.22
    return p1_x, p2_x


def _load_distance_calibration(config: dict[str, Any]) -> tuple[float, float, float, float] | None:
    keys = (
        "position_distance_near_raw",
        "position_distance_near_sim",
        "position_distance_far_raw",
        "position_distance_far_sim",
    )
    if not all(key in config for key in keys):
        return None
    near_raw, near_sim, far_raw, far_sim = (float(config[key]) for key in keys)
    if far_raw <= near_raw or far_sim <= near_sim:
        raise ValueError("position distance calibration requires far values greater than near values")
    return near_raw, near_sim, far_raw, far_sim


def _calibrate_distance(
    raw_distance: float,
    scale: float,
    calibration: tuple[float, float, float, float] | None,
    max_distance: float,
) -> float:
    if calibration is None:
        return max(0.0, min(max_distance, raw_distance * scale))
    near_raw, near_sim, far_raw, far_sim = calibration
    progress = (raw_distance - near_raw) / (far_raw - near_raw)
    distance = near_sim + progress * (far_sim - near_sim)
    return max(0.44, min(max_distance, distance))


def _estimate_position_x(
    frame: np.ndarray,
    region: ScreenRegion,
    stage_half_width: float,
    fallback: float,
    sample_stride: int,
) -> float:
    crop = frame[region.top : region.bottom, region.left : region.right]
    if crop.size == 0:
        return fallback
    stride = sample_stride if crop.shape[0] * crop.shape[1] >= 100_000 else 1
    channels = crop[::stride, ::stride].astype(np.int16)
    bright = channels.max(axis=2)
    dark = channels.min(axis=2)
    saturated = bright - dark
    foreground = (bright > 45) & (saturated > 18)
    if int(foreground.sum()) < 8:
        return fallback
    xs = np.nonzero(foreground)[1] * stride + region.left
    screen_x = float(xs.mean())
    normalized = (screen_x / max(1, frame.shape[1] - 1)) * 2.0 - 1.0
    return max(-stage_half_width, min(stage_half_width, normalized * stage_half_width))
