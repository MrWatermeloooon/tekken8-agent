"""Reads Tekken 8's HUD bars: health, recoverable health, and the Heat gauge, for both players.

Measured on the 1920x1080 HUD (2026-10-11, Practice mode; scripts in runs/ captures):

* health bar: yellow is current health, red is recoverable health, grey is lost. Each bar
  empties from its outer end (P1's from the left, P2's from the right). The bar shimmers with
  flame effects, so a column counts as health when any row of the band shows the bar's colour.
* Heat gauge: the blue bar under the health bar, full while Heat is unused, draining while Heat
  is active, empty once spent.

Regions scale with the frame width from the 1920-pixel layout; the screen config can override
them (hud_* keys). These fill the screen-observation features for recoverable health (2, 3),
the fighter's own Heat (26-28), and the opponent's Heat (31).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

# 1920x1080 layout: x spans and row bands.
DEFAULTS = {
    "hud_health_rows": (76, 93),
    "hud_p1_health": (205, 836),
    "hud_p2_health": (1083, 1720),
    "hud_heat_rows": (122, 129),
    "hud_p1_heat": (536, 880),
    "hud_p2_heat": (1039, 1384),
}


@dataclass(frozen=True)
class HudReading:
    p1_health: float
    p1_recoverable: float
    p2_health: float
    p2_recoverable: float
    p1_heat: float  # gauge fill, 0-1
    p2_heat: float
    p1_heat_active: bool = False
    p2_heat_active: bool = False

    def heat_state(self, player: int) -> tuple[bool, float, bool]:
        """(in Heat, fraction of Heat left, Heat available) from a gauge: full is available,
        partly full is active, empty is spent."""
        fill = self.p1_heat if player == 1 else self.p2_heat
        active_flag = self.p1_heat_active if player == 1 else self.p2_heat_active
        available = (not active_flag) and fill >= 0.9  # a full gauge reads 0.95-1.0 (its ends are a different shade)
        active = active_flag or (0.05 < fill < 0.9)
        return active, fill if active else 0.0, available


class HudReader:
    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        config = config or {}
        self.layout = {key: tuple(config.get(key, value)) for key, value in DEFAULTS.items()}

    def _scaled(self, frame: np.ndarray, key: str) -> tuple[int, int]:
        scale = frame.shape[1] / 1920.0
        start, end = self.layout[key]
        return int(round(start * scale)), int(round(end * scale))

    def _bar(self, frame: np.ndarray, rows_key: str, span_key: str):
        top, bottom = self._scaled(frame, rows_key)  # rows scale with the width too (16:9)
        left, right = self._scaled(frame, span_key)
        return frame[top:bottom, left:right, :3].astype(np.int16)

    def read(self, frame: np.ndarray) -> HudReading:
        """`frame` is RGB."""
        values: dict[str, float] = {}
        for player in (1, 2):
            band = self._bar(frame, "hud_health_rows", f"hud_p{player}_health")
            r, g, b = band[..., 0], band[..., 1], band[..., 2]
            health = ((r > 220) & (g > 120) & (b < 170)).any(axis=0)
            recoverable = ((r > 160) & (g < 60) & (b < 60)).any(axis=0) & ~health
            width = max(1, band.shape[1])
            values[f"p{player}_health"] = float(health.sum()) / width
            values[f"p{player}_recoverable"] = float(recoverable.sum()) / width
            gauge = self._bar(frame, "hud_heat_rows", f"hud_p{player}_heat")
            if gauge.size == 0:
                values[f"p{player}_heat"] = 0.0
            else:
                gr, gg, gb = gauge[..., 0], gauge[..., 1], gauge[..., 2]
                blue = ((gb > 190) & (gg > 80) & (gr < 140)).mean(axis=0) >= 0.4
                values[f"p{player}_heat"] = float(blue.mean())
        return HudReading(**values)


class _HeatChannelState:
    """Per-player temporal median filter and round-level Heat state machine.

    Heat starts full each round, drains while active, and stays spent (0.0) once depleted
    until `reset()` is called for the next round.
    """

    def __init__(
        self,
        *,
        window: int = 7,
        full_threshold: float = 0.90,
        drain_drop: float = 0.05,
        depleted_threshold: float = 0.05,
        drain_confirm_frames: int = 2,
    ) -> None:
        self.window = max(1, int(window))
        self.full_threshold = float(full_threshold)
        self.drain_drop = float(drain_drop)
        self.depleted_threshold = float(depleted_threshold)
        self.drain_confirm_frames = max(1, int(drain_confirm_frames))
        self.buffer: list[float] = []
        self.seen_full: bool = False
        self.active: bool = False
        self.spent: bool = False
        self._drain_streak: int = 0
        self._deplete_streak: int = 0
        self._last_fill: float = 0.0

    def reset(self) -> None:
        self.buffer.clear()
        self.seen_full = False
        self.active = False
        self.spent = False
        self._drain_streak = 0
        self._deplete_streak = 0
        self._last_fill = 0.0

    def update(self, raw_fill: float) -> tuple[float, bool]:
        fill = float(np.clip(raw_fill, 0.0, 1.0)) if np.isfinite(raw_fill) else 0.0
        self.buffer.append(fill)
        del self.buffer[:-self.window]

        if self.spent:
            self._last_fill = 0.0
            return 0.0, False

        filtered = float(np.median(self.buffer))

        if not self.active:
            if filtered > self.depleted_threshold:
                self._deplete_streak = 0

            if filtered >= self.full_threshold:
                self.seen_full = True
                self._drain_streak = 0
                self._last_fill = filtered
                return filtered, False

            if self.seen_full and self.depleted_threshold < filtered < (self.full_threshold - self.drain_drop):
                self._drain_streak += 1
                if self._drain_streak >= self.drain_confirm_frames:
                    self.active = True
                    self._last_fill = filtered
                    return filtered, True
                return self._last_fill, False

            self._drain_streak = 0
            if self.seen_full:
                if len(self.buffer) >= self.window and filtered <= self.depleted_threshold:
                    self._deplete_streak += 1
                    if self._deplete_streak >= self.drain_confirm_frames:
                        self.spent = True
                        self._deplete_streak = 0
                        self._last_fill = 0.0
                        return 0.0, False
                return self._last_fill, False

            self._last_fill = filtered
            return filtered, False

        if filtered <= self.depleted_threshold:
            self.active = False
            self.spent = True
            self._drain_streak = 0
            self._deplete_streak = 0
            self._last_fill = 0.0
            return 0.0, False

        self._last_fill = filtered
        return filtered, True


_HEALTH_FIELDS = ("p1_health", "p1_recoverable", "p2_health", "p2_recoverable")


class HudTracker:
    """HudReader with temporal median filtering and round-level Heat state tracking.

    Hit flashes and the Heat activation glow corrupt 1-3 frames (reading 0 or partial);
    rolling median filtering plus debounced round-level Heat state transitions ride those out
    and reject non-monotonic flash jumps once Heat is spent.
    """

    def __init__(
        self,
        reader: HudReader | None = None,
        window: int = 5,
        *,
        heat_window: int = 7,
        full_threshold: float = 0.90,
        drain_drop: float = 0.05,
        depleted_threshold: float = 0.05,
        drain_confirm_frames: int = 2,
    ) -> None:
        self.reader = reader or HudReader()
        self.window = max(1, int(window))
        self.history: list[HudReading] = []
        self._heat = {
            player: _HeatChannelState(
                window=heat_window,
                full_threshold=full_threshold,
                drain_drop=drain_drop,
                depleted_threshold=depleted_threshold,
                drain_confirm_frames=drain_confirm_frames,
            )
            for player in (1, 2)
        }

    def reset_round(self) -> None:
        self.history.clear()
        for state in self._heat.values():
            state.reset()

    def update(self, frame: np.ndarray) -> HudReading:
        raw = self.reader.read(frame)
        self.history.append(raw)
        del self.history[:-self.window]
        health_values = {
            name: float(np.median([getattr(r, name) for r in self.history]))
            for name in _HEALTH_FIELDS
        }
        p1_heat, p1_active = self._heat[1].update(raw.p1_heat)
        p2_heat, p2_active = self._heat[2].update(raw.p2_heat)
        return HudReading(
            **health_values,
            p1_heat=p1_heat,
            p2_heat=p2_heat,
            p1_heat_active=p1_active,
            p2_heat_active=p2_active,
        )
