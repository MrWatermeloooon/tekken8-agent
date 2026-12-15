"""Unit tests for the live HUD reader and hardened Heat gauge tracker."""
from __future__ import annotations

import numpy as np
import pytest

from t8_agent.live.hud_reader import DEFAULTS, HudReader, HudReading, HudTracker

# Synthetic HUD bar RGB colours matching HudReader thresholds.
HEALTH_YELLOW = (245, 200, 40)
RECOVERABLE_RED = (210, 30, 30)
HEAT_BLUE = (40, 175, 245)
WHITE_FLASH = (255, 255, 255)
ORANGE_FLASH = (255, 145, 30)
DARK_BG = (20, 20, 25)


def make_hud_frame(
    *,
    p1_health: float = 1.0,
    p1_recoverable: float = 0.0,
    p2_health: float = 1.0,
    p2_recoverable: float = 0.0,
    p1_heat: float = 1.0,
    p2_heat: float = 1.0,
    p1_heat_overlay: tuple[int, int, int] | None = None,
    p2_heat_overlay: tuple[int, int, int] | None = None,
    width: int = 1920,
    height: int = 1080,
) -> np.ndarray:
    """Render a synthetic 16:9 Tekken 8 HUD frame (RGB uint8)."""
    frame = np.full((height, width, 3), DARK_BG, dtype=np.uint8)
    scale = width / 1920.0

    def scaled(key: str) -> tuple[int, int]:
        start, end = DEFAULTS[key]
        return int(round(start * scale)), int(round(end * scale))

    htop, hbot = scaled("hud_health_rows")
    for player, health, recov in ((1, p1_health, p1_recoverable), (2, p2_health, p2_recoverable)):
        left, right = scaled(f"hud_p{player}_health")
        span = right - left
        h_cols = int(round(span * health))
        r_cols = int(round(span * recov))
        if player == 1:
            # P1 empties from the left: [grey | recoverable | health]
            h_start = right - h_cols
            r_start = max(left, h_start - r_cols)
            frame[htop:hbot, h_start:right] = HEALTH_YELLOW
            frame[htop:hbot, r_start:h_start] = RECOVERABLE_RED
        else:
            # P2 empties from the right: [health | recoverable | grey]
            h_end = left + h_cols
            r_end = min(right, h_end + r_cols)
            frame[htop:hbot, left:h_end] = HEALTH_YELLOW
            frame[htop:hbot, h_end:r_end] = RECOVERABLE_RED

    gtop, gbot = scaled("hud_heat_rows")
    for player, heat, overlay in ((1, p1_heat, p1_heat_overlay), (2, p2_heat, p2_heat_overlay)):
        left, right = scaled(f"hud_p{player}_heat")
        if overlay is not None:
            frame[gtop:gbot, left:right] = overlay
        else:
            span = right - left
            cols = int(round(span * heat))
            if player == 1:
                frame[gtop:gbot, right - cols:right] = HEAT_BLUE
            else:
                frame[gtop:gbot, left:left + cols] = HEAT_BLUE

    return frame


def test_clean_hud_reads_on_synthetic_1080p_and_720p_frames():
    reader = HudReader()
    frame_1080 = make_hud_frame(
        p1_health=0.75,
        p1_recoverable=0.15,
        p2_health=0.50,
        p2_recoverable=0.20,
        p1_heat=1.0,
        p2_heat=0.40,
    )
    reading = reader.read(frame_1080)
    assert reading.p1_health == pytest.approx(0.75, abs=0.01)
    assert reading.p1_recoverable == pytest.approx(0.15, abs=0.01)
    assert reading.p2_health == pytest.approx(0.50, abs=0.01)
    assert reading.p2_recoverable == pytest.approx(0.20, abs=0.01)
    assert reading.p1_heat == pytest.approx(1.0, abs=0.01)
    assert reading.p2_heat == pytest.approx(0.40, abs=0.01)
    assert reading.p1_heat_active is False
    assert reading.p2_heat_active is False

    # Layout scales cleanly to 1280x720.
    frame_720 = make_hud_frame(
        p1_health=0.60,
        p1_recoverable=0.10,
        p2_health=0.80,
        p2_recoverable=0.05,
        p1_heat=0.50,
        p2_heat=1.0,
        width=1280,
        height=720,
    )
    reading_720 = reader.read(frame_720)
    assert reading_720.p1_health == pytest.approx(0.60, abs=0.02)
    assert reading_720.p1_recoverable == pytest.approx(0.10, abs=0.02)
    assert reading_720.p2_health == pytest.approx(0.80, abs=0.02)
    assert reading_720.p2_recoverable == pytest.approx(0.05, abs=0.02)
    assert reading_720.p1_heat == pytest.approx(0.50, abs=0.02)
    assert reading_720.p2_heat == pytest.approx(1.0, abs=0.02)


def test_hud_reading_backwards_compatibility():
    reading = HudReading(
        p1_health=0.8,
        p1_recoverable=0.1,
        p2_health=0.6,
        p2_recoverable=0.2,
        p1_heat=1.0,
        p2_heat=0.5,
    )
    assert reading.p1_heat_active is False
    assert reading.p2_heat_active is False
    assert reading.heat_state(1) == (False, 0.0, True)
    assert reading.heat_state(2) == (True, 0.5, False)


@pytest.mark.parametrize("flash_color", [WHITE_FLASH, ORANGE_FLASH])
@pytest.mark.parametrize("flash_frames", [1, 2, 3])
def test_transient_hit_flash_over_full_heat_bar_is_rejected(flash_color, flash_frames):
    tracker = HudTracker()
    full_frame = make_hud_frame(p1_heat=1.0, p2_heat=1.0)
    flash_frame = make_hud_frame(p1_heat=1.0, p2_heat=1.0, p1_heat_overlay=flash_color)

    # Establish steady full Heat bar.
    for _ in range(7):
        out = tracker.update(full_frame)
        assert out.p1_heat == pytest.approx(1.0, abs=0.01)
        assert out.p1_heat_active is False

    # Inject 1-3 frames of white or orange hit-flash corruption.
    for _ in range(flash_frames):
        out = tracker.update(flash_frame)
        assert out.p1_heat == pytest.approx(1.0, abs=0.01)
        assert out.p1_heat_active is False

    # Return to clean full Heat bar.
    for _ in range(4):
        out = tracker.update(full_frame)
        assert out.p1_heat == pytest.approx(1.0, abs=0.01)
        assert out.p1_heat_active is False


def test_early_round_flash_does_not_falsely_activate_or_drop_heat():
    tracker = HudTracker()
    full_frame = make_hud_frame(p1_heat=1.0)
    flash_frame = make_hud_frame(p1_heat=1.0, p1_heat_overlay=WHITE_FLASH)

    # Single clean full frame followed immediately by a 2-frame white flash.
    first = tracker.update(full_frame)
    assert first.p1_heat == pytest.approx(1.0, abs=0.01)
    assert first.p1_heat_active is False

    for _ in range(2):
        flashed = tracker.update(flash_frame)
        assert flashed.p1_heat == pytest.approx(1.0, abs=0.01)
        assert flashed.p1_heat_active is False

    recovered = tracker.update(full_frame)
    assert recovered.p1_heat == pytest.approx(1.0, abs=0.01)
    assert recovered.p1_heat_active is False


def test_transient_blue_spike_over_empty_bar_is_rejected():
    tracker = HudTracker()
    empty_frame = make_hud_frame(p1_heat=0.0, p2_heat=1.0)
    spike_frame = make_hud_frame(p1_heat=1.0, p2_heat=1.0)

    for _ in range(5):
        out = tracker.update(empty_frame)
        assert out.p1_heat == pytest.approx(0.0, abs=0.01)
        assert out.p1_heat_active is False

    for _ in range(2):
        out = tracker.update(spike_frame)
        assert out.p1_heat == pytest.approx(0.0, abs=0.01)
        assert out.p1_heat_active is False

    out = tracker.update(empty_frame)
    assert out.p1_heat == pytest.approx(0.0, abs=0.01)
    assert out.p1_heat_active is False


def test_sustained_heat_drain_lifecycle_and_spent_flash_rejection():
    tracker = HudTracker()
    full_frame = make_hud_frame(p1_heat=1.0, p2_heat=1.0)

    # 1. Start round with full Heat on both sides.
    for _ in range(7):
        out = tracker.update(full_frame)
        assert out.p1_heat_active is False
        assert out.p2_heat_active is False

    # 2. Heat activation glow (2 frames orange) followed by sustained P1 drain while P2 stays full.
    glow_frame = make_hud_frame(p1_heat=1.0, p2_heat=1.0, p1_heat_overlay=ORANGE_FLASH)
    for _ in range(2):
        out = tracker.update(glow_frame)
        assert out.p1_heat_active is False

    active_seen = False
    for fill in (0.82, 0.78, 0.74, 0.70, 0.66, 0.62, 0.58, 0.54):
        out = tracker.update(make_hud_frame(p1_heat=fill, p2_heat=1.0))
        if out.p1_heat_active:
            active_seen = True
            assert 0.05 < out.p1_heat < 0.90
        assert out.p2_heat == pytest.approx(1.0, abs=0.01)
        assert out.p2_heat_active is False
    assert active_seen is True

    # 3. Mid-drain 2-frame white hit flash should not deactivate Heat or spike fill.
    mid_flash = make_hud_frame(p1_heat=0.50, p2_heat=1.0, p1_heat_overlay=WHITE_FLASH)
    for _ in range(2):
        out = tracker.update(mid_flash)
        assert out.p1_heat_active is True
        assert out.p1_heat > 0.40

    # 4. Continue draining down to 0.0 until depleted -> spent.
    for fill in (0.45, 0.35, 0.25, 0.15, 0.08, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0):
        out = tracker.update(make_hud_frame(p1_heat=fill, p2_heat=1.0))
    assert out.p1_heat_active is False
    assert out.p1_heat == 0.0
    assert out.heat_state(1) == (False, 0.0, False)
    assert out.p2_heat == pytest.approx(1.0, abs=0.01)
    assert out.p2_heat_active is False

    # 5. Once spent, even sustained blue/white/orange flashes must NOT reactivate or raise p1_heat.
    for _ in range(10):
        out = tracker.update(make_hud_frame(p1_heat=1.0, p2_heat=1.0))
        assert out.p1_heat_active is False
        assert out.p1_heat == 0.0
    for _ in range(5):
        out = tracker.update(make_hud_frame(p1_heat=0.6, p2_heat=1.0))
        assert out.p1_heat_active is False
        assert out.p1_heat == 0.0


def test_reset_round_clears_temporal_buffers_and_heat_state():
    tracker = HudTracker()

    # Run P1 through full -> active -> spent with reduced health.
    for _ in range(7):
        tracker.update(make_hud_frame(p1_health=0.3, p1_heat=1.0, p2_heat=1.0))
    for fill in (0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0):
        out = tracker.update(make_hud_frame(p1_health=0.3, p1_heat=fill, p2_heat=1.0))
    assert out.p1_heat == 0.0
    assert out.p1_heat_active is False
    assert out.p1_health == pytest.approx(0.3, abs=0.01)

    # Reset for a new round.
    tracker.reset_round()
    assert tracker.history == []

    # First frame of the new round should immediately reflect fresh health and full Heat
    # with no stale buffer bleed-through and no stuck spent state.
    fresh = tracker.update(make_hud_frame(p1_health=1.0, p2_health=1.0, p1_heat=1.0, p2_heat=1.0))
    assert fresh.p1_health == pytest.approx(1.0, abs=0.01)
    assert fresh.p1_heat == pytest.approx(1.0, abs=0.01)
    assert fresh.p1_heat_active is False
    assert fresh.heat_state(1) == (False, 0.0, True)

    # Confirm P1 can enter Heat again in the new round.
    for _ in range(6):
        tracker.update(make_hud_frame(p1_heat=1.0, p2_heat=1.0))
    activated = False
    for fill in (0.80, 0.75, 0.70, 0.65, 0.60, 0.55):
        out = tracker.update(make_hud_frame(p1_heat=fill, p2_heat=1.0))
        if out.p1_heat_active:
            activated = True
    assert activated is True


def test_direct_full_to_empty_heat_dash_reaches_spent_and_rejects_flashes():
    tracker = HudTracker()
    full_frame = make_hud_frame(p1_heat=1.0, p2_heat=1.0)
    empty_frame = make_hud_frame(p1_heat=0.0, p2_heat=1.0)

    # Establish steady full Heat on both players.
    for _ in range(7):
        out = tracker.update(full_frame)
        assert out.p1_heat == pytest.approx(1.0, abs=0.01)
        assert out.p1_heat_active is False

    # Direct full -> sustained 0.0 (e.g. Heat Engager -> Heat Dash / instant Heat Smash)
    # without intermediate draining frames.
    for _ in range(6):
        out = tracker.update(empty_frame)
    assert out.p1_heat == 0.0
    assert out.p1_heat_active is False
    assert out.heat_state(1) == (False, 0.0, False)
    assert out.p2_heat == pytest.approx(1.0, abs=0.01)
    assert out.p2_heat_active is False

    # Subsequent flashes (even sustained) must be rejected once spent.
    for _ in range(8):
        out = tracker.update(full_frame)
        assert out.p1_heat == 0.0
        assert out.p1_heat_active is False
        assert out.heat_state(1) == (False, 0.0, False)

    # reset_round() clears spent & depletion streak so the next round reads full again.
    tracker.reset_round()
    fresh = tracker.update(full_frame)
    assert fresh.p1_heat == pytest.approx(1.0, abs=0.01)
    assert fresh.p1_heat_active is False
    assert fresh.heat_state(1) == (False, 0.0, True)


def test_degenerate_frames_and_non_finite_raw_heat_values_produce_finite_zero():
    reader = HudReader()
    tracker = HudTracker(reader=reader)

    for shape in ((0, 0, 3), (10, 10, 3)):
        frame = np.zeros(shape, dtype=np.uint8)
        raw = reader.read(frame)
        tracked = tracker.update(frame)
        for out in (raw, tracked):
            for value in (
                out.p1_health,
                out.p1_recoverable,
                out.p2_health,
                out.p2_recoverable,
                out.p1_heat,
                out.p2_heat,
            ):
                assert np.isfinite(value)
                assert value == 0.0
            assert out.p1_heat_active is False
            assert out.p2_heat_active is False

    class _StubNonFiniteReader:
        def __init__(self, values: list[tuple[float, float]]) -> None:
            self._values = list(values)
            self._idx = 0

        def read(self, frame: np.ndarray) -> HudReading:
            p1_h, p2_h = self._values[min(self._idx, len(self._values) - 1)]
            self._idx += 1
            return HudReading(
                p1_health=1.0,
                p1_recoverable=0.0,
                p2_health=1.0,
                p2_recoverable=0.0,
                p1_heat=p1_h,
                p2_heat=p2_h,
            )

    stub = _StubNonFiniteReader([
        (float("nan"), float("inf")),
        (float("-inf"), float("nan")),
        (np.nan, np.inf),
    ])
    stub_tracker = HudTracker(reader=stub)
    dummy = np.zeros((10, 10, 3), dtype=np.uint8)
    for _ in range(3):
        out = stub_tracker.update(dummy)
        assert np.isfinite(out.p1_heat) and out.p1_heat == 0.0
        assert np.isfinite(out.p2_heat) and out.p2_heat == 0.0
        assert out.p1_heat_active is False
        assert out.p2_heat_active is False
