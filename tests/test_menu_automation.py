"""Character-select and menu helpers of the overnight collector, on synthetic frames."""
from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from collect_characters import dialog_highlight, settled_reading, stage_hovered  # noqa: E402
from t8_agent.live.menu_automation import (GRID_DX, GRID_ROWS, GRID_TILE_H, GRID_TILE_W, NAME_BAND,  # noqa: E402
                                           CharacterSelect, _distance, _letters, p1_cursor_cell, read_name)


def name_frame(text: str, side: int, body: bool = False) -> np.ndarray:
    """An RGB 1080p frame with a white name where the select screen draws it (and, optionally,
    a bright body part touching its last letter, as Victor's lapel does)."""
    frame = np.full((1080, 1920, 3), 30, np.uint8)
    (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 5)
    x = 90 if side == 1 else 1830 - width
    cv2.putText(frame, text, (x, 625), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (235, 235, 235), 5)
    if body:
        cv2.rectangle(frame, (x + width - 12, 560), (x + width + 60, 700), (200, 200, 200), -1)
    return frame


def templates_from(names: list[str]) -> dict:
    out = {}
    for name in names:
        top, bottom = NAME_BAND
        image, cut = _letters(name_frame(name.upper(), 2)[top:bottom, :, ::-1], "right", 1830)
        out[name] = (image, cut)
    return out


def test_names_read_on_both_sides():
    templates = templates_from(["victor", "jin", "kazuya", "lee", "leo"])
    for name in templates:
        assert read_name(name_frame(name.upper(), 1), 1, templates)[0] == name
        assert read_name(name_frame(name.upper(), 2), 2, templates)[0] == name


def test_body_touching_the_last_letter_cuts_the_name_but_still_reads():
    templates = templates_from(["victor", "jin", "kazuya", "reina", "clive"])
    top, bottom = NAME_BAND
    image, cut = _letters(name_frame("VICTOR", 1, body=True)[top:bottom, :, ::-1], "left", 90)
    assert cut == "right"
    name, distance = read_name(name_frame("VICTOR", 1, body=True), 1, templates)
    assert name == "victor" and distance < 0.15


def test_short_prefix_does_not_match():
    wide = np.ones((32, 100), np.float32)
    assert _distance(wide[:, :30], "right", wide, None) > 0.3  # 30% of a name is not enough
    assert _distance(wide[:, :80], "right", wide, None) < 0.05


def test_settled_reading_keeps_the_last_startup_before_the_panel_clears():
    hit = {"damage": 5, "startup": 10}
    cleared = {"damage": 5, "startup": None}
    assert settled_reading([{}, hit, hit, hit, cleared, cleared]) == hit
    assert settled_reading([cleared, cleared]) == cleared
    assert settled_reading([hit]) == {}


def test_dialog_and_stage_detectors():
    frame = np.full((1080, 1920, 3), 30, np.uint8)
    assert dialog_highlight(frame) is None and stage_hovered(frame) is None
    no = frame.copy()
    no[598:638, 544:1376] = (170, 35, 64)  # the red bar on "No"
    assert dialog_highlight(no) == "no"
    yes = frame.copy()
    yes[552:592, 544:1376] = (170, 35, 64)
    assert dialog_highlight(yes) == "yes"
    arena = frame.copy()
    arena[704:800, 430:580] = (220, 60, 120)  # Arena's tile glows pink when hovered
    assert stage_hovered(arena) == "arena"
    random_tile = frame.copy()
    cv2.rectangle(random_tile, (255, 705), (405, 799), (220, 40, 70), 6)  # just a red frame
    assert stage_hovered(random_tile) == "random"


def _cursor_frame(row: int, col: int, text: str | None = None) -> np.ndarray:
    """Synthetic 1080p RGB character-select frame with a pink P1 cursor on (row, col)."""
    frame = name_frame(text, 1) if text else np.full((1080, 1920, 3), 30, np.uint8)
    _, _, x0, y0 = GRID_ROWS[row]
    x = int(round(x0 + col * GRID_DX))
    cv2.rectangle(frame, (x, y0), (x + GRID_TILE_W - 1, y0 + GRID_TILE_H - 1), (225, 45, 95), 5)
    return frame


def test_distance_tolerates_small_width_jitter():
    templates = templates_from(["heihachi", "devil-jin", "shaheen", "claudio"])
    tpl, _ = templates["heihachi"]
    # Simulate a 4-pixel width shrinkage from bounding-box height jitter
    shrunk = cv2.resize(tpl, (tpl.shape[1] - 4, tpl.shape[0]), interpolation=cv2.INTER_LINEAR)
    scores = {name: _distance(shrunk, None, img, cut) for name, (img, cut) in templates.items()}
    best = min(scores, key=scores.get)
    assert best == "heihachi" and scores[best] < 0.15


def test_p1_cursor_cell_detects_grid_positions_including_random():
    blank = np.full((1080, 1920, 3), 30, np.uint8)
    assert p1_cursor_cell(blank) is None
    for row, col in ((0, 5), (1, 0), (1, 7), (2, 6)):
        assert p1_cursor_cell(_cursor_frame(row, col)) == (row, col)
    # Also works at half resolution (resized internally)
    small = cv2.resize(_cursor_frame(1, 7), (960, 540), interpolation=cv2.INTER_AREA)
    assert p1_cursor_cell(small) == (1, 7)


def test_character_select_grid_navigation_and_cache(monkeypatch):
    # Minimal mock grid: Row 1 col 7 is RANDOM (no name); Row 2 is narrower (down from Row 1 col 0 stays on Row 1)
    names = {(0, 3): "paul", (1, 2): "panda", (1, 7): None, (2, 5): "jack-8"}
    templates = templates_from(["paul", "panda", "jack-8", "jin"])
    pos = [1, 0]  # start on Row 1, Col 0 (an outer column above narrow Row 2)
    presses: list[str] = []

    def press(btn: str) -> None:
        presses.append(btn)
        r, c = pos
        ncols = GRID_ROWS[r][1]
        if btn == "right":
            pos[1] = (c + 1) % ncols
        elif btn == "left":
            pos[1] = (c - 1) % ncols
        elif btn == "down":
            if r == 1 and c in (0, 14):
                return  # blocked above narrow Row 2
            nr = (r + 1) % 3
            nc = min(c - 1, GRID_ROWS[nr][1] - 1) if (r == 1 and nr == 2) else min(c, GRID_ROWS[nr][1] - 1)
            pos[0], pos[1] = nr, max(0, nc)
        elif btn == "up":
            nr = (r - 1) % 3
            nc = min(c + 1, GRID_ROWS[nr][1] - 1) if (r == 2 and nr == 1) else min(c, GRID_ROWS[nr][1] - 1)
            pos[0], pos[1] = nr, max(0, nc)

    def grab() -> np.ndarray:
        label = names.get((pos[0], pos[1]))
        return _cursor_frame(pos[0], pos[1], label.upper() if label else None)

    monkeypatch.setattr("t8_agent.live.menu_automation.load_templates", lambda: templates)
    monkeypatch.setattr("t8_agent.live.menu_automation.time.sleep", lambda _s: None)
    sel = CharacterSelect(None, press, grab)
    assert sel.select("jack-8", 1, confirm=True) is True
    assert tuple(pos) == (2, 5)
    assert sel.known_cells.get("panda") == (1, 2)
    assert sel.known_cells.get("jack-8") == (2, 5)

    # Cached fast-path jump to "panda" should take far fewer presses than a full scan
    presses.clear()
    assert sel.select("panda", 1, confirm=True) is True
    assert tuple(pos) == (1, 2)
    assert len(presses) <= 10
