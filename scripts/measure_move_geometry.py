"""Automated Practice-mode move geometry measurer.

    python scripts/measure_move_geometry.py --character jun [--moves jun:6,jun:43] [--limit N]
                                            [--patch 3.02.02] [--write] [--dry-run]

Offline Practice mode only. Setup: the character as P1, the dummy standing, the Practice info
panel visible (Distance from Opponent, Damage), your own controller unplugged; the virtual pad
claims the game itself. Esc stops at once.

For each move, a bracketed binary search probes distances in ``[--min-dist, --max-dist]`` to
measure:
  * ``range``: maximum starting distance (m) at which the move connects;
  * ``pushback``: median ``max(0.0, end_dist - start_dist)`` across connecting trials;
  * ``travel``: median ``max(0.0, start_dist - end_dist)`` across whiff trials.

With ``--write`` (and without ``--dry-run``), results are merged into
``data/measurements/<character>.yaml`` with complete provenance compliant with
``t8_agent.moves.provenance`` and ``tools/export_full_combat_bindings.py``.
"""
from __future__ import annotations

import argparse
from datetime import date
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Callable, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from t8_agent.moves.provenance import PROVENANCE_FIELDS, require_provenance  # noqa: E402

GEOMETRY_FIELDS = ("range", "pushback", "travel")


def probe_max_range(
    try_at_distance: Callable[[float], tuple[bool, float, float]],
    *,
    min_dist: float = 0.8,
    max_dist: float = 4.5,
    tolerance: float = 0.08,
    max_steps: int = 8,
) -> float | None:
    """Bracketed binary search for the maximum distance (m) at which a move connects.

    Calls ``try_at_distance(target_dist) -> (connected, start_dist, end_dist)`` and returns the
    highest connecting ``start_dist`` rounded to 2 decimals, or ``None`` if the move never
    connects within ``[min_dist, max_dist]``.
    """
    if max_steps <= 0 or min_dist > max_dist:
        return None

    connected, start_dist, _ = try_at_distance(min_dist)
    steps = 1
    if not connected:
        return None

    best_hit = float(start_dist)
    lo = float(start_dist)
    hi = float(max_dist)

    if steps >= max_steps or (hi - lo) <= tolerance:
        return round(best_hit, 2)

    connected, start_dist, _ = try_at_distance(max_dist)
    steps += 1
    if connected:
        best_hit = max(best_hit, float(start_dist))
        return round(best_hit, 2)
    actual = float(start_dist)
    if lo < actual < hi:
        hi = actual

    while steps < max_steps and (hi - lo) > tolerance:
        mid = (lo + hi) / 2.0
        connected, start_dist, _ = try_at_distance(mid)
        steps += 1
        actual = float(start_dist)
        if connected:
            best_hit = max(best_hit, actual)
            lo = actual if actual > lo else mid
        else:
            hi = actual if lo < actual < hi else mid

    return round(best_hit, 2)


def measure_move_geometry(
    try_at_distance: Callable[[float], tuple[bool, float, float]],
    *,
    min_dist: float = 0.8,
    max_dist: float = 4.5,
    tolerance: float = 0.08,
    max_steps: int = 8,
) -> dict[str, float | None]:
    """Measure ``range``, ``pushback``, and ``travel`` from distance probe trials.

    * ``range``: maximum connecting distance (m), or ``None`` if the move never connects.
    * ``pushback``: median ``max(0.0, end_dist - start_dist)`` on connecting trials, or ``None``.
    * ``travel``: median ``max(0.0, start_dist - end_dist)`` on whiff trials, or ``None``.
    """
    pushbacks: list[float] = []
    travels: list[float] = []

    def recorded_try(target_dist: float) -> tuple[bool, float, float]:
        connected, start_dist, end_dist = try_at_distance(target_dist)
        if (
            start_dist is not None
            and end_dist is not None
            and math.isfinite(start_dist)
            and math.isfinite(end_dist)
        ):
            if connected:
                pushbacks.append(max(0.0, float(end_dist) - float(start_dist)))
            else:
                travels.append(max(0.0, float(start_dist) - float(end_dist)))
        return connected, start_dist, end_dist

    max_range = probe_max_range(
        recorded_try,
        min_dist=min_dist,
        max_dist=max_dist,
        tolerance=tolerance,
        max_steps=max_steps,
    )
    pushback = round(float(statistics.median(pushbacks)), 2) if pushbacks else None
    travel = round(float(statistics.median(travels)), 2) if travels else None
    return {
        "range": max_range,
        "pushback": pushback,
        "travel": travel,
    }


def build_measurement_entry(
    measured: Mapping[str, Any],
    *,
    patch: str,
    recorded_at: str,
    reviewer: str = "auto_measurer",
    confidence: str = "medium",
    method: str = "practice_mode",
    review_status: str = "unreviewed",
) -> dict[str, Any]:
    """Build a provenance-compliant move entry for ``data/measurements/<slug>.yaml``."""
    provenance = require_provenance(
        {
            "patch": patch,
            "recorded_at": recorded_at,
            "method": method,
            "confidence": confidence,
            "reviewer": reviewer,
            "review_status": review_status,
        },
        context="measurement entry",
    )
    entry: dict[str, Any] = {"provenance": provenance}
    for key in GEOMETRY_FIELDS:
        value = measured.get(key)
        if value is not None:
            entry[key] = round(float(value), 2)
    return entry


def _merge_move_entry(
    old_entry: Mapping[str, Any] | None,
    new_entry: Mapping[str, Any],
    file_provenance: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge an updated measurement entry onto an existing move entry without losing provenance."""
    if not old_entry:
        return dict(new_entry)

    old_dict = dict(old_entry)
    old_dict.pop("stale", None)
    old_prov = {**dict(file_provenance or {}), **dict(old_dict.pop("provenance", None) or {})}
    new_prov = dict(new_entry.get("provenance") or {})

    merged: dict[str, Any] = {"provenance": new_prov} if new_prov else {}
    for field, raw in old_dict.items():
        if field in new_entry:
            continue
        if isinstance(raw, Mapping):
            if old_prov and old_prov != new_prov:
                merged[field] = {
                    **{key: old_prov[key] for key in PROVENANCE_FIELDS if key in old_prov},
                    **dict(raw),
                }
            else:
                merged[field] = dict(raw)
        elif old_prov and old_prov != new_prov:
            merged[field] = {
                "value": raw,
                **{key: old_prov[key] for key in PROVENANCE_FIELDS if key in old_prov},
            }
        else:
            merged[field] = raw

    for field, raw in new_entry.items():
        if field == "provenance":
            continue
        merged[field] = raw
    return merged


def write_measurements_yaml(
    path: Path,
    existing: Mapping[str, Any] | None,
    updates: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Merge ``updates`` into ``existing`` measurement document and write YAML to ``path``."""
    base = dict(existing or {})
    file_provenance = dict(base.get("provenance") or {})
    moves: dict[str, Any] = {
        str(stable_id): dict(entry or {})
        for stable_id, entry in (base.get("moves") or {}).items()
    }
    for stable_id, entry in updates.items():
        stable_id_str = str(stable_id)
        if not any(key in entry for key in GEOMETRY_FIELDS):
            continue
        moves[stable_id_str] = _merge_move_entry(moves.get(stable_id_str), entry, file_provenance)

    document: dict[str, Any] = {}
    if file_provenance:
        document["provenance"] = file_provenance
    document["moves"] = {key: moves[key] for key in sorted(moves)}

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return document


def _walk_to_distance(
    controller,
    camera,
    distance_reader,
    target_dist: float,
    stop: Callable[[], bool],
    *,
    hold_fn,
    readable_fn,
    tolerance: float = 0.06,
    max_adjustments: int = 12,
) -> float | None:
    """Walk P1 forward or backward until the Practice distance readout is near ``target_dist``."""
    current = readable_fn(camera, distance_reader)
    for _ in range(max_adjustments):
        if current is None or stop():
            return current
        diff = target_dist - current
        if abs(diff) <= tolerance:
            return current
        duration = min(0.6, max(0.08, abs(diff) * 0.45))
        action = "walk_back" if diff > 0 else "walk_forward"
        hold_fn(controller, action, duration, stop)
        time.sleep(0.15)
        current = readable_fn(camera, distance_reader)
    return current


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--character", required=True, help="character slug (e.g. jun)")
    parser.add_argument("--moves", help="comma-separated stable IDs (default: all testable standing moves)")
    parser.add_argument("--limit", type=int, default=0, help="maximum number of moves to measure (0 = all)")
    parser.add_argument("--patch", default="3.02.02", help="in-game patch version for provenance")
    parser.add_argument("--reviewer", default="auto_measurer", help="reviewer field for provenance")
    parser.add_argument("--delay", type=float, default=8.0, help="seconds to switch to Tekken first")
    parser.add_argument("--min-dist", type=float, default=0.8, help="minimum probe distance (m)")
    parser.add_argument("--max-dist", type=float, default=4.5, help="maximum probe distance (m)")
    parser.add_argument("--tolerance", type=float, default=0.08, help="binary search tolerance (m)")
    parser.add_argument("--max-steps", type=int, default=8, help="maximum probe trials per move")
    parser.add_argument("--catalog", type=Path, default=REPO_ROOT / "data" / "generated" / "full_move_catalog.json")
    parser.add_argument("--output", type=Path, default=None, help="override output YAML path")
    parser.add_argument("--write", action="store_true", help="write measurements to data/measurements/<character>.yaml")
    parser.add_argument("--dry-run", action="store_true", help="print measured updates without writing YAML")
    args = parser.parse_args()

    # Lazy imports so unit tests can import core logic without DXcam/ViGEmBus/keyboard.
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import dxcam
    import keyboard
    from auto_calibrate_distance import claim_game, hold, readable
    from validate_moves import perform, read_panel, testable
    from t8_agent.io.controller_backend import VGamepadInputBackend
    from t8_agent.live.practice_readout import PracticeDistanceReader, PracticeLineReader
    from t8_agent.moves.candidates import build_candidate_table
    from t8_agent.moves.catalog import load_compiled_catalog

    catalog = load_compiled_catalog(args.catalog)
    moves_by_id = {move["stable_id"]: move for move in catalog.moves}
    table = build_candidate_table(catalog, args.character)
    chosen = {item.strip() for item in args.moves.split(",") if item.strip()} if args.moves else None
    indices = [
        i
        for i, command in enumerate(table.commands)
        if not table.is_universal(i)
        and command is not None
        and testable(command)
        and (chosen is None or table.stable_ids[i] in chosen)
    ]
    if args.limit:
        indices = indices[: args.limit]

    camera = dxcam.create(output_idx=0)
    distance_reader = PracticeDistanceReader()
    line_reader = PracticeLineReader()
    controller = VGamepadInputBackend(facing=1, tap_seconds=0.035, asynchronous=True, hold_timeout=0.25)
    stop = lambda: keyboard.is_pressed("esc")  # noqa: E731

    recorded_at = date.today().isoformat()
    updates: dict[str, dict[str, Any]] = {}

    try:
        print(f"{len(indices)} moves to measure; starting in {args.delay:.0f} s: switch to Tekken (Esc stops)", flush=True)
        time.sleep(args.delay)
        if not claim_game(controller, camera, distance_reader):
            print("could not get back to the fight: close the menu by hand and run again", flush=True)
            return 1

        try:
            for count, index in enumerate(indices, 1):
                if stop():
                    raise KeyboardInterrupt
                stable_id = table.stable_ids[index]
                move = moves_by_id.get(stable_id) or moves_by_id.get(stable_id.split("~")[0])
                if move is None:
                    print(f"[{count}/{len(indices)}] {stable_id}: no catalog data, skipped", flush=True)
                    continue
                damages = [float(value) for value in (move.get("damage") or [])]

                def try_at_distance(target_dist: float) -> tuple[bool, float, float]:
                    if stop():
                        raise KeyboardInterrupt
                    controller.press_practice_restart()
                    time.sleep(2.0)
                    start_dist = _walk_to_distance(
                        controller,
                        camera,
                        distance_reader,
                        target_dist,
                        stop,
                        hold_fn=hold,
                        readable_fn=readable,
                    )
                    if stop():
                        raise KeyboardInterrupt
                    if start_dist is None:
                        return False, target_dist, float("nan")
                    sent = perform(controller, table, index, stop)
                    if stop():
                        raise KeyboardInterrupt
                    if not sent:
                        return False, start_dist, float("nan")
                    time.sleep(0.3)
                    reading = read_panel(camera, line_reader)
                    shown_damage = reading.get("damage")
                    connected = shown_damage is not None and (
                        not damages or any(abs(v - shown_damage) < 0.5 for v in damages)
                    )
                    end_dist = readable(camera, distance_reader)
                    if end_dist is None:
                        end_dist = float("nan")
                    return connected, start_dist, end_dist

                measured = measure_move_geometry(
                    try_at_distance,
                    min_dist=args.min_dist,
                    max_dist=args.max_dist,
                    tolerance=args.tolerance,
                    max_steps=args.max_steps,
                )
                entry = build_measurement_entry(
                    measured,
                    patch=args.patch,
                    recorded_at=recorded_at,
                    reviewer=args.reviewer,
                )
                updates[stable_id] = entry
                print(
                    f"[{count}/{len(indices)}] {stable_id:9} {move['command']['raw']:<14} "
                    f"range={measured['range']} pushback={measured['pushback']} travel={measured['travel']}",
                    flush=True,
                )
        except KeyboardInterrupt:
            print("stopped", flush=True)
    finally:
        controller.release_all()
        controller.close()

    output_path = args.output or (REPO_ROOT / "data" / "measurements" / f"{args.character}.yaml")
    if args.dry_run:
        print(yaml.safe_dump({"moves": updates}, sort_keys=False))
    elif args.write and updates:
        existing = (
            yaml.safe_load(output_path.read_text(encoding="utf-8")) or {}
            if output_path.exists()
            else {}
        )
        write_measurements_yaml(output_path, existing, updates)
        print(f"updated {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
