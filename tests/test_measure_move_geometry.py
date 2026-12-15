from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from t8_agent.moves.provenance import PROVENANCE_FIELDS, load_measurements, provenance_issues

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


measurer = _load_module("measure_move_geometry", REPO_ROOT / "scripts" / "measure_move_geometry.py")
exporter = _load_module("export_full_combat_bindings", REPO_ROOT / "tools" / "export_full_combat_bindings.py")


def _synthetic_move(true_range: float, pushback: float = 0.0, travel: float = 0.0):
    def try_at_distance(target_dist: float) -> tuple[bool, float, float]:
        connected = target_dist <= true_range
        end_dist = target_dist + pushback if connected else max(0.0, target_dist - travel)
        return connected, target_dist, end_dist

    return try_at_distance


@pytest.mark.parametrize("true_range", [1.45, 2.80])
def test_probe_max_range_accuracy_on_synthetic_moves(true_range: float):
    tolerance = 0.08
    measured = measurer.probe_max_range(
        _synthetic_move(true_range),
        min_dist=0.8,
        max_dist=4.5,
        tolerance=tolerance,
        max_steps=8,
    )
    assert measured is not None
    assert measured <= true_range
    assert abs(measured - true_range) <= tolerance


def test_probe_max_range_never_connects_returns_none():
    calls = []

    def try_at_distance(target_dist: float) -> tuple[bool, float, float]:
        calls.append(target_dist)
        return _synthetic_move(0.60)(target_dist)

    measured = measurer.probe_max_range(try_at_distance, min_dist=0.8, max_dist=4.5)
    assert measured is None
    assert len(calls) == 1


def test_probe_max_range_always_connects_returns_max_dist():
    calls = []

    def try_at_distance(target_dist: float) -> tuple[bool, float, float]:
        calls.append(target_dist)
        return _synthetic_move(4.60)(target_dist)

    measured = measurer.probe_max_range(try_at_distance, min_dist=0.8, max_dist=4.5)
    assert measured == pytest.approx(4.50)
    assert len(calls) == 2


def test_probe_max_range_handles_noisy_start_distance_and_edge_bounds():
    def noisy_try(target_dist: float) -> tuple[bool, float, float]:
        actual = target_dist + 0.02
        return actual <= 2.10, actual, actual

    measured = measurer.probe_max_range(noisy_try, min_dist=0.8, max_dist=4.5, tolerance=0.08, max_steps=8)
    assert measured is not None
    assert measured <= 2.10
    assert abs(measured - 2.10) <= 0.08

    assert measurer.probe_max_range(_synthetic_move(2.0), max_steps=0) is None
    assert measurer.probe_max_range(_synthetic_move(2.0), min_dist=3.0, max_dist=2.0) is None


@pytest.mark.parametrize("max_steps", [1, 4])
def test_probe_max_range_enforces_max_steps(max_steps: int):
    calls = []

    def try_at_distance(target_dist: float) -> tuple[bool, float, float]:
        calls.append(target_dist)
        return _synthetic_move(2.15)(target_dist)

    measured = measurer.probe_max_range(
        try_at_distance,
        min_dist=0.8,
        max_dist=4.5,
        tolerance=0.01,
        max_steps=max_steps,
    )
    assert measured is not None
    assert len(calls) <= max_steps


def test_measure_move_geometry_computes_range_pushback_and_travel():
    result = measurer.measure_move_geometry(
        _synthetic_move(true_range=2.15, pushback=0.42, travel=0.28),
        min_dist=0.8,
        max_dist=4.5,
        tolerance=0.08,
        max_steps=8,
    )
    assert result["range"] is not None
    assert abs(result["range"] - 2.15) <= 0.08
    assert result["pushback"] == pytest.approx(0.42)
    assert result["travel"] == pytest.approx(0.28)


def test_measure_move_geometry_clamps_negative_deltas_and_handles_missing_trials():
    # Always connects -> no whiff trials, so travel is None.
    always_hits = measurer.measure_move_geometry(
        _synthetic_move(true_range=5.0, pushback=0.35, travel=0.20),
        min_dist=0.8,
        max_dist=4.5,
    )
    assert always_hits == {"range": 4.5, "pushback": 0.35, "travel": None}

    # Never connects -> no hit trials, so range and pushback are None, travel is still measured.
    never_hits = measurer.measure_move_geometry(
        _synthetic_move(true_range=0.5, pushback=0.35, travel=0.19),
        min_dist=0.8,
        max_dist=4.5,
    )
    assert never_hits == {"range": None, "pushback": None, "travel": 0.19}

    # Fighter pulls opponent in on hit (end < start) and steps back on whiff (end > start) -> clamped to 0.0.
    def reverse_motion(target_dist: float) -> tuple[bool, float, float]:
        if target_dist <= 1.8:
            return True, target_dist, target_dist - 0.15
        return False, target_dist, target_dist + 0.10

    clamped = measurer.measure_move_geometry(reverse_motion, min_dist=0.8, max_dist=4.5)
    assert clamped["range"] is not None
    assert clamped["pushback"] == 0.0
    assert clamped["travel"] == 0.0


def test_measure_move_geometry_uses_median_against_outlier():
    trial_index = {"n": 0}

    def noisy_pushback(target_dist: float) -> tuple[bool, float, float]:
        trial_index["n"] += 1
        connected = target_dist <= 2.5
        if connected:
            # First hit has a wild outlier pushback; remaining hits are 0.30.
            pb = 2.50 if trial_index["n"] == 1 else 0.30
            return True, target_dist, target_dist + pb
        return False, target_dist, target_dist - 0.22

    result = measurer.measure_move_geometry(noisy_pushback, min_dist=0.8, max_dist=4.5)
    assert result["pushback"] == pytest.approx(0.30)
    assert result["travel"] == pytest.approx(0.22)


def test_build_measurement_entry_validates_provenance_and_omits_none():
    entry = measurer.build_measurement_entry(
        {"range": 1.456, "pushback": None, "travel": 0.123},
        patch="3.02.02",
        recorded_at="2026-12-15",
    )
    assert entry["range"] == 1.46
    assert entry["travel"] == 0.12
    assert "pushback" not in entry
    assert provenance_issues(entry["provenance"]) == []
    assert set(entry["provenance"]) == set(PROVENANCE_FIELDS)
    assert entry["provenance"]["method"] == "practice_mode"
    assert entry["provenance"]["reviewer"] == "auto_measurer"

    with pytest.raises(ValueError, match="incomplete provenance"):
        measurer.build_measurement_entry({"range": 1.2}, patch="3.02.02", recorded_at="not-a-date")

    with pytest.raises(ValueError, match="incomplete provenance"):
        measurer.build_measurement_entry({"range": 1.2}, patch="", recorded_at="2026-12-15")


def test_write_measurements_yaml_round_trips_through_provenance_and_exporter(tmp_path):
    path = tmp_path / "measurements" / "jun.yaml"
    updates = {
        "jun:6": measurer.build_measurement_entry(
            {"range": 1.45, "pushback": 0.32, "travel": 0.14},
            patch="3.02.02",
            recorded_at="2026-12-15",
        ),
        "jun:43": measurer.build_measurement_entry(
            {"range": 2.80, "pushback": 0.55, "travel": None},
            patch="3.02.02",
            recorded_at="2026-12-15",
            reviewer="custom_reviewer",
        ),
    }

    written = measurer.write_measurements_yaml(path, {}, updates)
    assert path.exists()
    assert set(written["moves"]) == {"jun:6", "jun:43"}

    loaded = load_measurements(path)
    assert loaded.issues == ()
    assert loaded.stale == frozenset()
    assert loaded.values == {
        "jun:6": {"range": 1.45, "pushback": 0.32, "travel": 0.14},
        "jun:43": {"range": 2.8, "pushback": 0.55},
    }
    assert loaded.provenance["jun:6"]["range"]["patch"] == "3.02.02"
    assert loaded.provenance["jun:6"]["range"]["method"] == "practice_mode"
    assert loaded.provenance["jun:43"]["pushback"]["reviewer"] == "custom_reviewer"

    # Must match export_full_combat_bindings.load_measurements exactly.
    assert exporter.load_measurements(path) == loaded.values


def test_write_measurements_yaml_merges_existing_entries_and_clears_stale(tmp_path):
    path = tmp_path / "jun.yaml"
    old_prov = {
        "patch": "2.01.01",
        "recorded_at": "2026-09-30",
        "method": "video_frame_count",
        "confidence": "high",
        "reviewer": "human",
        "review_status": "peer_reviewed",
    }
    existing = {
        "moves": {
            "jun:6": {
                "provenance": old_prov,
                "active_frames": 3,
                "range": 1.20,
                "stale": "source changed",
            },
            "jun:10": {
                "provenance": old_prov,
                "range": 1.90,
            },
        }
    }
    updates = {
        "jun:6": measurer.build_measurement_entry(
            {"range": 1.48, "pushback": 0.30, "travel": 0.11},
            patch="3.02.02",
            recorded_at="2026-12-15",
        ),
    }

    measurer.write_measurements_yaml(path, existing, updates)
    loaded = load_measurements(path)
    assert loaded.issues == ()
    assert loaded.stale == frozenset()
    assert loaded.values == {
        "jun:6": {"active_frames": 3, "range": 1.48, "pushback": 0.30, "travel": 0.11},
        "jun:10": {"range": 1.90},
    }
    # Old field retains its original provenance; new fields get the new provenance.
    assert loaded.provenance["jun:6"]["active_frames"]["method"] == "video_frame_count"
    assert loaded.provenance["jun:6"]["active_frames"]["reviewer"] == "human"
    assert loaded.provenance["jun:6"]["range"]["method"] == "practice_mode"
    assert loaded.provenance["jun:6"]["range"]["patch"] == "3.02.02"
    assert loaded.provenance["jun:10"]["range"]["patch"] == "2.01.01"


def test_write_measurements_yaml_preserves_inherited_provenance_on_partial_field_mapping(tmp_path):
    path = tmp_path / "jun.yaml"
    old_prov = {
        "patch": "2.01.01",
        "recorded_at": "2026-09-30",
        "method": "video_frame_count",
        "confidence": "high",
        "reviewer": "human",
        "review_status": "peer_reviewed",
    }
    existing = {
        "moves": {
            "jun:6": {
                "provenance": old_prov,
                # Partial field-level mapping: overrides only confidence, inherits the rest from old_prov.
                "active_frames": {"value": 4, "confidence": "low"},
            }
        }
    }
    updates = {
        "jun:6": measurer.build_measurement_entry(
            {"range": 1.50, "pushback": 0.25, "travel": 0.10},
            patch="3.02.02",
            recorded_at="2026-12-15",
        ),
    }

    measurer.write_measurements_yaml(path, existing, updates)
    loaded = load_measurements(path)
    assert loaded.issues == ()
    assert loaded.values == {
        "jun:6": {"active_frames": 4, "range": 1.50, "pushback": 0.25, "travel": 0.10},
    }
    af_prov = loaded.provenance["jun:6"]["active_frames"]
    assert af_prov == {**old_prov, "confidence": "low"}
    assert loaded.provenance["jun:6"]["range"]["patch"] == "3.02.02"
    assert loaded.provenance["jun:6"]["range"]["method"] == "practice_mode"
