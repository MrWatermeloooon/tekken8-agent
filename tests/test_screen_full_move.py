"""The live screen observation fills exactly what --screen-observation training sees."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from t8_agent.live.hud_reader import HudReading
from t8_agent.live.move_recognizer import (
    JOINTS, LEVELS, SEQUENCE_CHANNELS, WINDOW, LiveMoveRecognizer, MovePrediction,
    Recognizer, TemporalRecognizer, features, normalize, sequence_features,
)
from t8_agent.live.own_state import (
    ObservedMoveState, OwnStateTracker, load_move_timings, screen_full_move_observation,
)
from t8_agent.vision.temporal import VisualEstimate

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT = REPO_ROOT / "include" / "t8_v2" / "full_move_contract.hpp"
BINDINGS = REPO_ROOT / "data" / "generated" / "full_combat_bindings.csv"


def screen_view_features() -> set[int]:
    """full_core::kScreenViewFeatures, read from the C++ contract."""
    match = re.search(r"kScreenViewFeatures\[\]\s*=\s*\{([^}]*)\}", CONTRACT.read_text(encoding="utf-8"))
    assert match, "kScreenViewFeatures not found in full_move_contract.hpp"
    return {int(value) for value in match.group(1).split(",")}


def estimate(**overrides) -> VisualEstimate:
    values = dict(p1_health_ratio=0.7, p2_health_ratio=0.4, p1_x=-0.5, p2_x=0.5, distance=1.3,
                  p1_velocity=0.2, p2_velocity=-0.3, p1_motion=0.5, p2_motion=0.5, p1_hit_event=True,
                  p2_hit_event=True, p1_attack_likelihood=0.9, p2_attack_likelihood=0.9)
    values.update(overrides)
    return VisualEstimate(**values)


def test_live_features_are_exactly_the_screen_view():
    allowed = screen_view_features()
    # Everything the live side can report, switched on across a few calls (every posture the pose
    # model reports for both fighters, a move in progress, the opponent in Rage): the filled
    # state features must be the training screen view, all of it.
    filled: set[int] = set()
    for (own_pose, opponent_pose), level in zip(
        (("standing", "crouching"), ("crouching", "standing"), ("airborne", "grounded"), ("grounded", "airborne")),
        LEVELS,
    ):
        observed = ObservedMoveState(busy=False, posture="standing", stance="IZU", heat=True, rage=True)
        hud = HudReading(p1_health=0.7, p1_recoverable=0.1, p2_health=0.2, p2_recoverable=0.15,
                         p1_heat=0.5 if own_pose in ("standing", "airborne") else 1.0, p2_heat=0.5)
        opp_move = MovePrediction(attacking=True, attack_prob=0.9, level=level, frames_to_hit=15.0)
        vector = screen_full_move_observation(estimate(p2_health_ratio=0.2), observed, player=1, own_character=3,
                                              opponent_character=31, stance_index=0, own_pose=own_pose,
                                              opponent_pose=opponent_pose, own_move=(True, 20.0),
                                              opponent_move=opp_move, hud=hud)
        new = {int(index) for index in np.flatnonzero(vector[:64])}
        assert new <= allowed, f"live fills features training never sees: {sorted(new - allowed)}"
        filled |= new
    assert filled == allowed, f"training sees features live never fills: {sorted(allowed - filled)}"


def test_pose_postures_and_own_move_land_where_the_simulator_puts_them():
    observed = ObservedMoveState(busy=False, posture="standing")
    vector = screen_full_move_observation(estimate(), observed, player=1, own_pose="airborne",
                                          opponent_pose="grounded", own_move=(True, 30.0))
    assert vector[10] == 1.0 and vector[8:14].sum() == 1.0, "own airborne"
    assert vector[17] == 1.0 and vector[14:20].sum() == 1.0, "opponent grounded"
    assert vector[58] == 1.0 and abs(vector[59] - 0.5) < 1e-6, "30 frames left of the own move"
    unknown = screen_full_move_observation(estimate(), ObservedMoveState(busy=False, posture="crouching"), player=1)
    assert unknown[9] == 1.0, "no pose: the tracker's posture"


def test_attack_cue_is_the_opponents_and_thresholded():
    observed = ObservedMoveState(busy=False, posture="standing")
    p1 = screen_full_move_observation(estimate(p1_attack_likelihood=0.0, p2_attack_likelihood=0.8), observed,
                                      player=1, attack_cue_threshold=0.5)
    p2 = screen_full_move_observation(estimate(p1_attack_likelihood=0.0, p2_attack_likelihood=0.8), observed,
                                      player=2, attack_cue_threshold=0.5)
    assert p1[50] == 1.0 and p2[50] == 0.0
    low = screen_full_move_observation(estimate(p2_attack_likelihood=0.3), observed, player=1, attack_cue_threshold=0.5)
    assert low[50] == 0.0


def test_noise_levels_are_appended_like_the_simulator():
    observed = OwnStateTracker(load_move_timings(BINDINGS, "jun")).observe(0.0, busy=False)
    vector = screen_full_move_observation(estimate(), observed, player=1, noise_levels=(0.25, 0.15, 4))
    assert vector.shape == (151,)
    # full_core::encode_noise_levels: sigma / 0.5, error / 0.3, latency / 10.
    assert np.allclose(vector[148:], [0.5, 0.5, 0.4])


def test_only_screen_checkpoints_may_drive_the_controller():
    from t8_agent.live import full_move
    source = Path(full_move.__file__).read_text(encoding="utf-8")
    assert 'contract.startswith("full-move-") and not contract.startswith("full-move-screen")' in source



def test_hud_fills_health_and_recoverable_health():
    hud = HudReading(p1_health=0.8, p1_recoverable=0.1, p2_health=0.6, p2_recoverable=0.2, p1_heat=1.0, p2_heat=0.0)
    vector = screen_full_move_observation(estimate(), ObservedMoveState(busy=False, posture="standing"), player=1, hud=hud)
    assert [round(float(v), 3) for v in vector[0:4]] == [0.8, 0.6, 0.1, 0.2]
    assert vector[26] == vector[27] == vector[28] == vector[31] == 0.0, "Heat is not read from the screen yet"


def test_opponent_move_prediction_fills_features_50_to_55():
    observed = ObservedMoveState(busy=False, posture="standing")
    for idx, level in enumerate(LEVELS):
        pred = MovePrediction(attacking=True, attack_prob=0.85, level=level, frames_to_hit=12.0)
        vec = screen_full_move_observation(estimate(), observed, player=1, opponent_move=pred)
        assert vec[50] == 1.0
        assert vec[51 + idx] == 1.0 and vec[51:55].sum() == 1.0
        assert abs(vec[55] - 12.0 / 30.0) < 1e-6
        assert vec[56] == 0.0 and vec[57] == 0.0
    idle = screen_full_move_observation(estimate(), observed, player=1, opponent_move=MovePrediction(attacking=False))
    assert np.all(idle[50:58] == 0.0)


def test_live_move_recognizer_buffers_and_predicts(tmp_path):
    import torch

    inputs = features(normalize(np.ones((WINDOW, JOINTS, 3), dtype=np.float32), True)).shape[0]
    model = Recognizer(inputs, dropout=0.0, hidden=32)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.attack.bias.fill_(4.0)      # sigmoid(4) > 0.98
        model.level.bias.copy_(torch.tensor([0.0, 0.0, 5.0, 0.0]))  # low
        model.timing.bias.fill_(0.5)      # 15 frames
    ckpt = tmp_path / "recognizer.pt"
    torch.save({
        "state": model.state_dict(),
        "mean": torch.zeros(inputs),
        "std": torch.ones(inputs),
        "inputs": inputs,
        "window": WINDOW,
        "levels": LEVELS,
    }, ckpt)

    rec = LiveMoveRecognizer(ckpt, threshold=0.5)
    kp = np.zeros((JOINTS, 3), dtype=np.float32)
    kp[:, 1] = np.linspace(100.0, 400.0, JOINTS)
    kp[:, 2] = 0.9
    # First WINDOW - 1 frames return idle (buffer warming up)
    for _ in range(WINDOW - 1):
        assert rec.update(kp, face_right=False).attacking is False
    pred = rec.update(kp, face_right=False)
    assert pred.attacking is True
    assert pred.attack_prob > 0.95
    assert pred.level == "low"
    assert abs(pred.frames_to_hit - 15.0) < 1e-3

    rec.reset_round()
    assert rec.update(kp, face_right=True).attacking is False

    # Also verify real models/move_recognizer.pt loads cleanly if present on disk
    real_model = REPO_ROOT / "models" / "move_recognizer.pt"
    if real_model.exists():
        real_rec = LiveMoveRecognizer(real_model)
        for _ in range(WINDOW):
            out = real_rec.update(kp, face_right=False)
        assert 0.0 <= out.attack_prob <= 1.0 and out.frames_to_hit >= 0.0


def test_live_move_recognizer_tcn_buffers_and_predicts(tmp_path):
    import torch

    raw_seq = np.ones((WINDOW, JOINTS, 3), dtype=np.float32)
    assert sequence_features(raw_seq, face_right=True).shape == (SEQUENCE_CHANNELS, WINDOW)
    model = TemporalRecognizer(SEQUENCE_CHANNELS, dropout=0.0, hidden=32)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.attack.bias.fill_(4.0)
        model.level.bias.copy_(torch.tensor([0.0, 5.0, 0.0, 0.0]))  # mid
        model.timing.bias.fill_(0.4)  # 12 frames
    ckpt = tmp_path / "recognizer_tcn.pt"
    torch.save({
        "arch": "tcn",
        "hidden": 32,
        "channels": SEQUENCE_CHANNELS,
        "inputs": SEQUENCE_CHANNELS,
        "state": model.state_dict(),
        "mean": torch.zeros(SEQUENCE_CHANNELS),
        "std": torch.ones(SEQUENCE_CHANNELS),
        "window": WINDOW,
        "levels": LEVELS,
    }, ckpt)

    rec = LiveMoveRecognizer(ckpt, threshold=0.5)
    kp = np.zeros((JOINTS, 3), dtype=np.float32)
    kp[:, 1] = np.linspace(100.0, 400.0, JOINTS)
    kp[:, 2] = 0.9
    for _ in range(WINDOW - 1):
        assert rec.update(kp, face_right=False).attacking is False
    pred = rec.update(kp, face_right=False)
    assert pred.attacking is True
    assert pred.level == "mid"
    assert abs(pred.frames_to_hit - 12.0) < 1e-3


def _parse_int_const(source: str, name: str) -> int:
    match = re.search(rf"constexpr\s+int\s+{name}\s*=\s*(\d+)\s*;", source)
    assert match, f"{name} not found in full_move_contract.hpp"
    return int(match.group(1))


def test_screen_observation_contracts_cover_all_four_variants():
    source = CONTRACT.read_text(encoding="utf-8")

    # Parse memory & noise dimensions from the C++ contract and verify full_move_observation_size.
    slots = _parse_int_const(source, "kMemorySlots")
    slot_features = _parse_int_const(source, "kMemorySlotFeatures")
    traces = _parse_int_const(source, "kMemoryTraces")
    noise_features = _parse_int_const(source, "kFullMoveNoiseFeatures")
    memory_features = 2 * (slots * slot_features + traces)
    assert memory_features == 90
    assert noise_features == 3

    base_obs_match = re.search(r"static_assert\(kFullMoveMemoryObservationSize\s*==\s*(\d+)", source)
    assert base_obs_match, "kFullMoveMemoryObservationSize static_assert not found"
    memory_obs_size = int(base_obs_match.group(1))
    base_obs_size = memory_obs_size - memory_features
    assert base_obs_size == 148

    assert re.search(
        r"full_move_observation_size\(bool\s+memory,\s*bool\s+noise\)\s*\{\s*"
        r"return\s+kFullMoveObservationSize\s*\+\s*\(memory\s*\?\s*kFullMoveMemoryFeatures\s*:\s*0\)\s*\+\s*"
        r"\(noise\s*\?\s*kFullMoveNoiseFeatures\s*:\s*0\);",
        source,
    ), "full_move_observation_size formula changed unexpectedly"

    fn_match = re.search(
        r"full_move_observation_contract\(bool\s+memory,\s*bool\s+noise,\s*bool\s+screen\s*=\s*false\)\s*\{(.*?)\n\}",
        source,
        re.DOTALL,
    )
    assert fn_match, "full_move_observation_contract not found"
    fn_body = fn_match.group(1)

    screen_branch_match = re.search(
        r"if\s*\(screen\)\s*\{(.*?)\}",
        fn_body,
        re.DOTALL,
    )
    assert screen_branch_match, "if (screen) branch not found in full_move_observation_contract"
    screen_branch = screen_branch_match.group(1)

    mem_branch_match = re.search(
        r'if\s*\(memory\)\s*return\s+noise\s*\?\s*"([^"]+)"\s*:\s*"([^"]+)"\s*;',
        screen_branch,
    )
    assert mem_branch_match, "screen && memory branch not found"
    non_mem_branch_match = re.search(
        r'(?<!\))\s+return\s+noise\s*\?\s*"([^"]+)"\s*:\s*"([^"]+)"\s*;',
        screen_branch.replace(mem_branch_match.group(0), ""),
    )
    assert non_mem_branch_match, "screen && !memory branch not found"

    actual = {
        (False, False): non_mem_branch_match.group(2),
        (False, True): non_mem_branch_match.group(1),
        (True, False): mem_branch_match.group(2),
        (True, True): mem_branch_match.group(1),
    }

    expected = [
        (False, False, 148, "full-move-screen-148-v5"),
        (False, True, 151, "full-move-screen-noise-151-v5"),
        (True, False, 238, "full-move-screen-memory-238-v5"),
        (True, True, 241, "full-move-screen-noise-m-241-v5"),
    ]
    for memory, noise, size, contract_name in expected:
        computed_size = base_obs_size + (memory_features if memory else 0) + (noise_features if noise else 0)
        assert computed_size == size
        assert actual[(memory, noise)] == contract_name
        assert len(contract_name) < 32, f"{contract_name} exceeds 32-byte .t8ppo contract header limit"
        assert contract_name.startswith("full-move-screen")
        assert ("noise" in contract_name) == noise
        assert f"-{size}-v5" in contract_name


def test_screen_memory_view_mask_is_consistent_with_memory_layout():
    source = CONTRACT.read_text(encoding="utf-8")

    # CUDA-safe helpers and backwards-compatible apply_screen_view signature.
    assert re.search(r"T8_FULL_HD\s+constexpr\s+bool\s+screen_view_memory_feature\(int\s+index\)", source)
    assert re.search(r"T8_FULL_HD\s+inline\s+void\s+apply_screen_memory_view\(float\*\s+memory_out\)", source)
    assert re.search(r"T8_FULL_HD\s+inline\s+void\s+apply_screen_view\(float\*\s+out,\s*bool\s+memory\s*=\s*false\)", source)

    # apply_screen_memory_view loops over all kFullMoveMemoryFeatures and apply_screen_view delegates when memory=true.
    mem_view_match = re.search(
        r"apply_screen_memory_view\(float\*\s+memory_out\)\s*\{(.*?)\n\}",
        source,
        re.DOTALL,
    )
    assert mem_view_match
    assert "kFullMoveMemoryFeatures" in mem_view_match.group(1)
    assert "screen_view_memory_feature(index)" in mem_view_match.group(1)

    screen_view_match = re.search(
        r"apply_screen_view\(float\*\s+out,\s*bool\s+memory\s*=\s*false\)\s*\{(.*?)\n\}",
        source,
        re.DOTALL,
    )
    assert screen_view_match
    assert "if (memory) apply_screen_memory_view(out + kFullMoveObservationSize);" in screen_view_match.group(1)

    # Verify the predicate keeps hit levels (0..3), age (9), and non-guard habit traces (0, 1, 2, 4),
    # while zeroing no-hit level (4), outcomes (5..8), and guarding/blockstun trace (3).
    pred_match = re.search(
        r"screen_view_memory_feature\(int\s+index\)\s*\{(.*?)\n\}",
        source,
        re.DOTALL,
    )
    assert pred_match
    pred_body = pred_match.group(1)
    assert "kFullMoveMemoryFeatures" in pred_body
    assert "kMemoryFighterFeatures" in pred_body
    assert "(feat >= 0 && feat <= 3) || feat == 9" in pred_body
    assert "trace == 0 || trace == 1 || trace == 2 || trace == 4" in pred_body
