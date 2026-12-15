from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tomllib

import pytest

from t8_agent.moves.notation import parse_command
from t8_agent.sim.actions import SimAction


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_validate_moves():
    script_path = REPO_ROOT / "scripts" / "validate_moves.py"
    spec = importlib.util.spec_from_file_location("validate_moves", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["validate_moves"] = module
    spec.loader.exec_module(module)
    return module


validate_moves = _load_validate_moves()


@pytest.fixture(scope="module")
def jun_moves() -> dict[str, dict]:
    catalog_path = REPO_ROOT / "data" / "generated" / "full_move_catalog.json"
    document = json.loads(catalog_path.read_text(encoding="utf-8"))
    return {
        move["stable_id"]: move
        for move in document["moves"]
        if move["stable_id"].startswith("jun:")
    }


def test_pyproject_optional_extras():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    assert "pygame>=2.5" in extras["viz"]
    assert "ultralytics>=8.3" in extras["pose"]
    assert "pygame>=2.5" in extras["dev"]
    assert "pytest>=8.0" in extras["dev"]


@pytest.mark.parametrize("raw,stances,expected", [
    ("1", set(), True),
    ("df+1", set(), True),
    ("1,1+2", set(), True),
    ("f,F+2", set(), True),
    ("FC.df+1", set(), False),
    ("hFC.3+4", set(), False),
    ("ws1", set(), False),
    ("SS.2", set(), False),
    ("ss2", set(), False),
    ("H.2+3", set(), False),
    ("R.df+1+2", set(), False),
    ("GEN.1", {"GEN"}, False),
    ("GEN.???", {"GEN"}, False),
    ("b+1+3,P", set(), False),
])
def test_testable_backwards_compatibility(raw: str, stances: set[str], expected: bool):
    spec = parse_command(raw, stances)
    assert validate_moves.testable(spec) is expected
    assert validate_moves.testable(spec.to_dict()) is expected


def test_testable_rejects_empty_and_unparsed_commands():
    assert validate_moves.testable({"parser_status": "invalid", "steps": [], "requirements": []}) is False
    assert validate_moves.testable({"parser_status": "parsed", "steps": [], "requirements": []}) is False
    assert validate_moves.testable({
        "parser_status": "parsed",
        "steps": [{"raw": "?", "uncertain": True}],
        "requirements": [],
    }) is False


@pytest.mark.parametrize("move,raw,stances,expected", [
    ({"legal_state": {"posture": "standing"}}, "1,2", set(), "standing"),
    ({"legal_state": {"posture": "crouching"}}, "FC.df+1", set(), "crouching"),
    ({"legal_state": {"posture": "crouching"}}, "hFC.3+4", set(), "crouching"),
    ({"legal_state": {"posture": "crouching"}}, "df+1", set(), "crouching"),
    ({"legal_state": {"posture": "while_standing"}}, "ws1+2", set(), "while_standing"),
    ({"legal_state": {"posture": "standing", "requires_sidestep": True}}, "SS.2", set(), "sidestep"),
    ({"legal_state": {"posture": "standing", "requires_sidestep": True}}, "ss2", set(), "sidestep"),
    ({"legal_state": {"posture": "standing", "requires_heat": True}}, "H.2+3", set(), "heat"),
    # Unsupported single states
    ({"legal_state": {"posture": "standing", "requires_rage": True}}, "R.df+1+2", set(), None),
    ({"legal_state": {"posture": "standing", "stances": ["GEN"]}}, "GEN.1", {"GEN"}, None),
    ({"legal_state": {"posture": "standing"}}, "BT.1", {"BT"}, None),
    ({"legal_state": {"posture": "airborne"}}, "1", set(), None),
    ({"legal_state": {"posture": "standing", "requires_running": True}}, "f,f,F+3", set(), None),
    ({"legal_state": {"posture": "standing", "situations": ["BACK_TO_WALL"]}}, "(Back to wall).b,b,UB", set(), None),
    ({"legal_state": {"posture": "standing"}}, "b+1+3,P", set(), None),
    # Complex multi-requirement combinations
    ({"legal_state": {"posture": "standing", "requires_heat": True, "requires_sidestep": True}}, "H.SS.2", set(), None),
    ({"legal_state": {"posture": "while_standing", "requires_heat": True}}, "H.ws1,1+2", set(), None),
    ({"legal_state": {"posture": "crouching", "requires_heat": True}}, "H.FC.df+1", set(), None),
    ({"legal_state": {"posture": "standing", "requires_heat": True, "stances": ["GEN"]}}, "H.GEN.1,1+2", {"GEN"}, None),
])
def test_required_setup_state_synthetic(move: dict, raw: str, stances: set[str], expected: str | None):
    spec = parse_command(raw, stances)
    assert validate_moves.required_setup_state(move, spec) == expected
    assert validate_moves.required_setup_state(move, spec.to_dict()) == expected


def test_required_setup_state_rejects_unparsed_and_none():
    assert validate_moves.required_setup_state({}, None) is None
    uncertain = parse_command("GEN.???", {"GEN"})
    assert validate_moves.required_setup_state({"legal_state": {"posture": "standing"}}, uncertain) is None


def test_required_setup_state_on_real_jun_catalog_moves(jun_moves: dict[str, dict]):
    expected_by_id = {
        "jun:1": "standing",
        "jun:4": "heat",             # H.2+3
        "jun:97": "while_standing",  # ws1
        "jun:109": "while_standing", # ws1+2
        "jun:111": "sidestep",       # SS.2
        "jun:113": "sidestep",       # SS.1+2
        "jun:114": "crouching",      # FC.df+1
        "jun:136": "crouching",      # hFC.3+4
        "jun:141": "crouching",      # FC.db+1+2
        # Unsupported Jun moves
        "jun:2": None,               # H.GEN.1,1+2 (Heat + stance)
        "jun:3": None,               # H.f+1+2,P (Heat + parry)
        "jun:5": None,               # R.df+1+2 (Rage)
        "jun:117": None,             # (Back to wall).b,b,UB
        "jun:118": None,             # GEN.1 (stance)
        "jun:123": None,             # IZU.1 (stance)
        "jun:132": None,             # MIA.1 (stance)
        "jun:140": None,             # Back throw
        "jun:147": None,             # b+1+3,P (parry)
    }
    for stable_id, expected in expected_by_id.items():
        move = jun_moves[stable_id]
        assert validate_moves.required_setup_state(move, move["command"]) == expected, (
            f"{stable_id} ({move['command']['raw']}) expected {expected!r}"
        )

    standing_only = [
        sid for sid, move in jun_moves.items()
        if validate_moves.testable(move["command"])
    ]
    with_non_standing = [
        sid for sid, move in jun_moves.items()
        if validate_moves.required_setup_state(move, move["command"]) is not None
    ]
    assert set(standing_only) < set(with_non_standing)
    states_covered = {
        validate_moves.required_setup_state(jun_moves[sid], jun_moves[sid]["command"])
        for sid in with_non_standing
    }
    assert states_covered == {"standing", "crouching", "while_standing", "sidestep", "heat"}


def test_setup_actions_for_state_all_supported_states():
    valid_sim_actions = {action.value for action in SimAction}

    assert validate_moves.setup_actions_for_state("standing") == []

    crouch_seq = validate_moves.setup_actions_for_state("crouching")
    assert len(crouch_seq) == 1
    assert crouch_seq[0][0] == "crouch" and crouch_seq[0][1] > 0

    ws_seq = validate_moves.setup_actions_for_state("while_standing")
    assert [action for action, _ in ws_seq] == ["crouch", "stand"]
    assert all(duration > 0 for _, duration in ws_seq)

    ss_seq = validate_moves.setup_actions_for_state("sidestep")
    assert len(ss_seq) == 1
    assert ss_seq[0][0] == "sidestep_left" and ss_seq[0][1] > 0

    heat_seq = validate_moves.setup_actions_for_state("heat")
    assert [action for action, _ in heat_seq] == ["heat_burst", "neutral"]
    assert all(duration > 0 for _, duration in heat_seq)

    for state in ("standing", "crouching", "while_standing", "sidestep", "heat"):
        for action, duration in validate_moves.setup_actions_for_state(state):
            assert action in valid_sim_actions
            assert duration > 0


@pytest.mark.parametrize("bad_state", ["rage", "back_turned", "airborne", "stance", ""])
def test_setup_actions_for_state_rejects_unsupported(bad_state: str):
    with pytest.raises(ValueError, match="unsupported setup state"):
        validate_moves.setup_actions_for_state(bad_state)
