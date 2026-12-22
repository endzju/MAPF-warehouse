import json

import pytest

from simulation.config_manager import config_manager
from utils.enums import SimulationStatus
from web import config_form
from web.config_form import (
    network_files,
    network_folders,
    parse_form,
    save_form,
    warehouse_choices,
)


def _current_form() -> dict:
    data = config_manager.as_dict()
    return {
        "warehouse_path": data["WAREHOUSE_PATH"],
        "network_folder": data["NEURAL_NETWORK_FOLDER"],
        "network_file": data["NEURAL_NETWORK_FILE"],
        "max_robots": data["MAX_ROBOTS"],
        "placement": data["PLACEMENT_STRATEGY"],
        "move_time": data["MOVE_TIME"],
        "wait_time": data["WAIT_TIME"],
        "enter_time": data["TIME_TO_ENTER"],
        "leave_time": data["TIME_TO_LEAVE"],
        "base_shelf": data["BASE_SHELL_INTERACTION_TIME"],
        "per_level": data["PER_LEVEL_SHELL_INTERACTION_TIME"],
    }


def test_server_disk_lists_warehouse_and_network_files():
    assert "warehouse_20x20.json" in warehouse_choices()
    assert all("/" not in name and "\\" not in name for name in warehouse_choices())
    folders = network_folders()
    assert config_manager.neural_network_folder in folders
    assert config_manager.neural_network_file in network_files(
        config_manager.neural_network_folder
    )


def test_parse_form_accepts_the_saved_config():
    parsed = parse_form(_current_form())
    assert parsed["WAREHOUSE_PATH"] == "maps/warehouse_20x20.json"


def test_parse_form_accepts_a_map_file_name():
    values = _current_form()
    values["warehouse_path"] = "warehouse_20x20.json"
    parsed = parse_form(values)
    assert parsed["WAREHOUSE_PATH"] == "maps/warehouse_20x20.json"
    assert parsed["MAX_ROBOTS"] == config_manager.max_robots
    assert "TICK_TIME" not in parsed
    assert "TRAINING_GRID_SIZE" not in parsed


def test_parse_form_rejects_a_missing_server_file():
    values = _current_form()
    values["warehouse_path"] = "missing.json"
    with pytest.raises(ValueError, match="not found on the server"):
        parse_form(values)


def test_save_form_writes_editable_values_to_config_json(monkeypatch):
    monkeypatch.setattr(
        config_form, "current_status", lambda: SimulationStatus.STOPPED
    )
    monkeypatch.setattr(config_form, "reload_after_config", lambda: None)
    path = config_manager.config_path
    original = path.read_text(encoding="utf-8")
    try:
        values = _current_form()
        values["max_robots"] = 12
        values["move_time"] = 1.5
        assert save_form(values) == "Saved to config.json."
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["MAX_ROBOTS"] == 12
        assert saved["MOVE_TIME"] == 1.5
        assert saved["TICK_TIME"] == json.loads(original)["TICK_TIME"]
        assert saved["TRAINING_GRID_SIZE"] == json.loads(original)[
            "TRAINING_GRID_SIZE"
        ]
    finally:
        path.write_text(original, encoding="utf-8")
        config_manager.reload()


def test_save_is_refused_unless_the_simulation_is_stopped(monkeypatch):
    monkeypatch.setattr(
        config_form, "current_status", lambda: SimulationStatus.STOPPING
    )
    with pytest.raises(ValueError, match="stopping"):
        save_form(_current_form())

    monkeypatch.setattr(
        config_form, "current_status", lambda: SimulationStatus.PAUSED
    )
    with pytest.raises(ValueError, match="Stop the simulation"):
        save_form(_current_form())
