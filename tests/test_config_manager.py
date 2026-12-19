import json

import pytest

from simulation.config_manager import DEFAULTS, ConfigManager
from utils.enums import PlacementStrategy


def test_missing_file_uses_defaults(tmp_path):
    config = ConfigManager(tmp_path / "config.json")
    assert config.as_dict() == DEFAULTS
    assert config.placement_strategy == PlacementStrategy(
        DEFAULTS["PLACEMENT_STRATEGY"]
    )


def test_file_values_override_defaults(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"MAX_ROBOTS": 5, "MOVE_TIME": "0.3"}))
    config = ConfigManager(path)
    assert config.max_robots == 5
    assert config.moving_time == 0.3
    assert config.tick_time == DEFAULTS["TICK_TIME"]


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"TYPO_KEY": 1}))
    with pytest.raises(KeyError):
        ConfigManager(path)

    config = ConfigManager(tmp_path / "other.json")
    with pytest.raises(KeyError):
        config.get("TYPO_KEY")
    with pytest.raises(KeyError):
        config.set("TYPO_KEY", 1)


def test_update_saves_several_keys_once(tmp_path):
    path = tmp_path / "config.json"
    config = ConfigManager(path)
    config.update({"MAX_ROBOTS": 4, "MOVE_TIME": 0.8})
    saved = json.loads(path.read_text())
    assert saved["MAX_ROBOTS"] == 4
    assert saved["MOVE_TIME"] == 0.8
    assert config.max_robots == 4


def test_set_saves_and_reload_reads_file(tmp_path):
    path = tmp_path / "config.json"
    config = ConfigManager(path)
    config.set("MAX_ROBOTS", 7)
    assert json.loads(path.read_text())["MAX_ROBOTS"] == 7

    path.write_text(json.dumps({"MAX_ROBOTS": 9}))
    config.reload()
    assert config.max_robots == 9


def test_to_ticks_rounds_and_is_at_least_one(tmp_path):
    config = ConfigManager(tmp_path / "config.json")
    config._data["TICK_TIME"] = 0.1
    assert config.to_ticks(0.5) == 5
    assert config.to_ticks(0.26) == 3
    assert config.to_ticks(0) == 1


def test_warehouse_path_is_relative_to_config_file(tmp_path):
    config = ConfigManager(tmp_path / "config.json")
    config._data["WAREHOUSE_PATH"] = "maps/a.json"
    assert config.warehouse_path == tmp_path / "maps" / "a.json"
    absolute = tmp_path / "b.json"
    config._data["WAREHOUSE_PATH"] = str(absolute)
    assert config.warehouse_path == absolute
