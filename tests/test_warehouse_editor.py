import pytest

from web import warehouse_editor
from utils.enums import DepotType
from web.warehouse_editor import (
    create_map,
    current_map_file,
    editor_fields,
    has_map,
    load_map,
    map_choices,
    paint_cell,
    reset_editor,
    save_map,
)
from warehouse.warehouse_cells import FloorCell, ObstacleCell


@pytest.fixture(autouse=True)
def clean_editor(tmp_path, monkeypatch):
    reset_editor()
    monkeypatch.setattr(warehouse_editor, "maps_dir", lambda: tmp_path)
    yield
    reset_editor()


def test_editor_starts_without_a_map():
    assert has_map() is False
    assert editor_fields() == {"height": 20, "width": 20, "name": ""}


def test_create_makes_an_empty_floor_map():
    message = create_map(3, 5, "blank")
    fields = editor_fields()
    warehouse_map = warehouse_editor.current_map()

    assert message == "Created blank (5x3)."
    assert fields == {"height": 3, "width": 5, "name": "blank"}
    assert (warehouse_map.width, warehouse_map.height) == (5, 3)
    assert isinstance(warehouse_map.get_cell((0, 0)), FloorCell)
    assert warehouse_map.get_storage_cells() == {}
    assert warehouse_map.get_obstacle_positions() == []


def test_paint_places_the_selected_cell_type():
    create_map(6, 6, "paint")
    paint_cell(1, 0, "wall")
    paint_cell(0, 5, "input")
    paint_cell(5, 5, "output")
    paint_cell(3, 2, "storage", 6)
    paint_cell(1, 0, "floor")
    warehouse_map = warehouse_editor.current_map()

    assert isinstance(warehouse_map.get_cell((1, 0)), FloorCell)
    assert warehouse_map.get_cell((0, 5)).depot_type == DepotType.INPUT
    assert warehouse_map.get_cell((5, 5)).depot_type == DepotType.OUTPUT
    assert warehouse_map.get_storage_cell((3, 2)).max_capacity == 6
    paint_cell(0, 0, "wall")
    assert isinstance(warehouse_map.get_cell((0, 0)), ObstacleCell)


def test_storage_cannot_be_placed_within_two_cells_of_a_depot():
    create_map(8, 8, "clearance")
    paint_cell(1, 1, "input")
    warehouse_map = warehouse_editor.current_map()

    with pytest.raises(ValueError, match="within 2 cells"):
        paint_cell(3, 3, "storage")
    with pytest.raises(ValueError, match="within 2 cells"):
        paint_cell(1, 1, "storage")
    assert warehouse_map.get_storage_cells() == {}

    paint_cell(4, 1, "storage", 5)
    assert warehouse_map.get_storage_cell((4, 1)).max_capacity == 5


def test_placing_a_depot_clears_storage_within_two_cells():
    create_map(8, 8, "clear")
    paint_cell(4, 4, "storage", 4)
    paint_cell(6, 4, "storage", 4)
    paint_cell(7, 4, "storage", 4)
    paint_cell(4, 4, "output")
    warehouse_map = warehouse_editor.current_map()

    assert warehouse_map.get_cell((4, 4)).depot_type == DepotType.OUTPUT
    assert (6, 4) not in warehouse_map.get_storage_cells()
    assert isinstance(warehouse_map.get_cell((6, 4)), FloorCell)
    assert warehouse_map.get_storage_cell((7, 4)).max_capacity == 4


def test_save_and_load_roundtrip(tmp_path):
    create_map(4, 6, "roundtrip")
    save_map(4, 6, "roundtrip")
    assert (tmp_path / "roundtrip.json").is_file()

    reset_editor()
    load_map("roundtrip.json")
    fields = editor_fields()
    assert fields == {"height": 4, "width": 6, "name": "roundtrip"}
    assert map_choices() == ["roundtrip.json"]
    assert current_map_file() == "roundtrip.json"


def test_save_accepts_a_json_suffix(tmp_path):
    create_map(2, 2, "named.json")
    save_map(2, 2, "named.json")
    assert (tmp_path / "named.json").is_file()
    assert not (tmp_path / "named.json.json").exists()
    assert editor_fields()["name"] == "named"


def test_load_missing_file_raises():
    with pytest.raises(ValueError, match="not found"):
        load_map("missing")


def test_rejects_bad_size_and_name():
    with pytest.raises(ValueError, match="Height"):
        create_map(0, 4, "ok")
    with pytest.raises(ValueError, match="file name"):
        create_map(4, 4, "../secret")
