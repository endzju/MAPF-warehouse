import json

import pytest
from helpers import INPUT_DEPOT, OUTPUT_DEPOT, build_small_map

from utils.enums import DepotType
from warehouse.container import Container
from warehouse.warehouse_cells import Depot, FloorCell, ObstacleCell, StorageCell
from warehouse.warehouse_map import WarehouseMap


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "map.json"
    original = build_small_map()
    original.save(path)


def test_compact_save_roundtrip(tmp_path):
    path = tmp_path / "map.json"
    original = build_small_map()
    original.save(path, compact=True)
    assert "\n" not in path.read_text(encoding="utf-8")

    loaded = WarehouseMap()
    loaded.load(path)
    assert loaded.get_containers_at_position((2, 2)) == [
        Container(1, "A"),
        Container(2, "B"),
    ]

    loaded = WarehouseMap()
    loaded.load(str(path))

    assert (loaded.width, loaded.height) == (original.width, original.height)
    assert loaded.get_input_depot_positions() == {INPUT_DEPOT}
    assert loaded.get_output_depot_positions() == {OUTPUT_DEPOT}
    assert set(loaded.get_storage_cells()) == set(original.get_storage_cells())
    assert loaded.get_containers_at_position((2, 2)) == [
        Container(1, "A"),
        Container(2, "B"),
    ]


def _write_map(path, **overrides):
    data = {
        "width": 4,
        "height": 4,
        "obstacles": [],
        "storage_cells": [],
        "depots": [],
    } | overrides
    path.write_text(json.dumps(data), encoding="utf-8")


def test_load_rejects_cells_outside_warehouse(tmp_path):
    path = tmp_path / "map.json"
    _write_map(path, obstacles=[{"pos": [4, 0]}])
    with pytest.raises(ValueError, match="outside"):
        WarehouseMap().load(path)


def test_load_rejects_duplicate_cells(tmp_path):
    path = tmp_path / "map.json"
    _write_map(
        path,
        obstacles=[{"pos": [1, 1]}],
        depots=[{"pos": [1, 1], "depot_type": "INPUT"}],
    )
    with pytest.raises(ValueError, match="more than once"):
        WarehouseMap().load(path)


def test_set_cell_replaces_previous_cell():
    wm = WarehouseMap(3, 3)
    wm.set_cell((1, 1), ObstacleCell((1, 1)))
    assert not wm.is_walkable((1, 1))

    wm.set_cell((1, 1), Depot((1, 1), DepotType.INPUT))
    assert wm.is_walkable((1, 1))
    assert wm.get_obstacle_positions() == []
    assert wm.get_input_depot_positions() == {(1, 1)}

    wm.set_cell((1, 1), FloorCell((1, 1)))
    assert wm.get_input_depot_positions() == set()
    assert isinstance(wm.get_cell((1, 1)), FloorCell)


def test_set_cell_rejects_mismatched_position():
    with pytest.raises(ValueError):
        WarehouseMap(3, 3).set_cell((0, 0), ObstacleCell((1, 1)))


def test_is_walkable_checks_bounds():
    wm = WarehouseMap(2, 2)
    assert wm.is_walkable((0, 0))
    assert wm.is_walkable((1, 1))
    assert not wm.is_walkable((-1, 0))
    assert not wm.is_walkable((2, 0))
    assert not wm.is_walkable((0, 2))


def test_free_spaces_and_container_queries():
    wm = WarehouseMap(3, 3)
    wm.set_cell((0, 0), StorageCell((0, 0), max_capacity=2))
    wm.set_cell((1, 0), StorageCell((1, 0), max_capacity=3))
    wm.add_container((0, 0), Container(1, "A"))
    wm.add_container((1, 0), Container(1, "A"))

    assert wm.get_num_available_free_spaces() == 3
    assert sorted(wm.locate_all_containers(Container(1, "A"))) == [(0, 0), (1, 0)]
    with pytest.raises(ValueError):
        wm.add_container((2, 2), Container(2, "B"))
