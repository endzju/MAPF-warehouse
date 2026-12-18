import pytest

from utils.enums import DepotType
from warehouse.container import Container
from warehouse.warehouse_cells import Depot, ObstacleCell, StorageCell


def test_container_equality_is_by_id():
    assert Container(1, "A") == Container(1, "other label")
    assert Container(1, "A") != Container(2, "A")
    assert len({Container(1, "A"), Container(1, "A")}) == 1


def test_container_dict_roundtrip():
    container = Container(7, "SKU", weight=3.5)
    restored = Container.from_dict(container.to_dict())
    assert restored == container
    assert restored.label == "SKU"
    assert restored.weight == 3.5


def test_storage_cell_push_pop_is_lifo():
    cell = StorageCell((0, 0), max_capacity=2)
    a, b = Container(1, "A"), Container(2, "B")
    cell.push_container(a)
    cell.push_container(b)
    assert cell.is_full()
    assert cell.capacity == 0
    assert cell.pop_container() == b
    assert cell.pop_container() == a
    assert cell.is_empty()
    assert cell.capacity == 2


def test_storage_cell_rejects_overflow_and_underflow():
    cell = StorageCell((0, 0), max_capacity=1)
    with pytest.raises(ValueError):
        cell.pop_container()
    cell.push_container(Container(1, "A"))
    with pytest.raises(ValueError):
        cell.push_container(Container(2, "B"))


def test_storage_cell_rejects_too_many_initial_containers():
    with pytest.raises(ValueError):
        StorageCell((0, 0), max_capacity=1, containers=[Container(1, "A")] * 2)


def test_storage_cell_reservations():
    cell = StorageCell((0, 0), max_capacity=2)
    cell.reserve_slot()
    cell.reserve_slot()
    assert cell.reservable_slots == 0
    with pytest.raises(ValueError):
        cell.reserve_slot()
    cell.push_container(Container(1, "A"))
    cell.release_slot()
    assert cell.reserved_slots == 1
    assert cell.reservable_slots == 0
    cell.release_slot()
    with pytest.raises(ValueError):
        cell.release_slot()


def test_storage_cell_depth_of_counts_containers_above():
    a, b, c = Container(1, "A"), Container(2, "B"), Container(3, "C")
    cell = StorageCell((0, 0), max_capacity=4, containers=[a, b, a, c])
    assert cell.depth_of(c) == 0
    assert cell.depth_of(a) == 1
    assert cell.depth_of(b) == 2
    assert cell.depth_of(Container(9, "X")) is None


def test_storage_cell_dict_roundtrip():
    cell = StorageCell((1, 2), max_capacity=3, containers=[Container(1, "A")])
    restored = StorageCell.from_dict(cell.to_dict())
    assert restored.pos == (1, 2)
    assert restored.max_capacity == 3
    assert restored.containers == [Container(1, "A")]
    assert restored.capacity == 2


def test_depot_and_obstacle_dict_roundtrip():
    depot = Depot.from_dict(Depot((3, 4), DepotType.OUTPUT).to_dict())
    assert depot.pos == (3, 4)
    assert depot.depot_type == DepotType.OUTPUT
    assert depot.is_walkable()
    obstacle = ObstacleCell.from_dict(ObstacleCell((5, 6)).to_dict())
    assert obstacle.pos == (5, 6)
    assert not obstacle.is_walkable()
