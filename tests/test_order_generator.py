import random

from helpers import (
    INPUT_DEPOT,
    OUTPUT_DEPOT,
    SMALL_MAP_SIZE,
    GreedyDecisionManager,
)
from orders.order_generator import RandomOrderGenerator
from simulation.simulation_manager import SimulationManager
from utils.enums import DepotType
from warehouse.warehouse import Warehouse
from warehouse.warehouse_cells import Depot, StorageCell
from warehouse.warehouse_map import WarehouseMap


def _empty_map(*, with_storage: bool) -> WarehouseMap:
    warehouse_map = WarehouseMap(SMALL_MAP_SIZE, SMALL_MAP_SIZE)
    warehouse_map.set_cell(INPUT_DEPOT, Depot(INPUT_DEPOT, DepotType.INPUT))
    warehouse_map.set_cell(OUTPUT_DEPOT, Depot(OUTPUT_DEPOT, DepotType.OUTPUT))
    if with_storage:
        warehouse_map.set_cell((2, 2), StorageCell((2, 2), max_capacity=3))
    return warehouse_map


def _warehouse(tmp_path, *, with_storage: bool) -> Warehouse:
    path = tmp_path / "empty.json"
    _empty_map(with_storage=with_storage).save(path)
    warehouse = Warehouse()
    warehouse.load_map(path)
    return warehouse


def test_empty_warehouse_with_space_gets_store_orders(tmp_path):
    warehouse = _warehouse(tmp_path, with_storage=True)
    generator = RandomOrderGenerator(
        warehouse, random.Random(0), orders_per_minute=600
    )

    orders = []
    for _ in range(10):
        orders.extend(generator.generate(0.1))

    assert orders
    assert all(order.containers_to_store for order in orders)
    assert all(not order.containers_to_retrieve for order in orders)
    ids = [
        container.id
        for order in orders
        for container in order.containers_to_store
    ]
    assert len(ids) == len(set(ids))


def test_empty_warehouse_without_space_gets_no_orders(tmp_path):
    warehouse = _warehouse(tmp_path, with_storage=False)
    generator = RandomOrderGenerator(
        warehouse, random.Random(0), orders_per_minute=600
    )

    orders = []
    for _ in range(10):
        orders.extend(generator.generate(0.1))

    assert orders == []


def test_empty_warehouse_orders_can_be_queued(tmp_path, use_map):
    path = tmp_path / "empty.json"
    _empty_map(with_storage=True).save(path)
    use_map(path)
    simulation = SimulationManager(
        seed=0, decision_manager=GreedyDecisionManager()
    )
    simulation.set_order_generation(True, orders_per_minute=600)
    simulation.step(5)

    assert simulation.order_manager.get_all_orders()
