from collections import Counter

import torch

from simulation.simulation_manager import SimulationManager
from training.neural_networks.architectures.mlp import MLP
from training.neural_networks.model_config import ModelConfig
from utils.enums import Action, DepotType, TaskType
from warehouse.container import Container
from warehouse.warehouse_cells import Depot, StorageCell
from warehouse.warehouse_map import WarehouseMap

SMALL_MAP_SIZE = 8
INPUT_DEPOT = (0, 0)
OUTPUT_DEPOT = (7, 7)


def build_small_map() -> WarehouseMap:
    """
    8x8 map, input depot in the top-left corner, output depot bottom-right.
    (2, 2) holds A at the bottom and B on top of it, (3, 4) holds C.
    """
    wm = WarehouseMap(SMALL_MAP_SIZE, SMALL_MAP_SIZE)
    wm.set_cell(INPUT_DEPOT, Depot(INPUT_DEPOT, DepotType.INPUT))
    wm.set_cell(OUTPUT_DEPOT, Depot(OUTPUT_DEPOT, DepotType.OUTPUT))
    for pos in [(2, 2), (3, 2), (4, 2), (2, 4), (3, 4), (4, 4)]:
        wm.set_cell(pos, StorageCell(pos, max_capacity=3))
    wm.add_container((2, 2), Container(1, "A"))
    wm.add_container((2, 2), Container(2, "B"))
    wm.add_container((3, 4), Container(3, "C"))
    return wm


class GreedyDecisionManager:
    """Stand-in for the neural network: steps along the goal vector."""

    model_name = "greedy"

    def __init__(self):
        self.model_config = ModelConfig(
            model_class=MLP,
            hidden_layers={"mlp_layers": []},
            device=torch.device("cpu"),
            grid_size=(20, 20),
            step_limit=1,
            view_size=5,
        )

    def get_actions(self, observations: dict) -> dict[int, Action]:
        actions = {}
        for robot_id, obs in observations.items():
            dx, dy = obs["additional_input"][:2]
            if dx > 0:
                actions[robot_id] = Action.RIGHT
            elif dx < 0:
                actions[robot_id] = Action.LEFT
            elif dy > 0:
                actions[robot_id] = Action.DOWN
            elif dy < 0:
                actions[robot_id] = Action.UP
            else:
                actions[robot_id] = Action.WAIT
        return actions


def run_until(sim: SimulationManager, condition, max_ticks: int = 2000) -> int:
    """Steps the simulation until `condition()` holds, returns ticks used."""
    for tick in range(max_ticks):
        if condition():
            return tick
        sim.step()
        assert_invariants(sim)
    raise AssertionError(f"Condition not met within {max_ticks} ticks")


def no_active_robots(sim: SimulationManager):
    return lambda: not sim.robot_manager.get_active_robots()


def assert_invariants(sim: SimulationManager) -> None:
    """Checks that robots don't collide and that reservation counters match
    the physical state of the warehouse."""
    wh = sim.warehouse
    robots = sim.robot_manager.get_active_robots()

    occupied = Counter(p for r in robots for p in r.get_robot_positions())
    collisions = [p for p, n in occupied.items() if n > 1]
    assert not collisions, f"Robots collide at {collisions}"
    for r in robots:
        assert all(wh.is_walkable(p) for p in r.get_robot_positions()), r
        if r.next_pos is not None:
            step = abs(r.pos[0] - r.next_pos[0]) + abs(r.pos[1] - r.next_pos[1])
            assert step == 1, r

    storage = wh.warehouse_map.get_storage_cells()
    reserved = sum(c.reserved_slots for c in storage.values())
    assert reserved == sum(r.reserved_drop_pos is not None for r in robots)
    assert all(c.reservable_slots >= 0 for c in storage.values())

    tasks = sim._task_manager.get_all_tasks()
    blockers = [
        r.container for r in robots if r.has_container() and not r.has_task_container()
    ]
    # A carried retrieve target keeps its slot until the robot exits with it
    # or puts it back. A carried store target of a canceled task keeps the
    # slot the order reserved.
    carried_retrieves = [
        r
        for r in robots
        if r.has_task_container() and r.task.task_type == TaskType.RETRIEVE
    ]
    canceled_stores = [
        r
        for r in robots
        if r.has_task_container()
        and r.task.task_type == TaskType.STORE
        and r.task.is_canceled()
    ]
    pending_store = sum(
        t.task_type == TaskType.STORE and not t.is_finished() for t in tasks
    )
    physical_free = sum(c.capacity for c in storage.values())
    assert wh.available_free_spaces == (
        physical_free
        - pending_store
        - len(blockers)
        - len(carried_retrieves)
        - len(canceled_stores)
    )

    holding_target = {r.task.id for r in robots if r.has_task_container()}
    pending_retrieve = Counter(
        t.container
        for t in tasks
        if t.task_type == TaskType.RETRIEVE
        and not t.is_finished()
        and t.id not in holding_target
    )
    physical = Counter(
        c for c, _ in wh.warehouse_map.get_all_containers_with_positions()
    )
    in_hands = Counter(blockers)
    for c in set(physical) | set(pending_retrieve) | set(in_hands):
        expected = physical[c] + in_hands[c] - pending_retrieve[c]
        assert wh._num_available_containers[c] == expected, c
