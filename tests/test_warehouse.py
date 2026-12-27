import numpy as np
import pytest
from helpers import INPUT_DEPOT, OUTPUT_DEPOT, GreedyDecisionManager

from orders.task import Task
from robots.delivery_robot import DeliveryRobot
from utils.enums import GoalType, TaskType
from warehouse.container import Container
from warehouse.warehouse import OUTPUT_DEPOT_ZONE_RADIUS, Warehouse

A, B, C = Container(1, "A"), Container(2, "B"), Container(3, "C")


@pytest.fixture
def warehouse(small_map_path) -> Warehouse:
    wh = Warehouse()
    wh.load_map(small_map_path)
    return wh


@pytest.fixture
def model_config():
    return GreedyDecisionManager().model_config


def make_robot(id, pos, destination) -> DeliveryRobot:
    robot = DeliveryRobot(id)
    robot.activate(pos, Task(id, A, TaskType.RETRIEVE), container=None)
    robot.set_goal(destination, goal_type=None)
    return robot


def test_load_map_initializes_counters(warehouse):
    # 6 cells * 3 slots - 3 containers
    assert warehouse.available_free_spaces == 15
    catalog = {c["id"]: c for c in warehouse.get_container_catalog()}
    assert catalog[1]["in_stock"] == catalog[1]["available"] == 1
    assert warehouse.get_container(2) == B
    assert warehouse.get_container(99) is None


def test_reload_resets_state(warehouse, small_map_path):
    assert warehouse.try_reserve(2, [A])
    warehouse.load_map(small_map_path)
    assert warehouse.available_free_spaces == 15
    assert warehouse.is_able_to_retrieve_containers([A])


def test_reservations(warehouse):
    assert not warehouse.try_reserve(16, [])
    assert not warehouse.try_reserve(0, [A, A])
    assert warehouse.try_reserve(15, [A])
    assert not warehouse.is_able_to_store_containers([C])
    assert not warehouse.is_able_to_retrieve_containers([A])

    warehouse.cancel_reservation(1, [A])
    assert warehouse.is_able_to_store_containers([C])
    assert warehouse.is_able_to_retrieve_containers([A])


def test_pick_and_drop_update_the_map_file(warehouse, small_map_path):
    warehouse.pop_container((2, 2))
    loaded = Warehouse()
    loaded.load_map(small_map_path)
    assert [c.id for c in loaded.get_containers_at_position((2, 2))] == [1]

    warehouse.push_container((2, 2), C)
    loaded.load_map(small_map_path)
    assert [c.id for c in loaded.get_containers_at_position((2, 2))] == [1, 3]


def test_deferred_persist_writes_once_on_flush(warehouse, small_map_path):
    warehouse.set_defer_persist(True)
    warehouse.pop_container((2, 2))
    loaded = Warehouse()
    loaded.load_map(small_map_path)
    assert [c.id for c in loaded.get_containers_at_position((2, 2))] == [1, 2]

    warehouse.flush_map()
    loaded.load_map(small_map_path)
    assert [c.id for c in loaded.get_containers_at_position((2, 2))] == [1]


def test_stored_and_removed_containers_update_counters(warehouse):
    new = Container(10, "NEW")
    warehouse.on_container_stored(new)
    assert warehouse.is_able_to_retrieve_containers([new])
    assert warehouse.get_container(10) == new

    free = warehouse.available_free_spaces
    warehouse.on_container_removed(A)
    assert warehouse.available_free_spaces == free + 1


def test_locate_container_prefers_least_buried_then_closest(warehouse):
    assert warehouse.locate_container(A) == (2, 2)
    assert warehouse.locate_container(Container(99, "X")) is None

    warehouse.push_container((4, 4), A)
    assert warehouse.locate_container(A, from_pos=(0, 0)) == (4, 4)

    warehouse.push_container((2, 4), A)
    assert warehouse.locate_container(A, from_pos=(5, 5)) == (4, 4)
    assert warehouse.locate_container(A, from_pos=(0, 4)) == (2, 4)


def test_storage_cells_with_available_space_respect_reservations(warehouse):
    assert (2, 2) in warehouse.get_storage_cells_with_available_space()
    warehouse.reserve_slot((2, 2))
    assert (2, 2) not in warehouse.get_storage_cells_with_available_space()
    warehouse.release_slot((2, 2))
    assert (2, 2) in warehouse.get_storage_cells_with_available_space()


def test_output_depot_zone(warehouse):
    zone = warehouse.get_output_depot_zone()
    r = OUTPUT_DEPOT_ZONE_RADIUS
    assert len(zone) == (r + 1) ** 2  # depot sits in a corner
    assert warehouse.is_in_output_depot_zone(OUTPUT_DEPOT)
    assert warehouse.is_in_output_depot_zone((7 - r, 7 - r))
    assert not warehouse.is_in_output_depot_zone((7 - r - 1, 7))
    assert warehouse.get_closest_exit_position((0, 0)) == OUTPUT_DEPOT


def test_empty_input_depots_follow_robot_positions(warehouse):
    assert warehouse.get_empty_input_depot_positions() == {INPUT_DEPOT}
    robot = make_robot(0, INPUT_DEPOT, (3, 3))
    warehouse.sync_robots([robot])
    assert warehouse.get_empty_input_depot_positions() == set()
    assert warehouse.get_robot_at(INPUT_DEPOT) is robot


def test_observation_shapes_and_padding(warehouse, model_config):
    robot = make_robot(0, (0, 0), (3, 0))
    warehouse.sync_robots([robot])
    obs = warehouse.get_observations([robot], model_config)[0]
    radius = model_config.view_size // 2

    assert obs["view"].shape == (4, 5, 5)
    assert obs["view"].dtype == np.uint8
    assert obs["additional_input"].shape == (2,)
    # Everything left of / above the warehouse is padded as obstacle.
    assert obs["view"][0, :radius, :].all()
    assert obs["view"][0, :, :radius].all()
    assert not obs["view"][0, radius:, radius:].any()


def test_observation_goal_vector_uses_training_grid_size(warehouse, model_config):
    robot = make_robot(0, (3, 3), (1, 6))
    warehouse.sync_robots([robot])
    obs = warehouse.get_observations([robot], model_config)[0]
    max_dist = max(model_config.grid_size)
    np.testing.assert_allclose(obs["additional_input"], [-1 / max_dist, 1 / max_dist])

    model_config.float_goal_vector = False
    obs = warehouse.get_observations([robot], model_config)[0]
    np.testing.assert_array_equal(obs["additional_input"], [-1, 1])


def test_observation_channels_are_indexed_x_y(warehouse, model_config):
    robot = make_robot(0, (3, 3), (4, 3))
    other = make_robot(1, (3, 4), (2, 3))
    warehouse.sync_robots([robot, other])
    view = warehouse.get_observations([robot], model_config)[0]["view"]
    center = model_config.view_size // 2

    assert view[1, center, center] == 0, "own position is not marked"
    assert view[1, center, center + 1] == 1, "other robot is one step down (y+1)"
    assert view[3, center + 1, center] == 1, "own goal is one step right (x+1)"
    assert view[2, center + 1, center] == 0, "own goal is not in other goals"
    assert view[2, center - 1, center] == 1, "other robot goal is one step left"


def test_observation_with_three_channels(warehouse, model_config):
    model_config.view_dims = 3
    robot = make_robot(0, (3, 3), (4, 3))
    warehouse.sync_robots([robot])
    view = warehouse.get_observations([robot], model_config)[0]["view"]
    assert view.shape == (3, 5, 5)


def test_output_zone_is_obstacle_unless_heading_there(warehouse, model_config):
    center = model_config.view_size // 2
    passing = make_robot(0, (4, 4), (0, 0))
    leaving = make_robot(1, (4, 3), OUTPUT_DEPOT)
    leaving.set_goal(OUTPUT_DEPOT, GoalType.LEAVE)
    warehouse.sync_robots([passing, leaving])
    obs = warehouse.get_observations([passing, leaving], model_config)

    assert obs[0]["view"][0, center + 1, center + 1] == 1  # (5, 5) is in the zone
    assert obs[1]["view"][0, center + 1, center + 2] == 0
