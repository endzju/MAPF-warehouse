import pytest
from helpers import OUTPUT_DEPOT, no_active_robots, run_until

from orders.task import Task
from robots.delivery_robot import DeliveryRobot
from robots.robot_manager import RobotManager
from utils.enums import (
    Action,
    GoalType,
    OrderStatus,
    PlacementStrategy,
    TaskStatus,
    TaskType,
)
from warehouse.container import Container

A, B, C = Container(1, "A"), Container(2, "B"), Container(3, "C")
NEW = Container(10, "NEW")


def order_status(sim, order_id):
    return sim.get_order_info(order_id).order_status


def only_robot(sim) -> DeliveryRobot:
    (robot,) = sim.robot_manager.get_active_robots()
    return robot


def all_containers(sim) -> list[Container]:
    containers = sim.warehouse.warehouse_map.get_all_containers_with_positions()
    return [c for c, _ in containers]


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (Action.UP, (3, 2)),
        (Action.DOWN, (3, 4)),
        (Action.LEFT, (2, 3)),
        (Action.RIGHT, (4, 3)),
        (Action.WAIT, (3, 3)),
    ],
)
def test_actions_match_training_directions(action, expected):
    assert RobotManager._get_next_pos((3, 3), action) == expected


def test_robots_enter_output_zone_only_when_leaving(small_sim):
    rm = small_sim.robot_manager
    robot = DeliveryRobot(0)
    robot.activate((4, 5), Task(1, A, TaskType.RETRIEVE), None)

    robot.set_goal((0, 0), GoalType.PICK)
    assert not rm._can_move(robot, (5, 5), set())
    assert rm._can_move(robot, (3, 5), set())
    assert not rm._can_move(robot, (3, 5), {(3, 5)})

    # A shelf in the exit area is allowed. The depot next to it is not.
    robot.set_goal((5, 5), GoalType.DROP)
    assert rm._can_move(robot, (5, 5), set())
    assert not rm._can_move(robot, (6, 5), set())

    robot.set_goal(OUTPUT_DEPOT, GoalType.LEAVE)
    assert rm._can_move(robot, (5, 5), set())

    # Stopped while already next to the depot: the goal is no longer to
    # leave, and every neighbor is still in the exit area.
    robot.deactivate()
    robot.activate((6, 6), Task(1, A, TaskType.RETRIEVE), A)
    robot.set_goal((2, 4), GoalType.DROP)
    assert rm._can_move(robot, (6, 7), set())


def test_store_order(small_sim):
    small_sim.robot_manager.placement_strategy = PlacementStrategy.CLOSEST
    free_spaces = small_sim.warehouse.available_free_spaces
    order_id = small_sim.queue_order([NEW], [])
    assert small_sim.warehouse.available_free_spaces == free_spaces - 1

    run_until(small_sim, lambda: order_status(small_sim, order_id) == "COMPLETED")
    run_until(small_sim, no_active_robots(small_sim))

    # (2, 2) is the closest storage cell with a free slot from the input depot
    assert small_sim.warehouse.locate_container(NEW) == (2, 2)
    assert small_sim.warehouse.is_able_to_retrieve_containers([NEW])
    assert small_sim.warehouse.available_free_spaces == free_spaces - 1


@pytest.mark.parametrize("strategy", list(PlacementStrategy))
def test_retrieve_buried_container(small_sim, strategy):
    small_sim.robot_manager.placement_strategy = strategy
    free_spaces = small_sim.warehouse.available_free_spaces
    order_id = small_sim.queue_order([], [A])

    run_until(small_sim, lambda: order_status(small_sim, order_id) == "COMPLETED")
    run_until(small_sim, no_active_robots(small_sim))

    wh = small_sim.warehouse
    assert A not in all_containers(small_sim)
    assert wh.locate_container(B) not in (None, (2, 2)), "B was moved out of the way"
    assert wh.get_containers_at_position((2, 2)) == []
    assert wh.available_free_spaces == free_spaces + 1


def test_cancel_store_drops_container_then_leaves(small_sim):
    free_spaces = small_sim.warehouse.available_free_spaces
    order_id = small_sim.queue_order([NEW], [])
    run_until(small_sim, lambda: small_sim.robot_manager.get_active_robots())

    assert small_sim.cancel_order(order_id)
    run_until(small_sim, lambda: only_robot(small_sim).status == "LEAVING")
    assert only_robot(small_sim).container is None, "container was dropped first"
    run_until(small_sim, no_active_robots(small_sim))

    wh = small_sim.warehouse
    assert wh.locate_container(NEW) is not None
    assert wh.is_able_to_retrieve_containers([NEW])
    assert wh.available_free_spaces == free_spaces - 1
    (task,) = small_sim.order_manager.get_all_orders()[0].tasks
    assert task.status == TaskStatus.CANCELED


def test_cancel_retrieve_before_pick(small_sim):
    order_id = small_sim.queue_order([], [C])
    run_until(small_sim, lambda: small_sim.robot_manager.get_active_robots())

    assert small_sim.cancel_order(order_id)
    run_until(small_sim, no_active_robots(small_sim))

    assert small_sim.warehouse.locate_container(C) == (3, 4)
    assert small_sim.warehouse.is_able_to_retrieve_containers([C])


def test_cancel_retrieve_after_pick_puts_container_back(small_sim):
    free_spaces = small_sim.warehouse.available_free_spaces
    order_id = small_sim.queue_order([], [C])
    run_until(
        small_sim,
        lambda: any(
            r.has_task_container() for r in small_sim.robot_manager.get_active_robots()
        ),
    )

    assert small_sim.cancel_order(order_id)
    run_until(small_sim, no_active_robots(small_sim))

    (task,) = small_sim.order_manager.get_all_orders()[0].tasks
    assert task.status == TaskStatus.CANCELED
    assert order_status(small_sim, order_id) == OrderStatus.CANCELED
    assert small_sim.warehouse.locate_container(C) is not None
    assert small_sim.warehouse.is_able_to_retrieve_containers([C])
    assert small_sim.warehouse.available_free_spaces == free_spaces


def test_cancel_while_leaving_does_not_stop_the_robot(small_sim):
    free_spaces = small_sim.warehouse.available_free_spaces
    order_id = small_sim.queue_order([], [C])
    run_until(
        small_sim,
        lambda: any(
            r.status == "LEAVING" and r.container == C
            for r in small_sim.robot_manager.get_active_robots()
        ),
    )

    assert small_sim.cancel_order(order_id)
    run_until(small_sim, no_active_robots(small_sim))

    (task,) = small_sim.order_manager.get_all_orders()[0].tasks
    assert task.status == TaskStatus.COMPLETED
    assert order_status(small_sim, order_id) == OrderStatus.CANCELED
    assert C not in all_containers(small_sim)
    assert small_sim.warehouse.available_free_spaces == free_spaces + 1


def test_extract_robot_puts_container_back(small_sim):
    small_sim.queue_order([NEW], [])
    run_until(small_sim, lambda: small_sim.robot_manager.get_active_robots())
    task = only_robot(small_sim).task

    small_sim.robot_manager.extract_robot(task)
    run_until(small_sim, no_active_robots(small_sim))

    assert task.status == TaskStatus.CANCELED
    assert small_sim.warehouse.is_able_to_retrieve_containers([NEW])


def test_cancel_retrieve_while_carrying_blocker(small_sim):
    order_id = small_sim.queue_order([], [A])
    run_until(
        small_sim,
        lambda: any(
            r.container == B for r in small_sim.robot_manager.get_active_robots()
        ),
    )

    assert small_sim.cancel_order(order_id)
    run_until(small_sim, no_active_robots(small_sim))

    wh = small_sim.warehouse
    assert wh.locate_container(A) == (2, 2)
    assert wh.locate_container(B) is not None, "blocker is put back into storage"
    assert wh.is_able_to_retrieve_containers([A])


def test_many_orders_complete_without_collisions(small_sim):
    order_ids = [
        small_sim.queue_order([Container(100 + i, "NEW")], []) for i in range(6)
    ]
    order_ids += [small_sim.queue_order([], [c]) for c in (A, B, C)]
    assert all(order_id > 0 for order_id in order_ids)

    run_until(
        small_sim,
        lambda: all(
            order_status(small_sim, order_id) == "COMPLETED" for order_id in order_ids
        ),
        max_ticks=5000,
    )
