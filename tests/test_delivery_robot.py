import pytest

from orders.task import Task
from robots.delivery_robot import STUCK_WINDOW, DeliveryRobot
from simulation.config_manager import config_manager
from utils.enums import GoalType, RobotStatus, TaskType
from warehouse.container import Container


@pytest.fixture
def robot() -> DeliveryRobot:
    robot = DeliveryRobot(0)
    robot.activate((1, 1), Task(1, Container(1, "A"), TaskType.RETRIEVE), None)
    return robot


def run_action(robot: DeliveryRobot) -> int:
    ticks = 0
    while robot.is_busy():
        robot.execute_tick()
        ticks += 1
    return ticks


def test_new_robot_is_inactive():
    robot = DeliveryRobot(3)
    assert robot.status == RobotStatus.INACTIVE
    assert not robot.is_active()
    assert robot.get_robot_positions() == set()


def test_activation_starts_entering(robot):
    assert robot.status == RobotStatus.ENTERING
    assert robot.is_interacting()
    assert run_action(robot) == config_manager.to_ticks(config_manager.entering_time)
    with pytest.raises(ValueError):
        robot.activate((0, 0), robot.task, None)


def test_move_occupies_both_cells_until_finished(robot):
    run_action(robot)
    robot.start_next_move((2, 1))
    assert robot.status == RobotStatus.MOVING
    assert robot.get_robot_positions() == {(1, 1), (2, 1)}
    with pytest.raises(ValueError):
        robot.start_next_move((1, 2))

    run_action(robot)
    robot.execute_move()
    assert robot.pos == (2, 1)
    assert robot.next_pos is None
    assert robot.get_robot_positions() == {(2, 1)}


def test_waiting_keeps_position(robot):
    run_action(robot)
    robot.start_waiting()
    run_action(robot)
    robot.execute_move()
    assert robot.pos == (1, 1)


def test_display_pos_interpolates_moves(robot):
    run_action(robot)
    robot.start_next_move((2, 1))
    assert robot.get_display_pos() == (1.0, 1.0)
    robot.execute_tick()
    x, y = robot.get_display_pos()
    assert 1 < x < 2
    assert y == 1


def test_shelf_interaction_time_grows_with_free_levels(robot):
    run_action(robot)
    robot.start_picking(0)
    shallow = run_action(robot)
    robot.start_picking(3)
    deep = run_action(robot)
    assert deep > shallow


def test_container_handling(robot):
    a = Container(1, "A")
    b = Container(2, "B")
    robot.set_container(b)
    assert robot.has_container()
    assert not robot.has_task_container()
    with pytest.raises(ValueError):
        robot.set_container(a)
    assert robot.pop_container() == b
    robot.set_container(a)
    assert robot.has_task_container()


def test_pick_goal_remembers_pick_position(robot):
    robot.set_goal((4, 4), GoalType.PICK)
    robot.set_goal((7, 7), GoalType.LEAVE)
    assert robot.pick_pos == (4, 4)
    assert robot.destination == (7, 7)


def test_is_stuck_after_oscillating(robot):
    for i in range(STUCK_WINDOW - 1):
        robot.record_position()
    assert not robot.is_stuck()
    robot.record_position()
    assert robot.is_stuck()
    robot.clear_position_history()
    assert not robot.is_stuck()


def test_deactivate_requires_released_reservation(robot):
    robot.reserve_drop_pos((2, 2))
    with pytest.raises(ValueError):
        robot.deactivate()
    robot.clear_reserved_drop_pos()
    robot.deactivate()
    assert not robot.is_active()
    assert robot.pos is None and robot.task is None
