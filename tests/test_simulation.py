import json

import pytest
from helpers import assert_invariants, no_active_robots, run_until

from utils.enums import OrderStatus, RobotStatus, SimulationStatus
from warehouse.container import Container


def test_advance_only_runs_while_active(small_sim):
    small_sim.advance(5)
    assert small_sim.tick == 0

    small_sim.start()
    small_sim.advance(5)
    assert small_sim.tick == 5

    small_sim.pause()
    assert small_sim.status == SimulationStatus.PAUSED
    small_sim.advance(5)
    assert small_sim.tick == 5

    small_sim.resume()
    small_sim.advance(5)
    assert small_sim.tick == 10

    small_sim.end()
    assert small_sim.status == SimulationStatus.STOPPED
    small_sim.step(3)
    assert small_sim.tick == 13, "step runs regardless of status"


def test_run_stops_after_max_ticks(small_sim):
    small_sim.run(max_ticks=20)
    assert small_sim.tick == 20


def test_layout_and_state_are_json_serializable(small_sim):
    small_sim.queue_order([], [Container(3, "C")])
    small_sim.step(30)

    layout = json.loads(json.dumps(small_sim.get_layout()))
    assert (layout["width"], layout["height"]) == (8, 8)
    assert layout["input_depots"] == [[0, 0]]
    assert len(layout["storage_cells"]) == 6

    state = json.loads(json.dumps(small_sim.get_state()))
    assert state["tick"] == 30
    (robot,) = state["robots"]
    assert {"id", "status", "display_pos", "destination", "goal_type"} <= set(robot)
    assert state["orders"][0]["order_status"] == OrderStatus.IN_PROGRESS
    assert "storage_cells" not in small_sim.get_state(include_storage=False)


def test_metrics_count_completed_tasks(small_sim):
    order_id = small_sim.queue_order([Container(10, "NEW")], [Container(3, "C")])
    run_until(
        small_sim,
        lambda: small_sim.get_order_info(order_id).order_status
        == OrderStatus.COMPLETED,
    )
    run_until(small_sim, no_active_robots(small_sim))

    metrics = small_sim.get_state()["metrics"]
    assert metrics["tasks_completed"] == 2
    assert metrics["orders"][OrderStatus.COMPLETED] == 1
    assert metrics["avg_task_time"] > 0
    assert metrics["tasks_per_minute"] > 0
    assert metrics["efficiency"] is not None
    assert 0 < metrics["efficiency"] <= 1


def test_stats_reset_when_the_simulation_stops(small_sim):
    order_id = small_sim.queue_order([], [Container(3, "C")])
    small_sim.start()
    run_until(
        small_sim,
        lambda: small_sim.get_order_info(order_id).order_status
        == OrderStatus.COMPLETED,
    )
    run_until(small_sim, no_active_robots(small_sim))
    before = small_sim.get_state()["metrics"]
    assert before["efficiency"] is not None
    assert before["tasks_per_minute"] > 0

    small_sim.request_stop()
    assert small_sim.status == SimulationStatus.STOPPED
    metrics = small_sim.get_state()["metrics"]
    assert metrics["efficiency"] is None
    assert metrics["tasks_per_minute"] == 0
    assert metrics["tasks_completed"] == 0


def test_efficiency_is_manhattan_time_over_move_and_wait_time(small_sim):
    # C sits on top at (3, 4). A greedy retrieve walks the manhattan path
    # from (0, 0) to (3, 4) and then to (7, 7), with no waits.
    assert small_sim.get_state()["metrics"]["efficiency"] is None
    order_id = small_sim.queue_order([], [Container(3, "C")])
    run_until(
        small_sim,
        lambda: small_sim.get_order_info(order_id).order_status
        == OrderStatus.COMPLETED,
    )
    run_until(small_sim, no_active_robots(small_sim))
    assert small_sim.get_state()["metrics"]["efficiency"] == 1


def test_request_stop_extracts_robots_then_stops(small_sim):
    small_sim.set_order_generation(True, orders_per_minute=600)
    small_sim.queue_order([], [Container(3, "C")])
    small_sim.start()
    run_until(small_sim, lambda: small_sim.robot_manager.get_active_robots())

    small_sim.request_stop()
    assert small_sim.status == SimulationStatus.STOPPING
    small_sim.pause()
    small_sim.start()
    small_sim.resume()
    assert small_sim.status == SimulationStatus.STOPPING
    tick = small_sim.tick
    small_sim.advance(3)
    assert small_sim.tick == tick + 3
    open_orders = [
        info
        for info in small_sim.order_manager.get_all_order_infos()
        if info.order_status in (OrderStatus.QUEUED, OrderStatus.IN_PROGRESS)
    ]
    assert open_orders == []
    order_count = len(small_sim.order_manager.get_all_orders())

    run_until(small_sim, lambda: small_sim.status == SimulationStatus.STOPPED)
    assert small_sim.robot_manager.get_active_robots() == []
    small_sim.advance(30)
    assert len(small_sim.order_manager.get_all_orders()) == order_count


def test_manual_robot_walks_to_a_cell_then_picks_and_drops(small_sim):
    small_sim.queue_order([], [Container(3, "C")])
    small_sim.step(1)
    (robot,) = small_sim.robot_manager.get_active_robots()
    assert small_sim.set_robot_manual(robot.id, True)
    run_until(small_sim, lambda: robot.status != RobotStatus.ENTERING)
    assert small_sim.set_robot_target(robot.id, (1, 0))
    run_until(
        small_sim,
        lambda: robot.pos == (1, 0) and small_sim.robot_steer(robot.id)["arrived"],
    )
    assert small_sim.warehouse.locate_container(Container(3, "C")) == (3, 4)
    assert small_sim.robot_steer(robot.id)["can_pick"] is False

    assert small_sim.set_robot_target(robot.id, (3, 4))
    run_until(
        small_sim,
        lambda: robot.pos == (3, 4) and small_sim.robot_steer(robot.id)["arrived"],
    )
    assert small_sim.manual_pick(robot.id)
    run_until(small_sim, robot.has_container)
    assert small_sim.set_robot_target(robot.id, (2, 4))
    run_until(
        small_sim,
        lambda: robot.pos == (2, 4) and small_sim.robot_steer(robot.id)["can_drop"],
    )
    assert small_sim.manual_drop(robot.id)
    run_until(small_sim, lambda: not robot.has_container())
    assert small_sim.warehouse.locate_container(Container(3, "C")) == (2, 4)

    assert small_sim.set_robot_manual(robot.id, False)
    assert small_sim.robot_steer(robot.id)["manual"] is False


def test_clicking_another_robot_returns_the_previous_one_to_auto(small_sim):
    from web.steering import steer_click

    small_sim.queue_order([], [Container(3, "C")])
    small_sim.step(1)
    (robot,) = small_sim.robot_manager.get_active_robots()
    assert small_sim.set_robot_manual(robot.id, True)

    selected = steer_click(
        small_sim,
        "warehouse-graph",
        {"points": [{"customdata": robot.id + 1}]},
        robot.id,
    )
    assert selected == robot.id + 1
    assert small_sim.robot_steer(robot.id)["manual"] is False

    selected = steer_click(
        small_sim,
        "warehouse-graph",
        {"points": [{"customdata": [1, 0]}]},
        robot.id,
    )
    assert selected == robot.id
    small_sim.set_robot_manual(robot.id, True)
    steer_click(
        small_sim,
        "warehouse-graph",
        {"points": [{"customdata": [1, 0]}]},
        robot.id,
    )
    assert small_sim.robot_steer(robot.id)["target"] == [1, 0]


def test_exited_robot_comes_back_as_a_new_visit(small_sim):
    small_sim.queue_order([Container(10, "N0")], [])
    small_sim.step(1)
    robot = small_sim.robot_manager.get_active_robots()[0]
    visit = small_sim.robot_steer(robot.id)["visit"]
    run_until(small_sim, no_active_robots(small_sim))
    assert small_sim.robot_steer(robot.id) is None

    robots = small_sim.robot_manager._inactive_robots
    robots.remove(robot)
    robots.appendleft(robot)
    small_sim.queue_order([Container(11, "N1")], [])
    small_sim.step(1)
    assert small_sim.robot_steer(robot.id)["visit"] == visit + 1


def test_stop_does_not_trap_a_robot_next_to_the_exit(small_sim):
    small_sim.queue_order([], [Container(3, "C")])
    small_sim.start()

    def in_exit_pocket() -> bool:
        for robot in small_sim.robot_manager.get_active_robots():
            cell = robot.next_pos if robot.next_pos is not None else robot.pos
            if cell is None or not robot.has_container():
                continue
            if not small_sim.warehouse.is_in_output_depot_zone(cell):
                continue
            exits = False
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (cell[0] + dx, cell[1] + dy)
                if small_sim.warehouse.is_walkable(nxt) and not (
                    small_sim.warehouse.is_in_output_depot_zone(nxt)
                ):
                    exits = True
            if not exits:
                return True
        return False

    run_until(small_sim, in_exit_pocket)
    small_sim.request_stop()
    run_until(small_sim, no_active_robots(small_sim))
    assert small_sim.status == SimulationStatus.STOPPED


def test_request_stop_with_no_robots_stops_immediately(small_sim):
    small_sim.start()
    small_sim.request_stop()
    assert small_sim.status == SimulationStatus.STOPPED
    assert small_sim.robot_manager.get_active_robots() == []


def test_reset_restores_initial_state(small_sim):
    small_sim.queue_order([], [Container(3, "C")])
    small_sim.start()
    small_sim.step(50)

    small_sim.reset(seed=1)
    assert small_sim.tick == 0
    assert small_sim.status == SimulationStatus.STOPPED
    assert small_sim.get_state()["robots"] == []
    assert small_sim.order_manager.get_all_orders() == []
    assert small_sim.warehouse.locate_container(Container(3, "C")) == (3, 4)


def test_random_order_generation(small_sim):
    small_sim.set_order_generation(True, orders_per_minute=600)
    assert small_sim.order_generation_enabled
    small_sim.step(50)
    assert small_sim.order_manager.get_all_orders()

    small_sim.set_order_generation(False)
    assert not small_sim.order_generation_enabled
    count = len(small_sim.order_manager.get_all_orders())
    small_sim.step(50)
    assert len(small_sim.order_manager.get_all_orders()) == count


@pytest.mark.slow
def test_network_delivers_single_retrieve_quickly(sim):
    container = sim.warehouse.get_container(5)
    order_id = sim.queue_order([], [container])
    # Enter, ~25 moves, pick, leave: around 150 ticks when the network
    # gets the observations it was trained on.
    ticks = run_until(
        sim,
        lambda: sim.get_order_info(order_id).order_status == OrderStatus.COMPLETED,
        max_ticks=400,
    )
    assert ticks < 400


@pytest.mark.slow
def test_network_simulation_keeps_invariants_under_load(sim):
    sim.set_order_generation(True, orders_per_minute=40)
    sim.start()
    for tick in range(1500):
        sim.advance()
        if tick % 97 == 96:
            active = [
                info
                for info in sim.order_manager.get_all_order_infos()
                if info.order_status in (OrderStatus.QUEUED, OrderStatus.IN_PROGRESS)
            ]
            if active:
                sim.cancel_order(active[len(active) // 2].order_id)
        assert_invariants(sim)

    metrics = sim.get_state()["metrics"]
    assert metrics["tasks_completed"] > 50
    assert metrics["orders"][OrderStatus.CANCELED] > 0
