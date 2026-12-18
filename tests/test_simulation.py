import json

import pytest
from helpers import assert_invariants, no_active_robots, run_until

from utils.enums import OrderStatus, SimulationStatus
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
    small_sim.step(50)
    assert small_sim.order_manager.get_all_orders()

    small_sim.set_order_generation(False)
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
