from helpers import run_until

from orders.order_manager import OrderManager
from utils.enums import OrderStatus, TaskStatus
from warehouse.container import Container

A, C = Container(1, "A"), Container(3, "C")


def test_invalid_orders_return_error_codes(small_sim):
    assert small_sim.queue_order([], []) == OrderManager.ERROR_EMPTY_ORDER
    assert (
        small_sim.queue_order([], [Container(99, "X")])
        == OrderManager.ERROR_MISSING_CONTAINERS
    )
    too_many = [Container(100 + i, "NEW") for i in range(16)]
    assert small_sim.queue_order(too_many, []) == OrderManager.ERROR_NO_SPACE
    assert small_sim.order_manager.get_all_orders() == []


def test_order_ids_start_at_one(small_sim):
    assert small_sim.queue_order([], [A]) == 1
    assert small_sim.queue_order([], [C]) == 2


def test_queueing_reserves_containers(small_sim):
    assert small_sim.queue_order([], [A]) > 0
    assert small_sim.queue_order([], [A]) == OrderManager.ERROR_MISSING_CONTAINERS


def test_queueing_reserves_space(small_sim):
    containers = [Container(100 + i, "NEW") for i in range(15)]
    assert small_sim.queue_order(containers, []) > 0
    assert small_sim.queue_order([Container(200, "NEW")], []) == (
        OrderManager.ERROR_NO_SPACE
    )


def test_cancel_queued_order_releases_reservation(small_sim):
    order_id = small_sim.queue_order([], [A])
    assert small_sim.get_order_info(order_id).order_status == OrderStatus.QUEUED

    assert small_sim.cancel_order(order_id)
    info = small_sim.get_order_info(order_id)
    assert info.order_status == OrderStatus.CANCELED
    assert all(t.status == TaskStatus.CANCELED for t in _tasks(small_sim, order_id))
    assert small_sim.queue_order([], [A]) > 0


def test_cancel_unknown_or_finished_order(small_sim):
    assert not small_sim.cancel_order(42)
    order_id = small_sim.queue_order([], [C])
    assert small_sim.cancel_order(order_id)
    assert not small_sim.cancel_order(order_id)
    assert small_sim.get_order_info(42) is None


def test_order_lifecycle(small_sim):
    order_id = small_sim.queue_order([Container(10, "NEW")], [C])
    small_sim.step()
    info = small_sim.get_order_info(order_id)
    assert info.order_status == OrderStatus.IN_PROGRESS
    assert info.num_total == 2

    run_until(
        small_sim,
        lambda: small_sim.get_order_info(order_id).order_status
        == OrderStatus.COMPLETED,
    )
    info = small_sim.get_order_info(order_id)
    assert info.num_completed == 2
    assert info.finished_tick is not None
    assert info.finished_tick > info.created_tick


def test_orders_are_activated_in_fifo_order(small_sim):
    first = small_sim.queue_order([], [C])
    second = small_sim.queue_order([], [A])
    small_sim.step()
    assert small_sim.get_order_info(first).order_status == OrderStatus.IN_PROGRESS
    assert small_sim.get_order_info(second).order_status == OrderStatus.QUEUED
    run_until(
        small_sim,
        lambda: small_sim.get_order_info(second).order_status
        == OrderStatus.COMPLETED,
    )


def _tasks(sim, order_id):
    order = next(o for o in sim.order_manager.get_all_orders() if o.id == order_id)
    return order.tasks
