from helpers import run_until

from utils.enums import OrderStatus
from warehouse.container import Container
from web.orders_view import (
    containers_text,
    order_draft_summary,
    progress_percent,
    progress_text,
    sort_orders,
    split_container_tokens,
    status_text,
)

A, C = Container(1, "A"), Container(3, "C")


def test_order_row_text_matches_the_requested_format():
    assert containers_text(3, 2) == "3 entering / 2 exiting"
    assert progress_text(3, 5) == "3/5 tasks — 60 %"
    assert progress_text(0, 0) == "0/0 tasks — 0 %"
    assert progress_percent(3, 5) == 60
    assert progress_percent(0, 0) == 0
    assert status_text(OrderStatus.IN_PROGRESS) == "IN PROGRESS"
    assert status_text(OrderStatus.QUEUED) == "QUEUED"
    assert status_text(OrderStatus.COMPLETED) == "COMPLETED"
    assert status_text(OrderStatus.CANCELED) == "CANCELED"


def test_container_tokens_split_on_spaces_and_new_lines():
    assert split_container_tokens("A C\nB  A") == ["A", "C", "B", "A"]
    assert split_container_tokens("  ") == []
    assert order_draft_summary("A C", "B") == "3 containers - 3 tasks"
    assert order_draft_summary("", "") == "0 containers - 0 tasks"


def test_queue_labeled_order_creates_and_retrieves(small_sim):
    order_id, message = small_sim.queue_labeled_order(["NEW"], ["C"])
    assert message == ""
    assert order_id > 0
    order = small_sim.get_orders_view()[0]
    assert order["entering_labels"][0]["label"] == "NEW"
    assert order["exiting_labels"][0]["label"] == "C"

    missing, error = small_sim.queue_labeled_order([], ["NOPE", "GONE", "NOPE"])
    assert missing < 0
    assert error == "Containers not found in warehouse: NOPE, GONE"

    reserved, reserved_error = small_sim.queue_labeled_order([], ["C"])
    assert reserved < 0
    assert reserved_error == "Container not available in warehouse: C"

    second, _message = small_sim.queue_labeled_order(["BOX-A", "BOX-B"], [])
    assert second > 0
    labels = small_sim.get_orders_view()[-1]["entering_labels"]
    assert [item["label"] for item in labels] == ["BOX-A", "BOX-B"]


def test_sort_orders_by_id_and_status():
    orders = [
        {"order_id": 2, "status": OrderStatus.QUEUED},
        {"order_id": 1, "status": OrderStatus.COMPLETED},
        {"order_id": 3, "status": OrderStatus.IN_PROGRESS},
    ]
    assert [order["order_id"] for order in sort_orders(orders)] == [1, 2, 3]
    assert [
        order["order_id"] for order in sort_orders(orders, descending=True)
    ] == [3, 2, 1]
    assert [
        order["order_id"]
        for order in sort_orders(orders, column="status")
    ] == [3, 2, 1]
    assert [
        order["order_id"]
        for order in sort_orders(orders, column="status", descending=True)
    ] == [1, 2, 3]


def test_orders_view_lists_entering_and_exiting_containers(small_sim):
    order_id = small_sim.queue_order([Container(10, "NEW")], [C])
    view = small_sim.get_orders_view()
    assert len(view) == 1
    order = view[0]
    assert order["order_id"] == order_id
    assert order["entering"] == 1
    assert order["exiting"] == 1
    assert order["entering_labels"] == [
        {"label": "NEW", "completed": False, "canceled": False}
    ]
    assert order["exiting_labels"] == [
        {"label": "C", "completed": False, "canceled": False}
    ]
    assert order["num_completed"] == 0
    assert order["num_total"] == 2
    assert order["status"] == OrderStatus.QUEUED
    assert order["can_cancel"]


def test_orders_view_cancel_only_for_open_orders(small_sim):
    queued = small_sim.queue_order([], [A])
    small_sim.step()
    assert small_sim.get_orders_view()[0]["status"] == OrderStatus.IN_PROGRESS
    assert small_sim.get_orders_view()[0]["can_cancel"]

    waiting = small_sim.queue_order([], [C])
    assert small_sim.cancel_order(waiting)
    canceled = small_sim.get_orders_view()[1]
    assert canceled["status"] == OrderStatus.CANCELED
    assert not canceled["can_cancel"]
    assert canceled["exiting_labels"][0]["canceled"]
    assert not canceled["exiting_labels"][0]["completed"]


def test_orders_view_marks_completed_container_labels(small_sim):
    order_id = small_sim.queue_order([Container(10, "NEW")], [C])
    run_until(
        small_sim,
        lambda: small_sim.get_order_info(order_id).num_completed >= 1,
    )
    order = small_sim.get_orders_view()[0]
    labels = order["entering_labels"] + order["exiting_labels"]
    assert any(item["completed"] for item in labels)
    assert all(
        item["completed"] or not item["canceled"] for item in labels
    )
