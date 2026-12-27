import pytest

from helpers import run_until
from utils.enums import OrderStatus
from web.app import server
from web.orders_api import parse_order_payload


@pytest.fixture
def client(small_sim, monkeypatch):
    monkeypatch.setattr("web.orders_api.get_simulation", lambda: small_sim)
    return server.test_client()


def test_parse_order_payload_reads_import_and_export_lists():
    importing, exporting = parse_order_payload(
        {
            "containers_to_import": ["Pojemnik A", "Pojemnik B"],
            "containers_to_export": ["Pojemnik C", "Pojemnik D"],
        }
    )
    assert importing == ["Pojemnik A", "Pojemnik B"]
    assert exporting == ["Pojemnik C", "Pojemnik D"]


def test_post_order_returns_created_id(client, small_sim):
    response = client.post(
        "/api/orders",
        json={
            "containers_to_import": ["Pojemnik A", "Pojemnik B"],
            "containers_to_export": ["C"],
        },
    )
    assert response.status_code == 201
    body = response.get_json()
    assert body["order_id"] > 0
    order = small_sim.get_orders_view()[0]
    assert order["order_id"] == body["order_id"]
    assert [item["label"] for item in order["entering_labels"]] == [
        "Pojemnik A",
        "Pojemnik B",
    ]
    assert [item["label"] for item in order["exiting_labels"]] == ["C"]


def test_post_order_rejects_invalid_body(client):
    missing = client.post("/api/orders", json={"containers_to_import": ["A"]})
    assert missing.status_code == 400
    assert "containers_to_export" in missing.get_json()["error"]

    wrong_type = client.post(
        "/api/orders",
        json={
            "containers_to_import": "Pojemnik A",
            "containers_to_export": [],
        },
    )
    assert wrong_type.status_code == 400

    empty = client.post(
        "/api/orders",
        json={"containers_to_import": [], "containers_to_export": []},
    )
    assert empty.status_code == 400
    assert empty.get_json()["error"] == "Enter at least one container."

    not_json = client.post("/api/orders", data="not json")
    assert not_json.status_code == 400


def test_post_order_rejects_unknown_export_container(client):
    response = client.post(
        "/api/orders",
        json={
            "containers_to_import": [],
            "containers_to_export": ["Pojemnik C"],
        },
    )
    assert response.status_code == 400
    assert "Pojemnik C" in response.get_json()["error"]


def test_post_order_returns_500_when_queue_fails(client, small_sim, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("queue failed")

    monkeypatch.setattr(small_sim, "queue_labeled_order", boom)
    response = client.post(
        "/api/orders",
        json={
            "containers_to_import": ["Pojemnik A"],
            "containers_to_export": [],
        },
    )
    assert response.status_code == 500
    assert response.get_json()["error"] == "Internal server error."


def test_get_order_returns_id_status_and_task_counts(client):
    created = client.post(
        "/api/orders",
        json={
            "containers_to_import": ["Pojemnik A"],
            "containers_to_export": ["C"],
        },
    )
    order_id = created.get_json()["order_id"]
    response = client.get(f"/api/orders/{order_id}")
    assert response.status_code == 200
    assert response.get_json() == {
        "order_id": order_id,
        "status": "QUEUED",
        "completed_tasks": 0,
        "total_tasks": 2,
    }


def test_get_order_returns_in_progress_after_activation(client, small_sim):
    created = client.post(
        "/api/orders",
        json={
            "containers_to_import": [],
            "containers_to_export": ["C"],
        },
    )
    order_id = created.get_json()["order_id"]
    small_sim.step()
    response = client.get(f"/api/orders/{order_id}")
    assert response.status_code == 200
    assert response.get_json() == {
        "order_id": order_id,
        "status": "IN_PROGRESS",
        "completed_tasks": 0,
        "total_tasks": 1,
    }


def test_get_order_returns_completed_task_counts(client, small_sim):
    created = client.post(
        "/api/orders",
        json={
            "containers_to_import": ["Pojemnik A"],
            "containers_to_export": ["C"],
        },
    )
    order_id = created.get_json()["order_id"]
    run_until(
        small_sim,
        lambda: small_sim.get_order_info(order_id).order_status
        == OrderStatus.COMPLETED,
    )
    response = client.get(f"/api/orders/{order_id}")
    assert response.status_code == 200
    assert response.get_json() == {
        "order_id": order_id,
        "status": "COMPLETED",
        "completed_tasks": 2,
        "total_tasks": 2,
    }


def test_get_order_returns_404_when_missing(client):
    response = client.get("/api/orders/15")
    assert response.status_code == 404
    assert response.get_json()["error"] == "Order not found."


def test_get_order_returns_500_when_lookup_fails(client, small_sim, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("lookup failed")

    monkeypatch.setattr(small_sim, "get_order_info", boom)
    response = client.get("/api/orders/1")
    assert response.status_code == 500
    assert response.get_json()["error"] == "Internal server error."


def test_get_warehouse_returns_stored_container_labels(client):
    response = client.get("/api/warehouse")
    assert response.status_code == 200
    assert response.get_json() == ["A", "B", "C"]


def test_get_warehouse_returns_500_when_catalog_fails(
    client, small_sim, monkeypatch
):
    def boom(*_args, **_kwargs):
        raise RuntimeError("catalog failed")

    monkeypatch.setattr(small_sim, "get_container_catalog", boom)
    response = client.get("/api/warehouse")
    assert response.status_code == 500
    assert response.get_json()["error"] == "Internal server error."
