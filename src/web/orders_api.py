"""HTTP API for warehouse orders and stored container labels."""

from flask import Flask, jsonify, request

from web.simulation_runner import get_simulation

IMPORT_FIELD = "containers_to_import"
EXPORT_FIELD = "containers_to_export"


def register_orders_api(server: Flask) -> None:
    """Adds order and warehouse routes to the Dash Flask server."""

    @server.post("/api/orders")
    def add_order():
        try:
            payload = request.get_json(silent=True)
            importing, exporting = parse_order_payload(payload)
            order_id, message = get_simulation().queue_labeled_order(
                importing, exporting
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            return jsonify({"error": "Internal server error."}), 500
        if order_id < 0:
            return jsonify({"error": message}), 400
        return jsonify({"order_id": order_id}), 201

    @server.get("/api/orders/<int:order_id>")
    def get_order(order_id: int):
        try:
            info = get_simulation().get_order_info(order_id)
        except Exception:
            return jsonify({"error": "Internal server error."}), 500
        if info is None:
            return jsonify({"error": "Order not found."}), 404
        return jsonify(
            {
                "order_id": info.order_id,
                "status": str(info.order_status),
                "completed_tasks": info.num_completed,
                "total_tasks": info.num_total,
            }
        ), 200

    @server.get("/api/warehouse")
    def get_warehouse():
        try:
            labels = stored_container_labels(
                get_simulation().get_container_catalog()
            )
        except Exception:
            return jsonify({"error": "Internal server error."}), 500
        return jsonify(labels), 200


def stored_container_labels(catalog: list[dict]) -> list[str]:
    """Labels of containers currently stored in the warehouse."""
    labels = []
    for item in catalog:
        labels.extend([item["label"]] * int(item.get("in_stock") or 0))
    return labels


def parse_order_payload(payload) -> tuple[list[str], list[str]]:
    """Reads import and export container names from a JSON body."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")
    return (
        _container_names(payload, IMPORT_FIELD),
        _container_names(payload, EXPORT_FIELD),
    )


def _container_names(payload: dict, field: str) -> list[str]:
    if field not in payload:
        raise ValueError(f"Missing field: {field}.")
    value = payload[field]
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of container names.")
    names = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field} must contain non-empty container names.")
        names.append(item.strip())
    return names
