"""Warehouse container search helpers for the Simulation page."""

from collections import defaultdict


def warehouse_items(catalog: list[dict]) -> list[dict]:
    """Labels currently stored in the warehouse, with their quantities."""
    counts: dict[str, int] = defaultdict(int)
    for item in catalog:
        quantity = int(item.get("in_stock") or 0)
        if quantity <= 0:
            continue
        label = str(item.get("label") or "")
        counts[label] += quantity
    return [
        {"label": label, "quantity": quantity}
        for label, quantity in counts.items()
    ]


def filter_items(items: list[dict], query: str | None) -> list[dict]:
    """Keeps items whose label contains the search text."""
    needle = str(query or "").strip().lower()
    if not needle:
        return list(items)
    return [item for item in items if needle in str(item["label"]).lower()]


def sort_items(
    items: list[dict], column: str = "label", descending: bool = False
) -> list[dict]:
    """Sort by label or by quantity, then by label."""
    if column == "quantity":
        ordered = sorted(
            items,
            key=lambda item: (
                int(item["quantity"]),
                str(item["label"]).lower(),
                str(item["label"]),
            ),
        )
    else:
        ordered = sorted(
            items,
            key=lambda item: (
                str(item["label"]).lower(),
                str(item["label"]),
            ),
        )
    if descending:
        ordered.reverse()
    return ordered
