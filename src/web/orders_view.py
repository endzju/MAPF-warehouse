from utils.enums import OrderStatus

_STATUS_LABELS = {
    OrderStatus.IN_PROGRESS: "IN PROGRESS",
    OrderStatus.QUEUED: "QUEUED",
    OrderStatus.COMPLETED: "COMPLETED",
    OrderStatus.CANCELED: "CANCELED",
}


def containers_text(entering: int, exiting: int) -> str:
    return f"{entering} entering / {exiting} exiting"


def progress_percent(completed: int, total: int) -> int:
    if total <= 0:
        return 0
    return round(100 * completed / total)


def progress_text(completed: int, total: int) -> str:
    return f"{completed}/{total} tasks — {progress_percent(completed, total)} %"


def status_text(status: OrderStatus | str) -> str:
    return _STATUS_LABELS.get(status, str(status).replace("_", " "))


_STATUS_ORDER = {
    OrderStatus.IN_PROGRESS: 0,
    OrderStatus.QUEUED: 1,
    OrderStatus.COMPLETED: 2,
    OrderStatus.CANCELED: 3,
}


def split_container_tokens(text: str | None) -> list[str]:
    """Split container labels on spaces or new lines."""
    if not text:
        return []
    return [part for part in text.split() if part]


def order_draft_summary(entering: str | None, exiting: str | None) -> str:
    count = len(split_container_tokens(entering)) + len(
        split_container_tokens(exiting)
    )
    return f"{count} containers - {count} tasks"


def sort_orders(
    orders: list[dict], column: str = "order_id", descending: bool = False
) -> list[dict]:
    """Sort by order id or by status, then by order id."""
    if column == "status":
        ordered = sorted(
            orders,
            key=lambda order: (
                _STATUS_ORDER.get(order["status"], 99),
                order["order_id"],
            ),
        )
    else:
        ordered = sorted(orders, key=lambda order: order["order_id"])
    if descending:
        ordered.reverse()
    return ordered
