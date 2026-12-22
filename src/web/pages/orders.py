import dash
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update

from utils.enums import SimulationStatus
from web.orders_view import (
    containers_text,
    order_draft_summary,
    progress_percent,
    progress_text,
    sort_orders,
    split_container_tokens,
    status_text,
)
from web.simulation_runner import (
    advance_realtime,
    existing_simulation,
    get_simulation,
)

dash.register_page(__name__, path="/orders", name="Orders", order=3)

_DEFAULT_SORT = {"column": "order_id", "descending": False}


def layout(**_query):
    """Built per visit so the table already shows the current orders."""
    return html.Div(
        className="orders-page",
        children=[
            html.Div(
                className="panel",
                children=[
                    html.Div(
                        className="orders-head",
                        children=[
                            html.H2("Orders"),
                            html.Button(
                                "Add order",
                                id="btn-add-order",
                                className="order-add",
                                n_clicks=0,
                            ),
                        ],
                    ),
                    html.Div(
                        id="orders-table",
                        children=_table(_orders(), [], _DEFAULT_SORT),
                    ),
                ],
            ),
            html.Div(
                id="order-popup",
                className="order-popup-backdrop",
                style={"display": "none"},
                children=[
                    html.Div(
                        className="order-popup",
                        children=[
                            html.Button(
                                "X",
                                id="btn-order-popup-close",
                                className="order-popup-close",
                                n_clicks=0,
                            ),
                            html.P(
                                "Enter containers to move.",
                                className="order-popup-hint",
                            ),
                            html.Label(
                                "Entering warehouse",
                                className="config-label",
                            ),
                            dcc.Textarea(
                                id="order-entering",
                                className="order-popup-input",
                            ),
                            html.Label(
                                "Exiting warehouse",
                                className="config-label",
                            ),
                            dcc.Textarea(
                                id="order-exiting",
                                className="order-popup-input",
                            ),
                            html.P(
                                order_draft_summary("", ""),
                                id="order-draft-summary",
                                className="order-popup-summary",
                            ),
                            html.P(
                                id="order-popup-message",
                                className="config-message error",
                            ),
                            html.Button(
                                "Create order",
                                id="btn-create-order",
                                className="order-create",
                                n_clicks=0,
                            ),
                        ],
                    )
                ],
            ),
            dcc.Interval(id="orders-interval", interval=500),
            dcc.Store(id="orders-expanded", data=[]),
            dcc.Store(id="orders-refresh", data=0),
            dcc.Store(id="orders-sort", data=_DEFAULT_SORT),
            dcc.Store(id="orders-popup-open", data=False),
        ],
    )


def _orders() -> list[dict]:
    simulation = existing_simulation()
    if simulation is None:
        return []
    if simulation.status in (
        SimulationStatus.ACTIVE,
        SimulationStatus.STOPPING,
    ):
        advance_realtime()
    return simulation.get_orders_view()


def _table(orders: list[dict], expanded: list[int], sort: dict | None):
    sort = sort or _DEFAULT_SORT
    opened = set(expanded or [])
    rows = []
    if not orders:
        rows.append(
            html.Tr(
                html.Td(
                    "No orders yet.",
                    colSpan=5,
                    className="orders-empty",
                )
            )
        )
    for order in sort_orders(
        orders, sort.get("column", "order_id"), bool(sort.get("descending"))
    ):
        order_id = order["order_id"]
        rows.append(_order_row(order, order_id in opened))
        if order_id in opened:
            rows.append(_details_row(order))
    return html.Table(
        className="orders-table",
        children=[
            html.Thead(
                html.Tr(
                    [
                        html.Th(_sort_button("order_id", "Order ID", sort)),
                        html.Th("Containers"),
                        html.Th("Task progress"),
                        html.Th(_sort_button("status", "Status", sort)),
                        html.Th("Actions"),
                    ]
                )
            ),
            html.Tbody(rows),
        ],
    )


def _sort_button(column: str, label: str, sort: dict):
    active = sort.get("column") == column
    arrow = ""
    if active:
        arrow = " ↓" if sort.get("descending") else " ↑"
    class_name = "orders-sort active" if active else "orders-sort"
    return html.Button(
        f"{label}{arrow}",
        id=f"orders-sort-{column}",
        className=class_name,
        n_clicks=0,
    )


def _order_row(order: dict, expanded: bool):
    order_id = order["order_id"]
    status = order["status"]
    actions = [
        html.Button(
            "Hide details" if expanded else "View details",
            id={"type": "order-details", "index": order_id},
            className="order-details",
            n_clicks=0,
        )
    ]
    if order["can_cancel"]:
        actions.append(
            html.Button(
                "Cancel",
                id={"type": "order-cancel", "index": order_id},
                className="order-cancel",
                n_clicks=0,
            )
        )
    return html.Tr(
        className="order-row",
        children=[
            html.Td(str(order_id)),
            html.Td(containers_text(order["entering"], order["exiting"])),
            html.Td(_progress_cell(order)),
            html.Td(
                html.Span(
                    status_text(status),
                    className=f"order-status {str(status).lower()}",
                )
            ),
            html.Td(html.Div(actions, className="order-actions")),
        ],
    )


def _progress_cell(order: dict):
    completed = order["num_completed"]
    total = order["num_total"]
    percent = progress_percent(completed, total)
    return html.Div(
        className="order-progress",
        children=[
            html.Div(progress_text(completed, total)),
            html.Div(
                className="order-progress-track",
                children=[
                    html.Div(
                        className="order-progress-fill",
                        style={"width": f"{percent}%"},
                    )
                ],
            ),
        ],
    )


def _label_cell(item: dict | None):
    if not item:
        return html.Td("")
    classes = []
    if item["completed"]:
        classes.append("completed")
    elif item["canceled"]:
        classes.append("canceled")
    return html.Td(item["label"], className=" ".join(classes) or None)


def _details_row(order: dict):
    entering = order["entering_labels"]
    exiting = order["exiting_labels"]
    height = max(len(entering), len(exiting), 1)
    body = []
    for index in range(height):
        body.append(
            html.Tr(
                [
                    _label_cell(
                        entering[index] if index < len(entering) else None
                    ),
                    _label_cell(
                        exiting[index] if index < len(exiting) else None
                    ),
                ]
            )
        )
    return html.Tr(
        className="order-details-row",
        children=[
            html.Td(
                colSpan=5,
                children=[
                    html.Table(
                        className="order-containers",
                        children=[
                            html.Thead(
                                html.Tr(
                                    [
                                        html.Th("Entering"),
                                        html.Th("Exiting"),
                                    ]
                                )
                            ),
                            html.Tbody(body),
                        ],
                    )
                ],
            )
        ],
    )


def _clicked_index():
    triggered = ctx.triggered_id
    if not isinstance(triggered, dict):
        return None
    value = ctx.triggered[0]["value"] if ctx.triggered else None
    if not value:
        return None
    return triggered.get("index")


@callback(
    Output("orders-expanded", "data"),
    Input({"type": "order-details", "index": ALL}, "n_clicks"),
    State("orders-expanded", "data"),
    prevent_initial_call=True,
)
def toggle_details(_clicks, expanded):
    order_id = _clicked_index()
    if order_id is None:
        return no_update
    opened = list(expanded or [])
    if order_id in opened:
        opened.remove(order_id)
    else:
        opened.append(order_id)
    return opened


@callback(
    Output("orders-refresh", "data", allow_duplicate=True),
    Input({"type": "order-cancel", "index": ALL}, "n_clicks"),
    State("orders-refresh", "data"),
    prevent_initial_call=True,
)
def cancel_order(_clicks, refresh):
    order_id = _clicked_index()
    if order_id is None:
        return no_update
    simulation = existing_simulation()
    if simulation is not None:
        simulation.cancel_order(order_id)
    return (refresh or 0) + 1


@callback(
    Output("orders-sort", "data"),
    Input("orders-sort-order_id", "n_clicks"),
    Input("orders-sort-status", "n_clicks"),
    State("orders-sort", "data"),
    prevent_initial_call=True,
)
def change_sort(_id_clicks, _status_clicks, sort):
    trigger = ctx.triggered_id
    value = ctx.triggered[0]["value"] if ctx.triggered else None
    if not value or trigger not in (
        "orders-sort-order_id",
        "orders-sort-status",
    ):
        return no_update
    column = "status" if trigger == "orders-sort-status" else "order_id"
    current = sort or _DEFAULT_SORT
    descending = (
        not current.get("descending")
        if current.get("column") == column
        else False
    )
    return {"column": column, "descending": descending}


@callback(
    Output("orders-table", "children"),
    Input("orders-interval", "n_intervals"),
    Input("orders-expanded", "data"),
    Input("orders-refresh", "data"),
    Input("orders-sort", "data"),
)
def refresh_orders(_n, expanded, _refresh, sort):
    return _table(_orders(), expanded or [], sort or _DEFAULT_SORT)


@callback(
    Output("orders-popup-open", "data", allow_duplicate=True),
    Output("order-entering", "value"),
    Output("order-exiting", "value"),
    Output("order-popup-message", "children", allow_duplicate=True),
    Input("btn-add-order", "n_clicks"),
    Input("btn-order-popup-close", "n_clicks"),
    prevent_initial_call=True,
)
def toggle_order_popup(_open, _close):
    if ctx.triggered_id == "btn-add-order":
        return True, "", "", ""
    return False, no_update, no_update, ""


@callback(
    Output("order-popup", "style"),
    Input("orders-popup-open", "data"),
)
def show_order_popup(opened):
    if opened:
        return {"display": "flex"}
    return {"display": "none"}


@callback(
    Output("order-draft-summary", "children"),
    Input("order-entering", "value"),
    Input("order-exiting", "value"),
)
def update_order_summary(entering, exiting):
    return order_draft_summary(entering, exiting)


@callback(
    Output("orders-popup-open", "data", allow_duplicate=True),
    Output("order-popup-message", "children", allow_duplicate=True),
    Output("orders-refresh", "data", allow_duplicate=True),
    Input("btn-create-order", "n_clicks"),
    State("order-entering", "value"),
    State("order-exiting", "value"),
    State("orders-refresh", "data"),
    prevent_initial_call=True,
)
def create_order(_clicks, entering, exiting, refresh):
    simulation = get_simulation()
    order_id, message = simulation.queue_labeled_order(
        split_container_tokens(entering),
        split_container_tokens(exiting),
    )
    if order_id < 0:
        return True, message, no_update
    return False, "", (refresh or 0) + 1
