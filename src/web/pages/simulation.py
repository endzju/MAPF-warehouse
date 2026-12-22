import dash
from dash import Input, Output, Patch, State, callback, ctx, dcc, html, no_update

from utils.enums import SimulationStatus
from web.simulation_runner import (
    advance_realtime,
    get_simulation,
    random_orders_enabled,
    reset_realtime_clock,
    set_random_orders,
    tick_fraction,
)
from web.steering import steer_click
from web.warehouse_figure import build_figure, moving_parts, storage_labels

dash.register_page(__name__, path="/", name="Simulation", order=0)


def layout(**_query):
    """Built per visit so the map and button states are already filled in."""
    simulation = get_simulation()
    state = _page_state(simulation)
    status = state["status"]
    stopped = status == SimulationStatus.STOPPED
    active = status == SimulationStatus.ACTIVE
    paused = status == SimulationStatus.PAUSED
    stopping = status == SimulationStatus.STOPPING
    metrics = state["metrics"]
    badge = "status-badge"
    if active:
        badge += " active"
    elif paused:
        badge += " paused"
    elif stopping:
        badge += " stopping"
    return html.Div(
    className="sim-page",
    children=[
        html.Div(
            className="warehouse-pane",
            children=[
                dcc.Graph(
                    id="warehouse-graph",
                    figure=build_figure(simulation.get_layout(), state),
                    style={"height": "100%"},
                    config={
                        "displayModeBar": False,
                        "doubleClick": False,
                        "scrollZoom": False,
                    },
                )
            ],
        ),
        html.Div(
            className="side-pane",
            children=[
                html.Div(
                    className="panel",
                    children=[
                        html.H2("Stats"),
                        html.Div(
                            className="stat",
                            children=[
                                html.Div(
                                    _efficiency(metrics),
                                    id="stat-efficiency",
                                    className="stat-value",
                                ),
                                html.Div("Efficiency", className="stat-label"),
                            ],
                        ),
                        html.Div(
                            className="stat",
                            children=[
                                html.Div(
                                    f"{metrics['tasks_per_minute']:.1f}/min",
                                    id="stat-throughput",
                                    className="stat-value",
                                ),
                                html.Div("Throughput", className="stat-label"),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    className="panel",
                    children=[
                        html.H2("Simulation"),
                        html.Div(
                            className="status-row",
                            children=[
                                html.Span(
                                    str(status).title(),
                                    id="sim-status",
                                    className=badge,
                                ),
                                html.Span(
                                    _clock(state["time"]),
                                    id="sim-time",
                                    className="sim-time",
                                ),
                            ],
                        ),
                        html.Div(
                            className="buttons",
                            children=[
                                html.Button(
                                    "Start",
                                    id="btn-start",
                                    className="start",
                                    disabled=not stopped,
                                ),
                                html.Button(
                                    "Stop",
                                    id="btn-stop",
                                    className="stop",
                                    disabled=stopped or stopping,
                                ),
                                html.Button(
                                    "Pause",
                                    id="btn-pause",
                                    className="pause",
                                    disabled=not active,
                                ),
                                html.Button(
                                    "Resume",
                                    id="btn-resume",
                                    className="resume",
                                    disabled=not paused,
                                ),
                            ],
                        ),
                        html.Div(
                            className="toggle-row",
                            children=[
                                html.Span("Random order generation"),
                                html.Button(
                                    "",
                                    id="btn-order-gen",
                                    className=(
                                        "toggle on"
                                        if random_orders_enabled()
                                        else "toggle"
                                    ),
                                    n_clicks=0,
                                    title="Random order generation",
                                ),
                            ],
                        ),
                        html.P(
                            "When on, random orders are created while "
                            "the simulation is active.",
                            className="note",
                        ),
                    ],
                ),
                html.Div(
                    className="panel",
                    children=[
                        html.Div(
                            className="steer-head",
                            children=[
                                html.H2("Robot control"),
                                html.Button(
                                    "X",
                                    id="btn-steer-clear",
                                    className="steer-clear",
                                    disabled=True,
                                ),
                            ],
                        ),
                        html.Div(
                            "click a robot",
                            id="steer-empty",
                            className="steer-empty",
                        ),
                        html.Div(
                            id="steer-controls",
                            className="steer-controls",
                            style={"display": "none"},
                            children=[
                                html.Div(
                                    id="steer-summary", className="steer-summary"
                                ),
                                html.Button(
                                    "manual",
                                    id="btn-steer-mode",
                                    className="auto",
                                ),
                                html.Div(id="steer-target", className="steer-target"),
                                html.Div(
                                    className="steer-actions",
                                    id="steer-actions",
                                    style={"display": "none"},
                                    children=[
                                        html.Button(
                                            "Pick",
                                            id="btn-steer-pick",
                                            className="pick",
                                        ),
                                        html.Button(
                                            "Drop",
                                            id="btn-steer-drop",
                                            className="drop",
                                        ),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        dcc.Interval(id="sim-interval", interval=100, disabled=stopped),
        dcc.Store(id="stop-armed", data=False),
        dcc.Store(id="selected-robot"),
        dcc.Store(id="map-click"),
        dcc.Store(id="view-sig"),
    ],
)


def _page_state(simulation, tick_fraction: float = 0.0) -> dict:
    return simulation.get_state(
        tick_fraction=tick_fraction,
        include_orders=False,
        storage_counts=True,
    )


def _view_signature(state: dict, selected_id: int | None, labels: list) -> dict:
    robots = []
    for robot in state["robots"]:
        pos = robot["display_pos"]
        robots.append(
            [
                robot["id"],
                None if pos is None else [round(pos[0], 4), round(pos[1], 4)],
                robot["container"] is not None,
                robot.get("manual_target"),
            ]
        )
    return {"robots": robots, "labels": labels, "selected": selected_id}


def _figure_update(layout, state, selected_id, previous):
    """Full figure on the first draw, then only the parts that moved."""
    labels = storage_labels(layout, state)
    signature = _view_signature(state, selected_id, labels)
    if previous == signature:
        return no_update, no_update
    if previous is None:
        return build_figure(layout, state, selected_id), signature
    scatter, images, shapes = moving_parts(layout, state, selected_id)
    patched = Patch()
    if previous.get("labels") != labels:
        patched["data"][0]["text"] = [["" for _ in row] for row in labels]
    patched["data"][1] = scatter
    patched["layout"]["images"] = images
    patched["layout"]["shapes"] = shapes
    return patched, signature


def _efficiency(metrics: dict) -> str:
    efficiency = metrics["efficiency"]
    if efficiency is None:
        return "—"
    return f"{100 * efficiency:.0f}%"


def _clock(seconds: float) -> str:
    whole = int(seconds)
    return f"{whole // 60:02d}:{whole % 60:02d}"


@callback(
    Output("warehouse-graph", "figure"),
    Output("stat-efficiency", "children"),
    Output("stat-throughput", "children"),
    Output("sim-status", "children"),
    Output("sim-status", "className"),
    Output("sim-time", "children"),
    Output("btn-stop", "children"),
    Output("btn-stop", "className"),
    Output("stop-armed", "data"),
    Output("btn-start", "disabled"),
    Output("btn-stop", "disabled"),
    Output("btn-pause", "disabled"),
    Output("btn-resume", "disabled"),
    Output("steer-empty", "style"),
    Output("steer-controls", "style"),
    Output("steer-summary", "children"),
    Output("btn-steer-mode", "children"),
    Output("btn-steer-mode", "className"),
    Output("steer-target", "children"),
    Output("steer-actions", "style"),
    Output("btn-steer-pick", "disabled"),
    Output("btn-steer-drop", "disabled"),
    Output("btn-steer-clear", "disabled"),
    Output("sim-interval", "disabled"),
    Output("view-sig", "data"),
    Input("sim-interval", "n_intervals"),
    Input("btn-start", "n_clicks"),
    Input("btn-stop", "n_clicks"),
    Input("btn-pause", "n_clicks"),
    Input("btn-resume", "n_clicks"),
    Input("selected-robot", "data"),
    State("stop-armed", "data"),
    State("view-sig", "data"),
)
def update_simulation(
    _n,
    _start,
    _stop,
    _pause,
    _resume,
    selected,
    stop_armed,
    view_sig,
):
    simulation = get_simulation()
    selected_id, visit = _selection(selected)
    trigger = ctx.triggered_id
    armed = bool(stop_armed)
    if trigger == "btn-start":
        armed = False
        simulation.start()
        reset_realtime_clock()
    elif trigger == "btn-stop":
        if simulation.status == SimulationStatus.STOPPING:
            armed = False
        elif armed:
            armed = False
            simulation.request_stop()
            reset_realtime_clock()
        elif simulation.status != SimulationStatus.STOPPED:
            armed = True
    elif trigger == "btn-pause":
        armed = False
        simulation.pause()
    elif trigger == "btn-resume":
        armed = False
        simulation.resume()
        reset_realtime_clock()
    elif trigger == "sim-interval":
        advance_realtime()

    fraction = tick_fraction() if trigger == "sim-interval" else 0.0
    steer = simulation.robot_steer(selected_id)
    if steer is None or (visit is not None and steer["visit"] != visit):
        steer = None
        selected_id = None
    state = _page_state(simulation, tick_fraction=fraction)
    status = state["status"]
    if status == SimulationStatus.STOPPING:
        armed = False
    badge = "status-badge"
    if status == SimulationStatus.ACTIVE:
        badge += " active"
    elif status == SimulationStatus.PAUSED:
        badge += " paused"
    elif status == SimulationStatus.STOPPING:
        badge += " stopping"

    stopping = status == SimulationStatus.STOPPING
    stopped = status == SimulationStatus.STOPPED

    metrics = state["metrics"]
    throughput = f"{metrics['tasks_per_minute']:.1f}/min"
    shown = {"display": "block"}
    hidden = {"display": "none"}
    manual = bool(steer and steer["manual"])
    arrived = bool(steer and steer["arrived"])
    layout = simulation.get_layout()
    figure, signature = _figure_update(layout, state, selected_id, view_sig)
    running = status in (SimulationStatus.ACTIVE, SimulationStatus.STOPPING)
    return (
        figure,
        _efficiency(metrics),
        throughput,
        str(status).title(),
        badge,
        _clock(state["time"]),
        "confirm" if armed else "Stop",
        "confirm" if armed else "stop",
        armed,
        status != SimulationStatus.STOPPED,
        stopped or stopping,
        status != SimulationStatus.ACTIVE,
        status != SimulationStatus.PAUSED,
        hidden if steer else shown,
        shown if steer else hidden,
        (
            f"Robot {steer['id']} · {'manual' if manual else 'auto'}"
            if steer
            else ""
        ),
        "auto" if manual else "manual",
        "manual" if manual else "auto",
        _target_text(steer),
        shown if arrived else hidden,
        not bool(steer and steer["can_pick"]),
        not bool(steer and steer["can_drop"]),
        steer is None,
        not running,
        signature,
    )


@callback(
    Output("selected-robot", "data"),
    Input("map-click", "data"),
    Input("btn-steer-clear", "n_clicks"),
    Input("btn-steer-mode", "n_clicks"),
    Input("btn-steer-pick", "n_clicks"),
    Input("btn-steer-drop", "n_clicks"),
    State("selected-robot", "data"),
)
def steer_robot(click, _clear, _mode, _pick, _drop, selected):
    """Handles map clicks without waiting for the simulation frame."""
    trigger = ctx.triggered_id
    graph_click = None
    if trigger == "map-click" and click:
        graph_click = {"points": [{"customdata": click["customdata"]}]}
        trigger = "warehouse-graph"
    simulation = get_simulation()
    chosen = steer_click(simulation, trigger, graph_click, _selection(selected)[0])
    if chosen is None:
        return None
    steer = simulation.robot_steer(chosen)
    if steer is None:
        return None
    return {"id": chosen, "visit": steer["visit"]}


def _selection(selected) -> tuple[int | None, int | None]:
    """The stored robot, and which warehouse visit that selection belongs to."""
    if selected is None:
        return None, None
    if isinstance(selected, int):
        return selected, None
    return selected.get("id"), selected.get("visit")


def _target_text(steer: dict | None) -> str:
    if not steer or not steer["manual"]:
        return ""
    if steer["target"] is None:
        return "click a cell"
    x, y = steer["target"]
    return f"Target ({x}, {y})"


@callback(
    Output("btn-order-gen", "className"),
    Input("btn-order-gen", "n_clicks"),
    prevent_initial_call=True,
)
def toggle_random_orders(_clicks):
    enabled = not random_orders_enabled()
    set_random_orders(enabled)
    return "toggle on" if enabled else "toggle"
