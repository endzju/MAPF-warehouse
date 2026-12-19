import dash
from dash import Input, Output, State, callback, ctx, dcc, html, no_update

from simulation.config_manager import config_manager
from utils.enums import PlacementStrategy
from web.config_form import (
    config_locked,
    lock_message,
    network_files,
    network_folders,
    save_form,
    warehouse_choices,
)

dash.register_page(__name__, path="/configuration", name="Configuration", order=1)

_TIME_FIELDS = (
    ("cfg-move-time", "Move time", "MOVE_TIME"),
    ("cfg-wait-time", "Wait time", "WAIT_TIME"),
    ("cfg-enter-time", "Time to enter", "TIME_TO_ENTER"),
    ("cfg-leave-time", "Time to leave", "TIME_TO_LEAVE"),
    ("cfg-base-shelf", "Base shelf interaction time", "BASE_SHELL_INTERACTION_TIME"),
    (
        "cfg-per-level",
        "Per-level shelf interaction time",
        "PER_LEVEL_SHELL_INTERACTION_TIME",
    ),
)


def layout(**_query):
    """Built per visit so the form shows the saved config and lock state."""
    config_manager.reload()
    locked = config_locked()
    data = config_manager.as_dict()
    warehouse = str(data["WAREHOUSE_PATH"])
    maps = warehouse_choices()
    folders = network_folders()
    folder = str(data["NEURAL_NETWORK_FOLDER"])
    files = network_files(folder)
    network_file = str(data["NEURAL_NETWORK_FILE"])
    return html.Div(
        className="config-page",
        children=[
            html.Div(
                className="panel",
                children=[
                    html.H2("Configuration"),
                    html.P(
                        "Saving writes the editable values to config.json. "
                        "Warehouse and network files are chosen from the "
                        "server disk, the machine running this site. A file "
                        "that exists only on the computer viewing the page "
                        "cannot be selected here.",
                        className="note",
                    ),
                    html.P(
                        lock_message(),
                        id="cfg-lock",
                        className="config-lock",
                        style={} if locked else {"display": "none"},
                    ),
                    html.H3("Warehouse"),
                    _label("Map file on the server"),
                    dcc.Dropdown(
                        id="cfg-warehouse-choice",
                        options=maps,
                        value=warehouse if warehouse in maps else None,
                        clearable=False,
                        disabled=locked,
                    ),
                    _label("Warehouse path"),
                    dcc.Input(
                        id="cfg-warehouse-path",
                        type="text",
                        value=warehouse,
                        disabled=locked,
                        debounce=False,
                        className="config-input",
                    ),
                    html.H3("Network"),
                    _label("Network folder on the server"),
                    dcc.Dropdown(
                        id="cfg-network-folder",
                        options=folders,
                        value=folder if folder in folders else None,
                        clearable=False,
                        disabled=locked,
                    ),
                    _label("Network file on the server"),
                    dcc.Dropdown(
                        id="cfg-network-file",
                        options=files,
                        value=network_file if network_file in files else None,
                        clearable=False,
                        disabled=locked,
                    ),
                    html.Div(
                        className="config-pair",
                        children=[
                            html.Div(
                                children=[
                                    _label("Max robots"),
                                    dcc.Input(
                                        id="cfg-max-robots",
                                        type="number",
                                        min=1,
                                        step=1,
                                        value=data["MAX_ROBOTS"],
                                        disabled=locked,
                                        debounce=False,
                                        className="config-input",
                                    ),
                                ]
                            ),
                            html.Div(
                                children=[
                                    _label("Placement strategy"),
                                    dcc.Dropdown(
                                        id="cfg-placement",
                                        options=[
                                            item.value
                                            for item in PlacementStrategy
                                        ],
                                        value=str(data["PLACEMENT_STRATEGY"]),
                                        clearable=False,
                                        disabled=locked,
                                    ),
                                ]
                            ),
                        ],
                    ),
                    html.H3("Timing"),
                    html.P("all durations are in seconds", className="note"),
                    html.Div(
                        className="config-times",
                        children=[
                            html.Div(
                                children=[
                                    _label(label),
                                    dcc.Input(
                                        id=field_id,
                                        type="number",
                                        min=0,
                                        step=0.1,
                                        value=data[key],
                                        disabled=locked,
                                        debounce=False,
                                        className="config-input",
                                    ),
                                ]
                            )
                            for field_id, label, key in _TIME_FIELDS
                        ],
                    ),
                    html.Button(
                        "Save",
                        id="cfg-save",
                        className="config-save",
                        n_clicks=0,
                        disabled=locked,
                    ),
                    html.P(id="cfg-message", className="config-message"),
                ],
            ),
            dcc.Store(id="cfg-locked", data=locked),
            dcc.Interval(id="cfg-interval", interval=500),
        ],
    )


def _label(text: str):
    return html.Label(text, className="config-label")


_LOCKABLE = (
    "cfg-warehouse-choice",
    "cfg-warehouse-path",
    "cfg-network-folder",
    "cfg-network-file",
    "cfg-max-robots",
    "cfg-placement",
    "cfg-move-time",
    "cfg-wait-time",
    "cfg-enter-time",
    "cfg-leave-time",
    "cfg-base-shelf",
    "cfg-per-level",
    "cfg-save",
)


@callback(
    Output("cfg-lock", "children"),
    Output("cfg-lock", "style"),
    Output("cfg-locked", "data"),
    *[Output(field_id, "disabled") for field_id in _LOCKABLE],
    Input("cfg-interval", "n_intervals"),
    State("cfg-locked", "data"),
)
def refresh_lock(_n, was_locked):
    locked = config_locked()
    if was_locked is locked:
        skip = (no_update,) * (3 + len(_LOCKABLE))
        return skip
    style = {} if locked else {"display": "none"}
    return (lock_message(), style, locked, *[locked] * len(_LOCKABLE))


@callback(
    Output("cfg-warehouse-path", "value"),
    Input("cfg-warehouse-choice", "value"),
)
def fill_warehouse_path(choice):
    if not choice or ctx.triggered_id != "cfg-warehouse-choice":
        return no_update
    return choice


@callback(
    Output("cfg-network-file", "options"),
    Output("cfg-network-file", "value"),
    Input("cfg-network-folder", "value"),
    State("cfg-network-file", "value"),
)
def fill_network_files(folder, current):
    files = network_files(folder)
    if current in files:
        return files, current
    return files, files[0] if files else None


@callback(
    Output("cfg-message", "children"),
    Output("cfg-message", "className"),
    Input("cfg-save", "n_clicks"),
    State("cfg-warehouse-path", "value"),
    State("cfg-network-folder", "value"),
    State("cfg-network-file", "value"),
    State("cfg-max-robots", "value"),
    State("cfg-placement", "value"),
    State("cfg-move-time", "value"),
    State("cfg-wait-time", "value"),
    State("cfg-enter-time", "value"),
    State("cfg-leave-time", "value"),
    State("cfg-base-shelf", "value"),
    State("cfg-per-level", "value"),
    prevent_initial_call=True,
)
def save_configuration(
    clicks,
    warehouse_path,
    network_folder,
    network_file,
    max_robots,
    placement,
    move_time,
    wait_time,
    enter_time,
    leave_time,
    base_shelf,
    per_level,
):
    if not clicks:
        return no_update, no_update
    try:
        message = save_form(
            {
                "warehouse_path": warehouse_path,
                "network_folder": network_folder,
                "network_file": network_file,
                "max_robots": max_robots,
                "placement": placement,
                "move_time": move_time,
                "wait_time": wait_time,
                "enter_time": enter_time,
                "leave_time": leave_time,
                "base_shelf": base_shelf,
                "per_level": per_level,
            }
        )
    except Exception as exc:
        return str(exc), "config-message error"
    return message, "config-message saved"
