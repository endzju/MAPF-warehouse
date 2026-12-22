import dash
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update

from web.warehouse_editor import (
    DEFAULT_CAPACITY,
    create_map,
    current_map_file,
    editor_fields,
    figure_data,
    has_map,
    load_map,
    map_choices,
    paint_cell,
    save_map,
)
from web.warehouse_figure import build_figure

dash.register_page(__name__, path="/warehouse", name="Warehouse", order=2)

CELL_TYPES = (
    ("output", "output depot"),
    ("input", "input depot"),
    ("storage", "storage"),
    ("floor", "floor"),
    ("wall", "wall"),
)


def layout(**_query):
    fields = editor_fields()
    maps = map_choices()
    selected = current_map_file()
    return html.Div(
        className="sim-page",
        children=[
            html.Div(
                className="warehouse-pane",
                children=[
                    dcc.Graph(
                        id="warehouse-editor-graph",
                        figure=_figure(),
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
                            _label("Map file on the server"),
                            dcc.Dropdown(
                                id="wh-map-choice",
                                options=maps,
                                value=selected if selected in maps else None,
                                clearable=False,
                            ),
                            html.Button(
                                "Load",
                                id="wh-load",
                                className="load warehouse-load",
                                n_clicks=0,
                            ),
                            html.Div(
                                className="config-pair",
                                children=[
                                    _field("Height", "wh-height", fields["height"]),
                                    _field("Width", "wh-width", fields["width"]),
                                ],
                            ),
                            _label("Name"),
                            dcc.Input(
                                id="wh-name",
                                type="text",
                                value=fields["name"],
                                debounce=False,
                                className="config-input",
                            ),
                            html.Div(
                                className="warehouse-actions",
                                children=[
                                    html.Button(
                                        "Create",
                                        id="wh-create",
                                        className="create",
                                        n_clicks=0,
                                    ),
                                    html.Button(
                                        "Save",
                                        id="wh-save",
                                        className="save",
                                        n_clicks=0,
                                    ),
                                ],
                            ),
                            html.P(id="wh-message", className="config-message"),
                        ],
                    ),
                    html.Div(
                        className="panel",
                        children=[
                            html.H2("Select cell type"),
                            html.Div(
                                className="cell-types",
                                children=[
                                    _cell_choice(kind, label)
                                    for kind, label in CELL_TYPES
                                ],
                            ),
                        ],
                    ),
                    dcc.Store(id="wh-cell-type", data="floor"),
                    dcc.Store(id="wh-map-click"),
                ],
            ),
        ],
    )


def _figure() -> dict:
    if not has_map():
        return {
            "data": [],
            "layout": {
                "paper_bgcolor": "#f7f5f0",
                "plot_bgcolor": "#f7f5f0",
                "xaxis": {"visible": False},
                "yaxis": {"visible": False},
            },
        }
    layout_data, state = figure_data()
    return build_figure(layout_data, state)


def _label(text: str):
    return html.Label(text, className="config-label")


def _field(label: str, field_id: str, value: int):
    return html.Div(
        children=[
            _label(label),
            dcc.Input(
                id=field_id,
                type="number",
                min=1,
                step=1,
                value=value,
                debounce=False,
                className="config-input",
            ),
        ]
    )


def _cell_choice(kind: str, label: str):
    children = [
        html.Span(className=f"cell-swatch {kind}"),
        html.Span(label, className="cell-choice-label"),
    ]
    if kind == "storage":
        children.append(
            dcc.Input(
                id="wh-capacity",
                type="number",
                min=1,
                step=1,
                value=DEFAULT_CAPACITY,
                debounce=False,
                className="config-input cell-capacity",
            )
        )
    selected = " selected" if kind == "floor" else ""
    return html.Div(
        id={"type": "wh-cell", "kind": kind},
        className=f"cell-choice{selected}",
        n_clicks=0,
        children=children,
    )


@callback(
    Output("warehouse-editor-graph", "figure", allow_duplicate=True),
    Output("wh-height", "value"),
    Output("wh-width", "value"),
    Output("wh-name", "value"),
    Output("wh-map-choice", "options"),
    Output("wh-map-choice", "value"),
    Output("wh-message", "children", allow_duplicate=True),
    Output("wh-message", "className", allow_duplicate=True),
    Input("wh-create", "n_clicks"),
    Input("wh-save", "n_clicks"),
    Input("wh-load", "n_clicks"),
    State("wh-height", "value"),
    State("wh-width", "value"),
    State("wh-name", "value"),
    State("wh-map-choice", "value"),
    prevent_initial_call=True,
)
def edit_map(_create, _save, _load, height, width, name, map_file):
    trigger = ctx.triggered_id
    try:
        if trigger == "wh-create":
            message = create_map(height, width, name)
        elif trigger == "wh-save":
            message = save_map(height, width, name)
        elif trigger == "wh-load":
            message = load_map(map_file)
        else:
            return (no_update,) * 8
    except Exception as exc:
        return (
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
            no_update,
            str(exc),
            "config-message error",
        )
    fields = editor_fields()
    maps = map_choices()
    selected = current_map_file()
    return (
        _figure(),
        fields["height"],
        fields["width"],
        fields["name"],
        maps,
        selected if selected in maps else map_file,
        message,
        "config-message saved",
    )


@callback(
    Output({"type": "wh-cell", "kind": ALL}, "className"),
    Output("wh-cell-type", "data"),
    Input({"type": "wh-cell", "kind": ALL}, "n_clicks"),
    Input("wh-capacity", "value"),
    State("wh-cell-type", "data"),
    prevent_initial_call=True,
)
def select_cell_type(_clicks, _capacity, current):
    triggered = ctx.triggered_id
    kind = current or "floor"
    if isinstance(triggered, dict) and triggered.get("type") == "wh-cell":
        kind = triggered["kind"]
    elif triggered == "wh-capacity":
        kind = "storage"
    classes = [
        "cell-choice selected" if item == kind else "cell-choice"
        for item, _label in CELL_TYPES
    ]
    return classes, kind


@callback(
    Output("warehouse-editor-graph", "figure", allow_duplicate=True),
    Output("wh-message", "children", allow_duplicate=True),
    Output("wh-message", "className", allow_duplicate=True),
    Input("wh-map-click", "data"),
    State("wh-cell-type", "data"),
    State("wh-capacity", "value"),
    prevent_initial_call=True,
)
def paint_map(click, kind, capacity):
    if not click or not click.get("customdata"):
        return no_update, no_update, no_update
    x, y = click["customdata"]
    try:
        paint_cell(x, y, kind or "floor", capacity)
    except Exception as exc:
        return no_update, str(exc), "config-message error"
    return _figure(), "", "config-message"
