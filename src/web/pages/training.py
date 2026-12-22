import dash
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update

from web.config_form import warehouse_choices
from web.training_form import (
    ENV_DEFAULTS,
    add_block,
    add_cnn_layer,
    add_gnn_mlp_layer,
    add_mlp_layer,
    can_add,
    default_warehouse,
    empty_architecture,
    remove_block,
    remove_cnn_layer,
    remove_gnn_mlp_layer,
    remove_mlp_layer,
    with_layer_values,
)

dash.register_page(__name__, path="/training", name="Training", order=4)

_ADD_BUTTONS = (
    ("mlp", "train-add-mlp", "Add MLP"),
    ("cnn", "train-add-cnn", "Add CNN"),
    ("cnn_mlp", "train-add-cnn-mlp", "Add CNN and MLP"),
    ("gnn", "train-add-gnn", "Add GNN"),
)


def layout(**_query):
    architecture = empty_architecture()
    maps = warehouse_choices()
    warehouse = default_warehouse()
    return html.Div(
        className="training-page",
        children=[
            html.H1("Neural network training"),
            html.P(
                "Build your network and configure a training run.",
                className="training-subtext",
            ),
            html.Div(
                className="training-split",
                children=[
                    html.Div(
                        className="panel training-arch-panel",
                        children=[
                            html.H2("Network architecture"),
                            html.Div(
                                className="training-add-row",
                                children=[
                                    html.Button(
                                        label,
                                        id=button_id,
                                        className="training-add",
                                        n_clicks=0,
                                        disabled=not can_add(architecture, kind),
                                    )
                                    for kind, button_id, label in _ADD_BUTTONS
                                ],
                            ),
                            html.Div(
                                id="train-arch-panel",
                                children=_architecture_panel(architecture),
                            ),
                        ],
                    ),
                    html.Div(
                        className="training-right",
                        children=[
                            html.Div(
                                className="panel",
                                children=[
                                    html.H2("Environment"),
                                    _label("Warehouse for training"),
                                    dcc.Dropdown(
                                        id="train-warehouse",
                                        options=maps,
                                        value=warehouse,
                                        clearable=False,
                                    ),
                                    html.Div(
                                        className="training-fields",
                                        children=[
                                            _number_field(
                                                "Step limit",
                                                "train-step-limit",
                                                ENV_DEFAULTS["step_limit"],
                                                min_value=1,
                                                step=1,
                                            ),
                                            _number_field(
                                                "Max number of robots in training",
                                                "train-max-robots",
                                                ENV_DEFAULTS["max_robots"],
                                                min_value=1,
                                                step=1,
                                            ),
                                            _number_field(
                                                "Number of tasks per episode",
                                                "train-num-tasks",
                                                ENV_DEFAULTS["num_tasks"],
                                                min_value=1,
                                                step=1,
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            html.Div(
                                className="panel",
                                children=[
                                    html.H2("Training & exploration"),
                                    html.Div(
                                        className="training-fields",
                                        children=[
                                            _number_field(
                                                "Batch size",
                                                "train-batch-size",
                                                ENV_DEFAULTS["batch_size"],
                                                min_value=1,
                                                step=1,
                                            ),
                                            _number_field(
                                                "num_batches",
                                                "train-num-batches",
                                                ENV_DEFAULTS["num_batches"],
                                                min_value=1,
                                                step=1,
                                            ),
                                            _number_field(
                                                "Buffer length",
                                                "train-buffer-length",
                                                ENV_DEFAULTS["buffer_length"],
                                                min_value=1,
                                                step=1,
                                            ),
                                            _number_field(
                                                "target_update_interval",
                                                "train-target-update",
                                                ENV_DEFAULTS["target_update_interval"],
                                                min_value=1,
                                                step=1,
                                            ),
                                            _number_field(
                                                "Discount factor",
                                                "train-gamma",
                                                ENV_DEFAULTS["gamma"],
                                                min_value=0,
                                                step=0.01,
                                            ),
                                            _number_field(
                                                "num_episodes",
                                                "train-num-episodes",
                                                ENV_DEFAULTS["num_episodes"],
                                                min_value=1,
                                                step=1,
                                            ),
                                            _number_field(
                                                "epsilon_min",
                                                "train-epsilon-min",
                                                ENV_DEFAULTS["epsilon_min"],
                                                min_value=0,
                                                step=0.001,
                                            ),
                                            _number_field(
                                                "epsilon_decay",
                                                "train-epsilon-decay",
                                                ENV_DEFAULTS["epsilon_decay"],
                                                min_value=0,
                                                step=0.001,
                                            ),
                                        ],
                                    ),
                                    _label("Suffix"),
                                    dcc.Input(
                                        id="train-suffix",
                                        type="text",
                                        value=ENV_DEFAULTS["suffix"],
                                        debounce=False,
                                        className="config-input",
                                    ),
                                    dcc.Checklist(
                                        id="train-evaluate",
                                        options=[
                                            {
                                                "label": " Evaluate after training",
                                                "value": "evaluate",
                                            }
                                        ],
                                        value=["evaluate"],
                                        className="training-evaluate",
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            dcc.Store(id="train-arch", data=architecture),
        ],
    )


def _label(text: str):
    return html.Label(text, className="config-label")


def _number_field(label: str, field_id: str, value, min_value, step):
    return html.Div(
        children=[
            _label(label),
            dcc.Input(
                id=field_id,
                type="number",
                min=min_value,
                step=step,
                value=value,
                debounce=False,
                className="config-input",
            ),
        ]
    )


def _architecture_panel(architecture: dict):
    children = []
    if not (
        architecture.get("cnn") or architecture.get("mlp") or architecture.get("gnn")
    ):
        children.append(
            html.P(
                "Add one MLP, one CNN, one CNN and one MLP, or one GNN.",
                className="note",
            )
        )
    children.append(
        _cnn_block(
            architecture.get("cnn_layers") or [],
            visible=bool(architecture.get("cnn")),
        )
    )
    children.append(
        _mlp_block(
            architecture.get("mlp_layers") or [],
            visible=bool(architecture.get("mlp")),
        )
    )
    children.append(
        _gnn_block(
            architecture.get("gnn_config") or {},
            visible=bool(architecture.get("gnn")),
        )
    )
    return children


def _block_head(title: str, remove_id: str):
    return html.Div(
        className="training-block-head",
        children=[
            html.H3(title),
            html.Button(
                "Remove",
                id=remove_id,
                className="training-remove",
                n_clicks=0,
            ),
        ],
    )


def _cnn_block(layers: list[dict], visible: bool):
    rows = [
        html.Div(
            className="training-layer-row cnn",
            children=[
                html.Span(f"Layer {index + 1}", className="training-layer-name"),
                _layer_input(
                    {"type": "train-cnn-kernel", "index": index},
                    layer.get("kernel"),
                    "Kernel",
                    min_value=1,
                ),
                _layer_input(
                    {"type": "train-cnn-channels", "index": index},
                    layer.get("channels"),
                    "Channels",
                    min_value=1,
                ),
                _layer_input(
                    {"type": "train-cnn-padding", "index": index},
                    layer.get("padding"),
                    "Padding",
                    min_value=0,
                ),
                html.Button(
                    "Remove",
                    id={"type": "train-remove-cnn-layer", "index": index},
                    className="training-remove",
                    n_clicks=0,
                    disabled=len(layers) <= 1,
                ),
            ],
        )
        for index, layer in enumerate(layers)
    ]
    return html.Div(
        className="training-block" if visible else "training-block hidden",
        children=[
            _block_head("CNN", "train-remove-cnn"),
            html.Div(
                className="training-layer-head cnn",
                children=[
                    html.Span(),
                    html.Span("Kernel"),
                    html.Span("Channels"),
                    html.Span("Padding"),
                    html.Span(),
                ],
            ),
            *rows,
            html.Button(
                "Add convolution layer",
                id="train-add-cnn-layer",
                className="training-add",
                n_clicks=0,
            ),
        ],
    )


def _mlp_block(layers: list, visible: bool):
    rows = [
        html.Div(
            className="training-layer-row mlp",
            children=[
                html.Span(f"Layer {index + 1}", className="training-layer-name"),
                _layer_input(
                    {"type": "train-mlp-neurons", "index": index},
                    neurons,
                    "Neurons",
                    min_value=1,
                ),
                html.Button(
                    "Remove",
                    id={"type": "train-remove-mlp-layer", "index": index},
                    className="training-remove",
                    n_clicks=0,
                    disabled=len(layers) <= 1,
                ),
            ],
        )
        for index, neurons in enumerate(layers)
    ]
    return html.Div(
        className="training-block" if visible else "training-block hidden",
        children=[
            _block_head("MLP", "train-remove-mlp"),
            *rows,
            html.Button(
                "Add MLP layer",
                id="train-add-mlp-layer",
                className="training-add",
                n_clicks=0,
            ),
        ],
    )


def _gnn_block(config: dict, visible: bool):
    return html.Div(
        className="training-block" if visible else "training-block hidden",
        children=[
            _block_head("GNN", "train-remove-gnn"),
            html.Div(
                className="training-fields",
                children=[
                    _layer_labeled_input(
                        "Attention heads",
                        "train-gnn-heads",
                        config.get("num_heads", 4),
                        min_value=1,
                    ),
                    _layer_labeled_input(
                        "Attention size",
                        "train-gnn-attention",
                        config.get("attention_size", 64),
                        min_value=1,
                    ),
                ],
            ),
            _gnn_mlp_section(
                "Central MLP",
                "central",
                config.get("central_mlp") or [256],
            ),
            _gnn_mlp_section(
                "Neighbor MLP",
                "neighbor",
                config.get("neighbor_mlp") or [256],
            ),
            _gnn_mlp_section(
                "Output MLP",
                "output",
                config.get("output_mlp") or [128],
            ),
        ],
    )


def _gnn_mlp_section(title: str, key: str, layers: list):
    rows = [
        html.Div(
            className="training-layer-row mlp",
            children=[
                html.Span(f"Layer {index + 1}", className="training-layer-name"),
                _layer_input(
                    {"type": f"train-gnn-{key}-neurons", "index": index},
                    neurons,
                    "Neurons",
                    min_value=1,
                ),
                html.Button(
                    "Remove",
                    id={"type": f"train-remove-gnn-{key}-layer", "index": index},
                    className="training-remove",
                    n_clicks=0,
                    disabled=len(layers) <= 1,
                ),
            ],
        )
        for index, neurons in enumerate(layers)
    ]
    return html.Div(
        className="training-gnn-section",
        children=[
            html.H4(title),
            *rows,
            html.Button(
                f"Add {title} layer",
                id=f"train-add-gnn-{key}-layer",
                className="training-add",
                n_clicks=0,
            ),
        ],
    )


def _layer_input(field_id, value, placeholder: str, min_value: int):
    return dcc.Input(
        id=field_id,
        type="number",
        min=min_value,
        step=1,
        value=value,
        placeholder=placeholder,
        debounce=False,
        className="config-input",
    )


def _layer_labeled_input(label: str, field_id: str, value, min_value: int):
    return html.Div(
        children=[
            _label(label),
            dcc.Input(
                id=field_id,
                type="number",
                min=min_value,
                step=1,
                value=value,
                debounce=False,
                className="config-input",
            ),
        ]
    )


def _current_architecture(
    architecture,
    mlp_layers,
    cnn_kernels,
    cnn_channels,
    cnn_paddings,
    gnn_central,
    gnn_neighbor,
    gnn_output,
    gnn_heads,
    gnn_attention,
):
    return with_layer_values(
        architecture or empty_architecture(),
        mlp_layers=mlp_layers,
        cnn_kernels=cnn_kernels,
        cnn_channels=cnn_channels,
        cnn_paddings=cnn_paddings,
        gnn_central=gnn_central,
        gnn_neighbor=gnn_neighbor,
        gnn_output=gnn_output,
        gnn_heads=gnn_heads,
        gnn_attention=gnn_attention,
    )


def _clicks_value():
    triggered = ctx.triggered
    if not triggered:
        return None
    return triggered[0].get("value")


@callback(
    Output("train-arch", "data"),
    Output("train-arch-panel", "children"),
    Output("train-add-mlp", "disabled"),
    Output("train-add-cnn", "disabled"),
    Output("train-add-cnn-mlp", "disabled"),
    Output("train-add-gnn", "disabled"),
    Input("train-add-mlp", "n_clicks"),
    Input("train-add-cnn", "n_clicks"),
    Input("train-add-cnn-mlp", "n_clicks"),
    Input("train-add-gnn", "n_clicks"),
    Input("train-remove-mlp", "n_clicks"),
    Input("train-remove-cnn", "n_clicks"),
    Input("train-remove-gnn", "n_clicks"),
    Input("train-add-mlp-layer", "n_clicks"),
    Input("train-add-cnn-layer", "n_clicks"),
    Input("train-add-gnn-central-layer", "n_clicks"),
    Input("train-add-gnn-neighbor-layer", "n_clicks"),
    Input("train-add-gnn-output-layer", "n_clicks"),
    Input({"type": "train-remove-mlp-layer", "index": ALL}, "n_clicks"),
    Input({"type": "train-remove-cnn-layer", "index": ALL}, "n_clicks"),
    Input({"type": "train-remove-gnn-central-layer", "index": ALL}, "n_clicks"),
    Input({"type": "train-remove-gnn-neighbor-layer", "index": ALL}, "n_clicks"),
    Input({"type": "train-remove-gnn-output-layer", "index": ALL}, "n_clicks"),
    State("train-arch", "data"),
    State({"type": "train-mlp-neurons", "index": ALL}, "value"),
    State({"type": "train-cnn-kernel", "index": ALL}, "value"),
    State({"type": "train-cnn-channels", "index": ALL}, "value"),
    State({"type": "train-cnn-padding", "index": ALL}, "value"),
    State({"type": "train-gnn-central-neurons", "index": ALL}, "value"),
    State({"type": "train-gnn-neighbor-neurons", "index": ALL}, "value"),
    State({"type": "train-gnn-output-neurons", "index": ALL}, "value"),
    State("train-gnn-heads", "value"),
    State("train-gnn-attention", "value"),
    prevent_initial_call=True,
)
def edit_architecture(
    _add_mlp,
    _add_cnn,
    _add_cnn_mlp,
    _add_gnn,
    _remove_mlp,
    _remove_cnn,
    _remove_gnn,
    _add_mlp_layer,
    _add_cnn_layer,
    _add_gnn_central,
    _add_gnn_neighbor,
    _add_gnn_output,
    _remove_mlp_layers,
    _remove_cnn_layers,
    _remove_gnn_central,
    _remove_gnn_neighbor,
    _remove_gnn_output,
    architecture,
    mlp_layers,
    cnn_kernels,
    cnn_channels,
    cnn_paddings,
    gnn_central,
    gnn_neighbor,
    gnn_output,
    gnn_heads,
    gnn_attention,
):
    clicks = _clicks_value()
    if not clicks:
        return (no_update,) * 6

    updated = _current_architecture(
        architecture,
        mlp_layers,
        cnn_kernels,
        cnn_channels,
        cnn_paddings,
        gnn_central,
        gnn_neighbor,
        gnn_output,
        gnn_heads,
        gnn_attention,
    )
    triggered = ctx.triggered_id
    if triggered == "train-add-mlp":
        updated = add_block(updated, "mlp")
    elif triggered == "train-add-cnn":
        updated = add_block(updated, "cnn")
    elif triggered == "train-add-cnn-mlp":
        updated = add_block(updated, "cnn_mlp")
    elif triggered == "train-add-gnn":
        updated = add_block(updated, "gnn")
    elif triggered == "train-remove-mlp":
        updated = remove_block(updated, "mlp")
    elif triggered == "train-remove-cnn":
        updated = remove_block(updated, "cnn")
    elif triggered == "train-remove-gnn":
        updated = remove_block(updated, "gnn")
    elif triggered == "train-add-mlp-layer":
        updated = add_mlp_layer(updated)
    elif triggered == "train-add-cnn-layer":
        updated = add_cnn_layer(updated)
    elif triggered == "train-add-gnn-central-layer":
        updated = add_gnn_mlp_layer(updated, "central_mlp")
    elif triggered == "train-add-gnn-neighbor-layer":
        updated = add_gnn_mlp_layer(updated, "neighbor_mlp")
    elif triggered == "train-add-gnn-output-layer":
        updated = add_gnn_mlp_layer(updated, "output_mlp")
    elif isinstance(triggered, dict):
        kind = triggered.get("type")
        index = triggered.get("index")
        if kind == "train-remove-mlp-layer":
            updated = remove_mlp_layer(updated, index)
        elif kind == "train-remove-cnn-layer":
            updated = remove_cnn_layer(updated, index)
        elif kind == "train-remove-gnn-central-layer":
            updated = remove_gnn_mlp_layer(updated, "central_mlp", index)
        elif kind == "train-remove-gnn-neighbor-layer":
            updated = remove_gnn_mlp_layer(updated, "neighbor_mlp", index)
        elif kind == "train-remove-gnn-output-layer":
            updated = remove_gnn_mlp_layer(updated, "output_mlp", index)
        else:
            return (no_update,) * 6
    else:
        return (no_update,) * 6

    return (
        updated,
        _architecture_panel(updated),
        not can_add(updated, "mlp"),
        not can_add(updated, "cnn"),
        not can_add(updated, "cnn_mlp"),
        not can_add(updated, "gnn"),
    )
