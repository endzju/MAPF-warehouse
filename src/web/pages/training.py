import dash
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update

from web.config_form import warehouse_choices
from web.training_form import (
    ENV_DEFAULTS,
    add_block,
    add_cnn_layer,
    add_gnn_cnn_layer,
    add_gnn_mlp_layer,
    add_mlp_layer,
    can_add,
    default_warehouse,
    empty_architecture,
    parse_training_request,
    remove_block,
    remove_cnn_layer,
    remove_gnn_cnn_layer,
    remove_gnn_mlp_layer,
    remove_mlp_layer,
    with_layer_values,
)
from web.training_runner import (
    FINISHED,
    QUEUED,
    RUNNING,
    STOPPED,
    STOPPING,
    clear_jobs,
    network_progress,
    progress_percent,
    progress_text,
    set_idle_message,
    set_max_concurrent,
    snapshot,
    start_training,
    stop_job,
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
    run = snapshot()
    progress_label, progress_value = _progress_display(run)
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
                                className="panel training-run",
                                children=[
                                    html.H2("Run"),
                                    html.Div(
                                        className="training-run-toolbar",
                                        children=[
                                            html.Div(
                                                className="training-run-buttons",
                                                children=[
                                                    html.Button(
                                                        "Start",
                                                        id="train-start",
                                                        className="start",
                                                        n_clicks=0,
                                                    ),
                                                ],
                                            ),
                                            html.Div(
                                                className="training-max-concurrent",
                                                children=[
                                                    _number_field(
                                                        "Training Processes",
                                                        "train-max-concurrent",
                                                        run["max_concurrent"],
                                                        min_value=1,
                                                        step=1,
                                                    )
                                                ],
                                            ),
                                            html.Div(
                                                className="training-progress",
                                                children=[
                                                    html.Div(
                                                        progress_label,
                                                        id="train-progress-text",
                                                        className="training-progress-text",
                                                    ),
                                                    html.Div(
                                                        className="training-progress-track",
                                                        children=[
                                                            html.Div(
                                                                id="train-progress-fill",
                                                                className="training-progress-fill",
                                                                style={
                                                                    "width": f"{progress_value}%"
                                                                },
                                                            )
                                                        ],
                                                    ),
                                                ],
                                            ),
                                        ],
                                    ),
                                    html.P(
                                        run["message"],
                                        id="train-run-message",
                                        className="note",
                                    ),
                                    html.P(
                                        run.get("memory_warning") or "",
                                        id="train-memory-warning",
                                        className="note training-memory-warning",
                                    ),
                                    html.Div(
                                        className="training-queue-tools",
                                        children=[
                                            html.Button(
                                                "Clear stopped",
                                                id="train-clear-stopped",
                                                n_clicks=0,
                                                disabled=not any(
                                                    job["status"] == STOPPED for job in run["jobs"]
                                                ),
                                            ),
                                            html.Button(
                                                "Clear finished",
                                                id="train-clear-finished",
                                                n_clicks=0,
                                                disabled=not any(
                                                    job["status"] == FINISHED for job in run["jobs"]
                                                ),
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        id="train-queue",
                                        className="training-queue",
                                        children=_queue_view(run["jobs"]),
                                    ),
                                ],
                            ),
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
            dcc.Interval(id="train-interval", interval=500, n_intervals=0),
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


def _gnn_cnn_section(layers: list):
    layers = layers or [{"kernel": 3, "channels": 16, "padding": 1}]
    rows = [
        html.Div(
            className="training-layer-row cnn",
            children=[
                html.Span(f"Layer {index + 1}", className="training-layer-name"),
                _layer_input(
                    {"type": "train-gnn-cnn-kernel", "index": index},
                    layer.get("kernel"),
                    "Kernel",
                    min_value=1,
                ),
                _layer_input(
                    {"type": "train-gnn-cnn-channels", "index": index},
                    layer.get("channels"),
                    "Channels",
                    min_value=1,
                ),
                _layer_input(
                    {"type": "train-gnn-cnn-padding", "index": index},
                    layer.get("padding"),
                    "Padding",
                    min_value=0,
                ),
                html.Button(
                    "Remove",
                    id={"type": "train-remove-gnn-cnn-layer", "index": index},
                    className="training-remove",
                    n_clicks=0,
                    disabled=len(layers) <= 1,
                ),
            ],
        )
        for index, layer in enumerate(layers)
    ]
    return html.Div(
        className="training-gnn-section",
        children=[
            html.H4("Central CNN"),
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
                id="train-add-gnn-cnn-layer",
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
            _gnn_cnn_section(config.get("cnn_layers") or []),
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
    gnn_cnn_kernels,
    gnn_cnn_channels,
    gnn_cnn_paddings,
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
        gnn_cnn_kernels=gnn_cnn_kernels,
        gnn_cnn_channels=gnn_cnn_channels,
        gnn_cnn_paddings=gnn_cnn_paddings,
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
    Input("train-add-gnn-cnn-layer", "n_clicks"),
    Input("train-add-gnn-central-layer", "n_clicks"),
    Input("train-add-gnn-neighbor-layer", "n_clicks"),
    Input("train-add-gnn-output-layer", "n_clicks"),
    Input({"type": "train-remove-mlp-layer", "index": ALL}, "n_clicks"),
    Input({"type": "train-remove-cnn-layer", "index": ALL}, "n_clicks"),
    Input({"type": "train-remove-gnn-cnn-layer", "index": ALL}, "n_clicks"),
    Input({"type": "train-remove-gnn-central-layer", "index": ALL}, "n_clicks"),
    Input({"type": "train-remove-gnn-neighbor-layer", "index": ALL}, "n_clicks"),
    Input({"type": "train-remove-gnn-output-layer", "index": ALL}, "n_clicks"),
    State("train-arch", "data"),
    State({"type": "train-mlp-neurons", "index": ALL}, "value"),
    State({"type": "train-cnn-kernel", "index": ALL}, "value"),
    State({"type": "train-cnn-channels", "index": ALL}, "value"),
    State({"type": "train-cnn-padding", "index": ALL}, "value"),
    State({"type": "train-gnn-cnn-kernel", "index": ALL}, "value"),
    State({"type": "train-gnn-cnn-channels", "index": ALL}, "value"),
    State({"type": "train-gnn-cnn-padding", "index": ALL}, "value"),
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
    _add_gnn_cnn_layer,
    _add_gnn_central,
    _add_gnn_neighbor,
    _add_gnn_output,
    _remove_mlp_layers,
    _remove_cnn_layers,
    _remove_gnn_cnn_layers,
    _remove_gnn_central,
    _remove_gnn_neighbor,
    _remove_gnn_output,
    architecture,
    mlp_layers,
    cnn_kernels,
    cnn_channels,
    cnn_paddings,
    gnn_cnn_kernels,
    gnn_cnn_channels,
    gnn_cnn_paddings,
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
        gnn_cnn_kernels,
        gnn_cnn_channels,
        gnn_cnn_paddings,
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
    elif triggered == "train-add-gnn-cnn-layer":
        updated = add_gnn_cnn_layer(updated)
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
        elif kind == "train-remove-gnn-cnn-layer":
            updated = remove_gnn_cnn_layer(updated, index)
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


def _queue_view(jobs: list[dict]):
    if not jobs:
        return html.P("Queue is empty.", className="note")
    rows = []
    for job in jobs:
        can_stop = job["status"] in {QUEUED, RUNNING, STOPPING}
        rows.append(
            html.Div(
                className=f"training-queue-row {job['status']}",
                children=[
                    html.Span(job["label"], className="training-queue-name"),
                    html.Span(job["message"] or job["status"], className="training-queue-status"),
                    html.Span(
                        progress_text(job["completed"], job["total"]),
                        className="training-queue-progress",
                    ),
                    html.Button(
                        "Stop",
                        id={"type": "train-stop-job", "index": job["id"]},
                        className="training-queue-stop",
                        n_clicks=0,
                        disabled=not can_stop or job["status"] == STOPPING,
                    ),
                ],
            )
        )
    return rows


def _click_value(component_id: str):
    for item in ctx.triggered or []:
        prop_id = str(item.get("prop_id") or "")
        if prop_id.startswith(f"{component_id}.") and item.get("value"):
            return item.get("value")
    return None


def _triggered_ids() -> set[str]:
    ids = set()
    for item in ctx.triggered or []:
        prop_id = str(item.get("prop_id") or "")
        ids.add(prop_id.split(".")[0])
    return ids


def _triggered_stop_job_id():
    triggered = ctx.triggered_id
    if not isinstance(triggered, dict) or triggered.get("type") != "train-stop-job":
        return None
    for item in ctx.triggered or []:
        if item.get("value"):
            return triggered.get("index")
    return None


def _progress_display(run):
    jobs = run["jobs"]
    if not jobs:
        return "", 0
    completed, total = network_progress(jobs)
    if total <= 0:
        return "", 0
    return progress_text(completed, total), progress_percent(completed, total)


def _run_view():
    run = snapshot()
    jobs = run["jobs"]
    progress_label, progress_value = _progress_display(run)
    return (
        progress_label,
        {"width": f"{progress_value}%"},
        run["message"],
        run.get("memory_warning") or "",
        False,
        _queue_view(jobs),
        not any(job["status"] == STOPPED for job in jobs),
        not any(job["status"] == FINISHED for job in jobs),
    )


@callback(
    Output("train-progress-text", "children"),
    Output("train-progress-fill", "style"),
    Output("train-run-message", "children"),
    Output("train-memory-warning", "children"),
    Output("train-start", "disabled"),
    Output("train-queue", "children"),
    Output("train-clear-stopped", "disabled"),
    Output("train-clear-finished", "disabled"),
    Input("train-start", "n_clicks"),
    Input("train-clear-stopped", "n_clicks"),
    Input("train-clear-finished", "n_clicks"),
    Input({"type": "train-stop-job", "index": ALL}, "n_clicks"),
    Input("train-interval", "n_intervals"),
    Input("train-num-episodes", "value"),
    Input("train-max-concurrent", "value"),
    State("train-arch", "data"),
    State({"type": "train-mlp-neurons", "index": ALL}, "value"),
    State({"type": "train-cnn-kernel", "index": ALL}, "value"),
    State({"type": "train-cnn-channels", "index": ALL}, "value"),
    State({"type": "train-cnn-padding", "index": ALL}, "value"),
    State({"type": "train-gnn-cnn-kernel", "index": ALL}, "value"),
    State({"type": "train-gnn-cnn-channels", "index": ALL}, "value"),
    State({"type": "train-gnn-cnn-padding", "index": ALL}, "value"),
    State({"type": "train-gnn-central-neurons", "index": ALL}, "value"),
    State({"type": "train-gnn-neighbor-neurons", "index": ALL}, "value"),
    State({"type": "train-gnn-output-neurons", "index": ALL}, "value"),
    State("train-gnn-heads", "value"),
    State("train-gnn-attention", "value"),
    State("train-warehouse", "value"),
    State("train-step-limit", "value"),
    State("train-max-robots", "value"),
    State("train-num-tasks", "value"),
    State("train-batch-size", "value"),
    State("train-num-batches", "value"),
    State("train-buffer-length", "value"),
    State("train-target-update", "value"),
    State("train-gamma", "value"),
    State("train-epsilon-min", "value"),
    State("train-epsilon-decay", "value"),
    State("train-suffix", "value"),
    State("train-evaluate", "value"),
    prevent_initial_call=True,
)
def control_training(
    _start,
    _clear_stopped,
    _clear_finished,
    _stop_jobs,
    _interval,
    num_episodes,
    max_concurrent,
    architecture,
    mlp_layers,
    cnn_kernels,
    cnn_channels,
    cnn_paddings,
    gnn_cnn_kernels,
    gnn_cnn_channels,
    gnn_cnn_paddings,
    gnn_central,
    gnn_neighbor,
    gnn_output,
    gnn_heads,
    gnn_attention,
    warehouse,
    step_limit,
    max_robots,
    num_tasks,
    batch_size,
    num_batches,
    buffer_length,
    target_update_interval,
    gamma,
    epsilon_min,
    epsilon_decay,
    suffix,
    evaluate,
):
    triggered = _triggered_ids()
    try:
        if "train-max-concurrent" in triggered and max_concurrent not in (None, ""):
            set_max_concurrent(max_concurrent)
        if "train-start" in triggered:
            request = parse_training_request(
                {
                    "architecture": architecture,
                    "mlp_layers": mlp_layers,
                    "cnn_kernels": cnn_kernels,
                    "cnn_channels": cnn_channels,
                    "cnn_paddings": cnn_paddings,
                    "gnn_central": gnn_central,
                    "gnn_neighbor": gnn_neighbor,
                    "gnn_output": gnn_output,
                    "gnn_heads": gnn_heads,
                    "gnn_attention": gnn_attention,
                    "gnn_cnn_kernels": gnn_cnn_kernels,
                    "gnn_cnn_channels": gnn_cnn_channels,
                    "gnn_cnn_paddings": gnn_cnn_paddings,
                    "warehouse": warehouse,
                    "step_limit": step_limit,
                    "max_robots": max_robots,
                    "num_tasks": num_tasks,
                    "batch_size": batch_size,
                    "num_batches": num_batches,
                    "buffer_length": buffer_length,
                    "target_update_interval": target_update_interval,
                    "gamma": gamma,
                    "num_episodes": num_episodes,
                    "epsilon_min": epsilon_min,
                    "epsilon_decay": epsilon_decay,
                    "suffix": suffix,
                    "evaluate": evaluate,
                }
            )
            start_training(request)
        elif _click_value("train-clear-stopped"):
            clear_jobs(STOPPED)
        elif _click_value("train-clear-finished"):
            clear_jobs(FINISHED)
        else:
            job_id = _triggered_stop_job_id()
            if job_id is not None:
                stop_job(job_id)
    except (RuntimeError, ValueError) as exc:
        set_idle_message(str(exc))
    return _run_view()
