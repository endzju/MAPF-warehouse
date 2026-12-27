import dash
from dash import ALL, Input, Output, State, callback, ctx, dcc, html, no_update

from web.evaluation_form import default_robot_counts_text, list_trained_models
from web.model_picker import models_panel, register_model_picker
from web.plot_view import (
    EFFICIENCY,
    THROUGHPUT,
    build_plot_images,
    parse_plot_request,
    training_plot_src,
)

dash.register_page(__name__, path="/plots", name="Plots", order=6)
register_model_picker("plot", training_plots=True)

_HIDDEN = {"display": "none"}
_SHOWN = {"display": "flex"}
_IMAGE_HIDDEN = {"display": "none"}
_IMAGE_SHOWN = {"display": "block"}


def layout(**_query):
    models = list_trained_models()
    return html.Div(
        className="evaluation-page plots-page",
        children=[
            html.H1("Plots"),
            html.P(
                "Select trained models and choose which evaluation plots to show.",
                className="evaluation-subtext",
            ),
            html.Div(
                className="evaluation-split",
                children=[
                    models_panel("plot", models, training_plots=True),
                    html.Div(
                        className="panel plots-config",
                        children=[
                            html.H2("Plot configuration"),
                            html.Label("Plots", className="config-label"),
                            dcc.Checklist(
                                id="plot-metrics",
                                options=[
                                    {"label": " Throughput", "value": THROUGHPUT},
                                    {"label": " Efficiency", "value": EFFICIENCY},
                                ],
                                value=[THROUGHPUT, EFFICIENCY],
                                className="plots-metrics",
                            ),
                            html.P(
                                "Select at least one plot.",
                                className="note",
                            ),
                            html.Label("Numbers of robots", className="config-label"),
                            dcc.Input(
                                id="plot-robot-counts",
                                type="text",
                                value=default_robot_counts_text(),
                                className="config-input",
                            ),
                            html.Div(
                                className="training-run-buttons plots-show",
                                children=[
                                    html.Button(
                                        "Show plots",
                                        id="plot-show",
                                        className="start",
                                        n_clicks=0,
                                    )
                                ],
                            ),
                            html.P("", id="plot-message", className="note"),
                        ],
                    ),
                ],
            ),
            html.Div(id="plot-results", className="plots-results"),
            html.Div(
                id="plot-training-overlay",
                className="plot-training-backdrop",
                style=_HIDDEN,
                children=[
                    html.Div(
                        className="plot-training-popup",
                        children=[
                            html.Button(
                                "X",
                                id="plot-training-close",
                                className="plot-training-close",
                                n_clicks=0,
                            ),
                            html.P(
                                "",
                                id="plot-training-title",
                                className="plot-training-title",
                            ),
                            html.Img(
                                id="plot-training-image",
                                className="plot-training-image",
                                alt="Training plot",
                                style=_IMAGE_HIDDEN,
                            ),
                            html.P(
                                "",
                                id="plot-training-message",
                                className="note",
                            ),
                        ],
                    )
                ],
            ),
        ],
    )


@callback(
    Output("plot-results", "children"),
    Output("plot-message", "children"),
    Input("plot-show", "n_clicks"),
    State("plot-selected", "data"),
    State("plot-metrics", "value"),
    State("plot-robot-counts", "value"),
    State("plot-models", "data"),
    prevent_initial_call=True,
)
def show_plots(_n_clicks, selected, metrics, robot_counts, models):
    try:
        request = parse_plot_request(
            {
                "selected": selected,
                "plots": metrics,
                "robot_counts": robot_counts,
            },
            models=models,
        )
        images = build_plot_images(request)
    except ValueError as exc:
        return [], str(exc)
    children = [
        html.Img(src=images["legend"], className="plots-image plots-legend", alt="Legend")
    ]
    if "efficiency" in images:
        children.append(
            html.Img(
                src=images["efficiency"],
                className="plots-image plots-chart",
                alt="Movement Efficiency",
            )
        )
    if "throughput" in images:
        children.append(
            html.Img(
                src=images["throughput"],
                className="plots-image plots-chart",
                alt="Average Robot Throughput",
            )
        )
    message = ""
    missing = images.get("missing") or []
    if missing:
        message = "No evaluation data for: " + ", ".join(missing)
    return children, message


@callback(
    Output("plot-training-overlay", "style"),
    Output("plot-training-title", "children"),
    Output("plot-training-image", "src"),
    Output("plot-training-image", "style"),
    Output("plot-training-image", "alt"),
    Output("plot-training-message", "children"),
    Input({"type": "plot-training-show", "index": ALL}, "n_clicks"),
    Input("plot-training-close", "n_clicks"),
    State("plot-models", "data"),
    prevent_initial_call=True,
)
def toggle_training_plot(_show_clicks, _close_clicks, models):
    triggered = ctx.triggered_id
    if triggered == "plot-training-close":
        if not _click_value("plot-training-close"):
            return (no_update,) * 6
        return _HIDDEN, "", "", _IMAGE_HIDDEN, "Training plot", ""
    if not isinstance(triggered, dict) or triggered.get("type") != "plot-training-show":
        return (no_update,) * 6
    if not _pattern_click():
        return (no_update,) * 6
    model_id = triggered.get("index")
    model = next((item for item in models or [] if item.get("id") == model_id), None)
    title = model["full_name"] if model else str(model_id or "")
    if model is None:
        return _SHOWN, title, "", _IMAGE_HIDDEN, title, "Trained model not found."
    try:
        src = training_plot_src(model)
    except FileNotFoundError:
        return (
            _SHOWN,
            title,
            "",
            _IMAGE_HIDDEN,
            title,
            "No training plot found for this model.",
        )
    return _SHOWN, title, src, _IMAGE_SHOWN, title, ""


def _click_value(component_id: str):
    for item in ctx.triggered or []:
        prop_id = str(item.get("prop_id") or "")
        if prop_id.startswith(f"{component_id}.") and item.get("value"):
            return item.get("value")
    return None


def _pattern_click() -> bool:
    return any(item.get("value") for item in ctx.triggered or [])
