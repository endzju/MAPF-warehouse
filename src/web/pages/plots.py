import dash
from dash import Input, Output, State, callback, dcc, html

from web.evaluation_form import default_robot_counts_text, list_trained_models
from web.model_picker import models_panel, register_model_picker
from web.plot_view import EFFICIENCY, THROUGHPUT, build_plot_images, parse_plot_request

dash.register_page(__name__, path="/plots", name="Plots", order=6)
register_model_picker("plot")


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
                    models_panel("plot", models),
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
