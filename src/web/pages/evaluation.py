import dash
from dash import ALL, Input, Output, State, callback, ctx, dcc, html

from web.evaluation_form import (
    DEFAULT_SIMULATIONS,
    available_cpu_count,
    default_cpu_processes,
    default_robot_counts_text,
    list_trained_models,
    parse_evaluation_request,
)
from web.evaluation_runner import (
    FINISHED,
    QUEUED,
    RUNNING,
    STOPPED,
    STOPPING,
    clear_jobs,
    progress_percent,
    progress_text,
    set_idle_message,
    snapshot,
    start_evaluation,
    stop_job,
)
from web.model_picker import models_panel, register_model_picker

dash.register_page(__name__, path="/evaluation", name="Evaluation", order=5)
register_model_picker("eval")


def layout(**_query):
    models = list_trained_models()
    cpu_count = available_cpu_count()
    run = snapshot()
    progress_label, progress_value = _progress_display(run)
    return html.Div(
        className="evaluation-page",
        children=[
            html.H1("Evaluation"),
            html.P(
                "Select trained models and set the evaluation configuration.",
                className="evaluation-subtext",
            ),
            html.Div(
                className="evaluation-split",
                children=[
                    models_panel("eval", models),
                    html.Div(
                        className="evaluation-right",
                        children=[
                            html.Div(
                                className="panel evaluation-run",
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
                                                        id="eval-start",
                                                        className="start",
                                                        n_clicks=0,
                                                    ),
                                                ],
                                            ),
                                            html.Div(
                                                className="training-progress",
                                                children=[
                                                    html.Div(
                                                        progress_label,
                                                        id="eval-progress-text",
                                                        className="training-progress-text",
                                                    ),
                                                    html.Div(
                                                        className="training-progress-track",
                                                        children=[
                                                            html.Div(
                                                                id="eval-progress-fill",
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
                                        id="eval-run-message",
                                        className="note",
                                    ),
                                    html.Div(
                                        className="training-queue-tools",
                                        children=[
                                            html.Button(
                                                "Clear stopped",
                                                id="eval-clear-stopped",
                                                n_clicks=0,
                                                disabled=not any(
                                                    job["status"] == STOPPED
                                                    for job in run["jobs"]
                                                ),
                                            ),
                                            html.Button(
                                                "Clear finished",
                                                id="eval-clear-finished",
                                                n_clicks=0,
                                                disabled=not any(
                                                    job["status"] == FINISHED
                                                    for job in run["jobs"]
                                                ),
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        id="eval-queue",
                                        className="training-queue",
                                        children=_queue_view(run["jobs"]),
                                    ),
                                ],
                            ),
                            html.Div(
                                className="panel evaluation-config",
                                children=[
                                    html.H2("Evaluation configuration"),
                                    html.Label(
                                        "Simulations per model",
                                        className="config-label",
                                    ),
                                    dcc.Input(
                                        id="eval-simulations",
                                        type="number",
                                        min=1,
                                        step=1,
                                        value=DEFAULT_SIMULATIONS,
                                        className="config-input",
                                    ),
                                    html.Label(
                                        "Numbers of robots", className="config-label"
                                    ),
                                    dcc.Input(
                                        id="eval-robot-counts",
                                        type="text",
                                        value=default_robot_counts_text(),
                                        className="config-input",
                                    ),
                                    html.P(
                                        "Each robot count runs the simulations above.",
                                        className="note",
                                    ),
                                    html.Label(
                                        f"CPU processes ({cpu_count} available)",
                                        className="config-label",
                                    ),
                                    dcc.Input(
                                        id="eval-cpu-processes",
                                        type="number",
                                        min=1,
                                        max=cpu_count,
                                        step=1,
                                        value=default_cpu_processes(),
                                        className="config-input",
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
            dcc.Interval(id="eval-interval", interval=500, n_intervals=0),
        ],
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
                    html.Span(
                        job["message"] or job["status"],
                        className="training-queue-status",
                    ),
                    html.Span(
                        progress_text(job["completed"], job["total"]),
                        className="training-queue-progress",
                    ),
                    html.Button(
                        "Stop",
                        id={"type": "eval-stop-job", "index": job["id"]},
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
    if not isinstance(triggered, dict) or triggered.get("type") != "eval-stop-job":
        return None
    for item in ctx.triggered or []:
        if item.get("value"):
            return triggered.get("index")
    return None


def _progress_display(run):
    jobs = run["jobs"]
    if not jobs:
        return "", 0
    completed = run["completed"]
    total = run["total"]
    if total <= 0 and completed <= 0:
        return "0/0", 0
    return progress_text(completed, total), progress_percent(completed, total)


def _run_view():
    run = snapshot()
    jobs = run["jobs"]
    progress_label, progress_value = _progress_display(run)
    return (
        progress_label,
        {"width": f"{progress_value}%"},
        run["message"],
        _queue_view(jobs),
        not any(job["status"] == STOPPED for job in jobs),
        not any(job["status"] == FINISHED for job in jobs),
    )


@callback(
    Output("eval-progress-text", "children"),
    Output("eval-progress-fill", "style"),
    Output("eval-run-message", "children"),
    Output("eval-queue", "children"),
    Output("eval-clear-stopped", "disabled"),
    Output("eval-clear-finished", "disabled"),
    Input("eval-start", "n_clicks"),
    Input("eval-clear-stopped", "n_clicks"),
    Input("eval-clear-finished", "n_clicks"),
    Input({"type": "eval-stop-job", "index": ALL}, "n_clicks"),
    Input("eval-interval", "n_intervals"),
    State("eval-selected", "data"),
    State("eval-simulations", "value"),
    State("eval-robot-counts", "value"),
    State("eval-cpu-processes", "value"),
    prevent_initial_call=True,
)
def control_evaluation(
    _start,
    _clear_stopped,
    _clear_finished,
    _stop_jobs,
    _interval,
    selected,
    simulations,
    robot_counts,
    cpu_processes,
):
    triggered = _triggered_ids()
    try:
        if "eval-start" in triggered:
            request = parse_evaluation_request(
                {
                    "selected": selected,
                    "simulations": simulations,
                    "robot_counts": robot_counts,
                    "cpu_processes": cpu_processes,
                }
            )
            start_evaluation(request)
        elif _click_value("eval-clear-stopped"):
            clear_jobs(STOPPED)
        elif _click_value("eval-clear-finished"):
            clear_jobs(FINISHED)
        else:
            job_id = _triggered_stop_job_id()
            if job_id is not None:
                stop_job(job_id)
    except (RuntimeError, ValueError) as exc:
        set_idle_message(str(exc))
    return _run_view()
