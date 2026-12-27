"""Shared trained-model picker used by the Evaluation and Plots pages."""

from __future__ import annotations

import dash
from dash import ALL, Input, Output, State, callback, ctx, dcc, html

from web.evaluation_form import (
    deselect_folder_models,
    filter_models,
    group_models,
    merge_selection,
    select_folder_models,
)


def models_panel(prefix: str, models: list[dict], *, training_plots: bool = False):
    children = [
        html.H2("Models"),
        html.Label("Search by full name", className="config-label"),
        dcc.Input(
            id=f"{prefix}-search",
            type="text",
            value="",
            placeholder="Full model name",
            debounce=training_plots,
            className="config-input",
        ),
        html.Div(
            className="evaluation-model-tools",
            children=[
                html.P(
                    model_count_text(models, models),
                    id=f"{prefix}-model-count",
                    className="note",
                ),
                html.Button(
                    "Clear all",
                    id=f"{prefix}-clear-selection",
                    n_clicks=0,
                ),
            ],
        ),
        html.Div(
            id=f"{prefix}-model-groups",
            className="evaluation-model-groups",
            children=folder_groups(
                prefix,
                models,
                [],
                query="",
                training_plots=training_plots,
                open_folders=[],
            ),
        ),
        dcc.Store(id=f"{prefix}-models", data=models),
        dcc.Store(id=f"{prefix}-selected", data=[]),
    ]
    if training_plots:
        children.append(dcc.Store(id=f"{prefix}-open-folders", data=[]))
    return html.Div(className="panel evaluation-models", children=children)


def folder_groups(
    prefix: str,
    models: list[dict],
    selected: list[str],
    query: str | None,
    *,
    training_plots: bool = False,
    open_folders: list[str] | None = None,
):
    if not models:
        return html.P("No trained models found.", className="note")
    selected_ids = set(selected or [])
    searching = bool(str(query or "").strip())
    opened = set(open_folders or [])
    groups = []
    for group in group_models(models):
        folder_models = group["models"]
        folder_ids = [model["id"] for model in folder_models]
        chosen = [model_id for model_id in folder_ids if model_id in selected_ids]
        # Plots rows are expensive, so mount them only for expanded folders.
        show_models = (not training_plots) or group["folder"] in opened
        details_children = [
            html.Summary(
                folder_summary(
                    group["folder"],
                    len(chosen),
                    len(folder_models),
                ),
                id={
                    "type": f"{prefix}-folder-summary",
                    "index": group["folder"],
                },
                n_clicks=0,
            )
        ]
        if show_models:
            details_children.append(
                _folder_model_list(
                    prefix,
                    group["folder"],
                    folder_models,
                    chosen,
                    training_plots=training_plots,
                )
            )
        groups.append(
            html.Div(
                className="evaluation-folder",
                children=[
                    html.Div(
                        className="evaluation-folder-bar",
                        children=[
                            html.Details(
                                open=show_models if training_plots else searching,
                                children=details_children,
                            ),
                            html.Div(
                                className="evaluation-folder-actions",
                                children=[
                                    html.Button(
                                        "Select all",
                                        id={
                                            "type": f"{prefix}-select-folder",
                                            "index": group["folder"],
                                        },
                                        n_clicks=0,
                                    ),
                                    html.Button(
                                        "Deselect all",
                                        id={
                                            "type": f"{prefix}-deselect-folder",
                                            "index": group["folder"],
                                        },
                                        n_clicks=0,
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            )
        )
    return groups


def folder_summary(folder: str, selected_count: int, total: int) -> str:
    return f"{folder} ({selected_count}/{total})"


def model_count_text(visible: list[dict], models: list[dict]) -> str:
    if not models:
        return "No trained models found."
    if len(visible) == len(models):
        return f"{len(models)} trained models"
    return f"{len(visible)} of {len(models)} trained models"


def register_model_picker(prefix: str, *, training_plots: bool = False) -> None:
    list_type = f"{prefix}-model-check" if training_plots else f"{prefix}-folder-list"
    outputs = [
        Output(f"{prefix}-model-groups", "children"),
        Output(f"{prefix}-model-count", "children"),
        Output(f"{prefix}-selected", "data"),
        Output({"type": list_type, "index": ALL}, "value"),
    ]
    inputs = [
        Input(f"{prefix}-search", "value"),
        Input(f"{prefix}-clear-selection", "n_clicks"),
        Input({"type": f"{prefix}-select-folder", "index": ALL}, "n_clicks"),
        Input({"type": f"{prefix}-deselect-folder", "index": ALL}, "n_clicks"),
        Input({"type": list_type, "index": ALL}, "value"),
    ]
    states = [
        State({"type": list_type, "index": ALL}, "id"),
        State(f"{prefix}-models", "data"),
        State(f"{prefix}-selected", "data"),
        State(f"{prefix}-search", "value"),
    ]
    if training_plots:
        outputs.append(Output(f"{prefix}-open-folders", "data"))
        inputs.append(
            Input({"type": f"{prefix}-folder-summary", "index": ALL}, "n_clicks")
        )
        states.append(State(f"{prefix}-open-folders", "data"))

    @callback(
        *outputs,
        *inputs,
        *states,
        prevent_initial_call=training_plots,
    )
    def update_model_list(
        query,
        _clear_selection,
        _select_folder,
        _deselect_folder,
        folder_values,
        *extra,
    ):
        if training_plots:
            (
                _summary_clicks,
                folder_ids,
                models,
                selected,
                current_query,
                open_folders,
            ) = extra
            open_folders = list(open_folders or [])
        else:
            folder_ids, models, selected, current_query = extra
            open_folders = []
        models = models or []
        triggered = ctx.triggered_id
        search = query if triggered == f"{prefix}-search" else current_query
        visible = filter_models(models, search)
        visible_ids = [model["id"] for model in visible]
        unchanged = _picker_unchanged(folder_ids, training_plots)
        if triggered == f"{prefix}-clear-selection" and _click_value(
            f"{prefix}-clear-selection"
        ):
            selected = []
            return _picker_result(
                dash.no_update,
                dash.no_update,
                selected,
                [[] for _ in folder_ids or []],
                open_folders,
                training_plots,
            )
        if isinstance(triggered, dict) and triggered.get("type") == f"{prefix}-select-folder":
            if not _pattern_click():
                return unchanged
            selected = select_folder_models(
                selected, models, triggered.get("index"), search
            )
            return _picker_result(
                dash.no_update,
                dash.no_update,
                selected,
                _selection_values(training_plots, folder_ids, visible, selected),
                open_folders,
                training_plots,
            )
        if (
            isinstance(triggered, dict)
            and triggered.get("type") == f"{prefix}-deselect-folder"
        ):
            if not _pattern_click():
                return unchanged
            selected = deselect_folder_models(
                selected, models, triggered.get("index"), search
            )
            return _picker_result(
                dash.no_update,
                dash.no_update,
                selected,
                _selection_values(training_plots, folder_ids, visible, selected),
                open_folders,
                training_plots,
            )
        if isinstance(triggered, dict) and triggered.get("type") == list_type:
            checked = []
            for values in folder_values or []:
                checked.extend(values or [])
            mounted_ids = (
                [item["index"] for item in folder_ids or []]
                if training_plots
                else visible_ids
            )
            selected = merge_selection(selected, mounted_ids, checked)
            return _picker_result(
                dash.no_update,
                dash.no_update,
                selected,
                _unchanged_checklist_values(folder_ids),
                open_folders,
                training_plots,
            )
        if (
            training_plots
            and isinstance(triggered, dict)
            and triggered.get("type") == f"{prefix}-folder-summary"
        ):
            if not _pattern_click():
                return unchanged
            open_folders = _toggle_open_folder(open_folders, triggered.get("index"))
            selected = list(selected or [])
            return _picker_result(
                folder_groups(
                    prefix,
                    visible,
                    selected,
                    search,
                    training_plots=True,
                    open_folders=open_folders,
                ),
                dash.no_update,
                dash.no_update,
                _unchanged_checklist_values(folder_ids),
                open_folders,
                training_plots,
            )
        selected = list(selected or [])
        if training_plots and triggered == f"{prefix}-search":
            open_folders = [
                folder
                for folder in open_folders
                if any(model["folder"] == folder for model in visible)
            ]
        return _picker_result(
            folder_groups(
                prefix,
                visible,
                selected,
                search,
                training_plots=training_plots,
                open_folders=open_folders,
            ),
            model_count_text(visible, models),
            selected,
            _unchanged_checklist_values(folder_ids),
            open_folders,
            training_plots,
        )

    @callback(
        Output({"type": f"{prefix}-folder-summary", "index": ALL}, "children"),
        Input(f"{prefix}-selected", "data"),
        State(f"{prefix}-models", "data"),
        State(f"{prefix}-search", "value"),
        State({"type": f"{prefix}-folder-summary", "index": ALL}, "id"),
    )
    def update_folder_summaries(selected, models, query, summary_ids):
        visible = filter_models(models or [], query)
        grouped = {group["folder"]: group["models"] for group in group_models(visible)}
        selected_ids = set(selected or [])
        summaries = []
        for summary_id in summary_ids or []:
            folder_models = grouped.get(summary_id["index"], [])
            chosen = sum(1 for model in folder_models if model["id"] in selected_ids)
            summaries.append(
                folder_summary(summary_id["index"], chosen, len(folder_models))
            )
        return summaries


def _folder_model_list(
    prefix: str,
    folder: str,
    folder_models: list[dict],
    chosen: list[str],
    *,
    training_plots: bool,
):
    if not training_plots:
        return dcc.Checklist(
            id={"type": f"{prefix}-folder-list", "index": folder},
            options=_checklist_options(folder_models),
            value=chosen,
            className="evaluation-model-list",
        )
    chosen_ids = set(chosen)
    rows = []
    for model in folder_models:
        model_id = model["id"]
        rows.append(
            html.Div(
                className="plots-model-row",
                children=[
                    dcc.Checklist(
                        id={"type": f"{prefix}-model-check", "index": model_id},
                        options=[
                            {"label": model["full_name"], "value": model_id}
                        ],
                        value=[model_id] if model_id in chosen_ids else [],
                        className="evaluation-model-list",
                    ),
                    html.Button(
                        "Show training plot",
                        id={"type": f"{prefix}-training-show", "index": model_id},
                        className="plots-training-show",
                        n_clicks=0,
                    ),
                ],
            )
        )
    return html.Div(rows, className="plots-model-rows")


def _checklist_options(models: list[dict]) -> list[dict]:
    return [{"label": model["full_name"], "value": model["id"]} for model in models]


def _selection_values(training_plots, component_ids, visible, selected):
    if training_plots:
        return _model_check_values(component_ids, selected)
    return _folder_checklist_values(component_ids, visible, selected)


def _folder_checklist_values(folder_ids, visible, selected):
    selected_ids = set(selected or [])
    visible_by_folder: dict[str, list[str]] = {}
    for model in visible:
        visible_by_folder.setdefault(model["folder"], []).append(model["id"])
    values = []
    for folder_id in folder_ids or []:
        ids = visible_by_folder.get(folder_id["index"], [])
        values.append([model_id for model_id in ids if model_id in selected_ids])
    return values


def _model_check_values(check_ids, selected):
    selected_ids = set(selected or [])
    values = []
    for check_id in check_ids or []:
        model_id = check_id["index"]
        values.append([model_id] if model_id in selected_ids else [])
    return values


def _click_value(component_id: str):
    for item in ctx.triggered or []:
        prop_id = str(item.get("prop_id") or "")
        if prop_id.startswith(f"{component_id}.") and item.get("value"):
            return item.get("value")
    return None


def _pattern_click() -> bool:
    return any(item.get("value") for item in ctx.triggered or [])


def _unchanged_checklist_values(folder_ids) -> list:
    return [dash.no_update for _ in folder_ids or []]


def _picker_result(
    groups,
    count,
    selected,
    checklist_values,
    open_folders,
    training_plots: bool,
):
    result = (groups, count, selected, checklist_values)
    if training_plots:
        return (*result, open_folders)
    return result


def _picker_unchanged(folder_ids, training_plots: bool):
    return _picker_result(
        dash.no_update,
        dash.no_update,
        dash.no_update,
        _unchanged_checklist_values(folder_ids),
        dash.no_update,
        training_plots,
    )


def _toggle_open_folder(open_folders: list[str], folder: str | None) -> list[str]:
    opened = list(open_folders or [])
    if not folder:
        return opened
    if folder in opened:
        return [item for item in opened if item != folder]
    return [*opened, folder]
