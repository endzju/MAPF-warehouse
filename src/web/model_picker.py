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


def models_panel(prefix: str, models: list[dict]):
    return html.Div(
        className="panel evaluation-models",
        children=[
            html.H2("Models"),
            html.Label("Search by full name", className="config-label"),
            dcc.Input(
                id=f"{prefix}-search",
                type="text",
                value="",
                placeholder="Full model name",
                debounce=False,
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
                children=folder_groups(prefix, models, [], query=""),
            ),
            dcc.Store(id=f"{prefix}-models", data=models),
            dcc.Store(id=f"{prefix}-selected", data=[]),
        ],
    )


def folder_groups(prefix: str, models: list[dict], selected: list[str], query: str | None):
    if not models:
        return html.P("No trained models found.", className="note")
    selected_ids = set(selected or [])
    searching = bool(str(query or "").strip())
    groups = []
    for group in group_models(models):
        folder_models = group["models"]
        folder_ids = [model["id"] for model in folder_models]
        chosen = [model_id for model_id in folder_ids if model_id in selected_ids]
        groups.append(
            html.Div(
                className="evaluation-folder",
                children=[
                    html.Div(
                        className="evaluation-folder-bar",
                        children=[
                            html.Details(
                                open=searching,
                                children=[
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
                                    ),
                                    dcc.Checklist(
                                        id={
                                            "type": f"{prefix}-folder-list",
                                            "index": group["folder"],
                                        },
                                        options=_checklist_options(folder_models),
                                        value=chosen,
                                        className="evaluation-model-list",
                                    ),
                                ],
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


def register_model_picker(prefix: str) -> None:
    @callback(
        Output(f"{prefix}-model-groups", "children"),
        Output(f"{prefix}-model-count", "children"),
        Output(f"{prefix}-selected", "data"),
        Output({"type": f"{prefix}-folder-list", "index": ALL}, "value"),
        Input(f"{prefix}-search", "value"),
        Input(f"{prefix}-clear-selection", "n_clicks"),
        Input({"type": f"{prefix}-select-folder", "index": ALL}, "n_clicks"),
        Input({"type": f"{prefix}-deselect-folder", "index": ALL}, "n_clicks"),
        Input({"type": f"{prefix}-folder-list", "index": ALL}, "value"),
        State({"type": f"{prefix}-folder-list", "index": ALL}, "id"),
        State(f"{prefix}-models", "data"),
        State(f"{prefix}-selected", "data"),
        State(f"{prefix}-search", "value"),
    )
    def update_model_list(
        query,
        _clear_selection,
        _select_folder,
        _deselect_folder,
        folder_values,
        folder_ids,
        models,
        selected,
        current_query,
    ):
        models = models or []
        triggered = ctx.triggered_id
        search = query if triggered == f"{prefix}-search" else current_query
        visible = filter_models(models, search)
        visible_ids = [model["id"] for model in visible]
        if triggered == f"{prefix}-clear-selection" and _click_value(
            f"{prefix}-clear-selection"
        ):
            selected = []
            return (
                dash.no_update,
                dash.no_update,
                selected,
                [[] for _ in folder_ids or []],
            )
        if isinstance(triggered, dict) and triggered.get("type") == f"{prefix}-select-folder":
            if not _pattern_click():
                return (
                    dash.no_update,
                    dash.no_update,
                    dash.no_update,
                    _unchanged_checklist_values(folder_ids),
                )
            selected = select_folder_models(
                selected, models, triggered.get("index"), search
            )
            return (
                dash.no_update,
                dash.no_update,
                selected,
                _folder_checklist_values(folder_ids, visible, selected),
            )
        if (
            isinstance(triggered, dict)
            and triggered.get("type") == f"{prefix}-deselect-folder"
        ):
            if not _pattern_click():
                return (
                    dash.no_update,
                    dash.no_update,
                    dash.no_update,
                    _unchanged_checklist_values(folder_ids),
                )
            selected = deselect_folder_models(
                selected, models, triggered.get("index"), search
            )
            return (
                dash.no_update,
                dash.no_update,
                selected,
                _folder_checklist_values(folder_ids, visible, selected),
            )
        if isinstance(triggered, dict) and triggered.get("type") == f"{prefix}-folder-list":
            checked = []
            for values in folder_values or []:
                checked.extend(values or [])
            selected = merge_selection(selected, visible_ids, checked)
            return (
                dash.no_update,
                dash.no_update,
                selected,
                _unchanged_checklist_values(folder_ids),
            )
        selected = list(selected or [])
        return (
            folder_groups(prefix, visible, selected, search),
            model_count_text(visible, models),
            selected,
            _unchanged_checklist_values(folder_ids),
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


def _checklist_options(models: list[dict]) -> list[dict]:
    return [{"label": model["full_name"], "value": model["id"]} for model in models]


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
