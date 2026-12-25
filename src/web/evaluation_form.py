"""Model listing and evaluation form defaults for the Evaluation page."""

from __future__ import annotations

import os
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parents[1] / "training" / "neural_networks" / "models"
DEFAULT_SIMULATIONS = 50
DEFAULT_ROBOT_COUNTS = list(range(10, 101, 5))
DEFAULT_CPU_PROCESSES = 4


def available_cpu_count() -> int:
    return max(1, os.cpu_count() or 1)


def default_cpu_processes() -> int:
    return min(DEFAULT_CPU_PROCESSES, available_cpu_count())


def default_robot_counts_text() -> str:
    return ", ".join(str(count) for count in DEFAULT_ROBOT_COUNTS)


def list_trained_models(models_dir: Path | None = None) -> list[dict]:
    """Returns trained .pth models with the full name used on the Training page."""
    root = models_dir or MODELS_DIR
    if not root.is_dir():
        return []
    models = []
    for path in sorted(root.glob("*/*.pth")):
        folder = path.parent.name
        models.append(
            {
                "id": f"{folder}/{path.name}",
                "full_name": f"{folder}_{path.stem}",
                "folder": folder,
                "file": path.name,
            }
        )
    return models


def group_models(models: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for model in models:
        grouped.setdefault(model["folder"], []).append(model)
    return [
        {"folder": folder, "models": grouped[folder]}
        for folder in sorted(grouped)
    ]


def filter_models(models: list[dict], query: str | None) -> list[dict]:
    needle = str(query or "").strip().lower()
    if not needle:
        return list(models)
    return [model for model in models if needle in model["full_name"].lower()]


def select_folder_models(
    selected: list[str] | None,
    models: list[dict],
    folder: str,
    query: str | None = None,
) -> list[str]:
    """Adds every visible model in the folder to the current selection."""
    merged = list(selected or [])
    for model in filter_models(models, query):
        if model["folder"] == folder and model["id"] not in merged:
            merged.append(model["id"])
    return merged


def deselect_folder_models(
    selected: list[str] | None,
    models: list[dict],
    folder: str,
    query: str | None = None,
) -> list[str]:
    """Removes every visible model in the folder from the current selection."""
    remove = {
        model["id"]
        for model in filter_models(models, query)
        if model["folder"] == folder
    }
    return [model_id for model_id in selected or [] if model_id not in remove]


def merge_selection(
    selected: list[str] | None,
    visible_ids: list[str],
    checked: list[str] | None,
) -> list[str]:
    """Keeps hidden selections and applies checkbox changes for the visible models."""
    visible = set(visible_ids)
    kept = [model_id for model_id in selected or [] if model_id not in visible]
    chosen = [model_id for model_id in checked or [] if model_id in visible]
    merged = []
    for model_id in [*kept, *chosen]:
        if model_id not in merged:
            merged.append(model_id)
    return merged


def parse_robot_counts(value: str | None) -> list[int]:
    text = str(value or "").strip()
    if not text:
        raise ValueError("Enter at least one robot count.")
    counts = []
    for part in text.replace(";", ",").split(","):
        item = part.strip()
        if not item:
            continue
        try:
            count = int(item)
        except ValueError as exc:
            raise ValueError("Robot counts must be whole numbers.") from exc
        if count < 1:
            raise ValueError("Robot counts must be at least 1.")
        if count not in counts:
            counts.append(count)
    if not counts:
        raise ValueError("Enter at least one robot count.")
    return counts


def parse_simulations(value) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Simulations per model must be a whole number.") from exc
    if count < 1:
        raise ValueError("Simulations per model must be at least 1.")
    return count


def parse_evaluation_request(values: dict) -> dict:
    selected = list(values.get("selected") or [])
    if not selected:
        raise ValueError("Select at least one trained model.")
    models = {model["id"]: model for model in list_trained_models()}
    chosen = []
    for model_id in selected:
        model = models.get(model_id)
        if model is None:
            raise ValueError(f"Trained model not found: {model_id}")
        chosen.append(model)
    return {
        "models": chosen,
        "simulations": parse_simulations(values.get("simulations")),
        "robot_counts": parse_robot_counts(values.get("robot_counts")),
        "cpu_processes": parse_cpu_processes(values.get("cpu_processes")),
    }


def parse_cpu_processes(value, available: int | None = None) -> int:
    limit = available if available is not None else available_cpu_count()
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("CPU processes must be a whole number.") from exc
    if count < 1:
        raise ValueError("CPU processes must be at least 1.")
    if count > limit:
        raise ValueError(f"CPU processes cannot exceed the {limit} available.")
    return count
