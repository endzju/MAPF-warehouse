"""Reads and saves simulation config for the Configuration page."""

import json
from pathlib import Path

from robots.decision_manager import MODELS_DIR
from simulation.config_manager import config_manager
from utils.enums import PlacementStrategy, SimulationStatus
from web.simulation_runner import current_status, reload_after_config

TIME_KEYS = (
    "MOVE_TIME",
    "WAIT_TIME",
    "TIME_TO_ENTER",
    "TIME_TO_LEAVE",
    "BASE_SHELL_INTERACTION_TIME",
    "PER_LEVEL_SHELL_INTERACTION_TIME",
)


def config_locked() -> bool:
    return current_status() != SimulationStatus.STOPPED


def lock_message() -> str:
    status = current_status()
    if status == SimulationStatus.STOPPED:
        return ""
    if status == SimulationStatus.STOPPING:
        return (
            "The simulation is stopping. Configuration can change after "
            "every robot has left."
        )
    return "Stop the simulation before changing configuration."


def maps_dir() -> Path:
    return config_manager.config_path.parent / "maps"


def warehouse_choices() -> list[str]:
    """JSON map file names in the maps folder on the server."""
    directory = maps_dir()
    if not directory.is_dir():
        return []
    return sorted(path.name for path in directory.glob("*.json"))


def warehouse_choice_name(value: str) -> str:
    """File name shown in the configuration dropdown."""
    return Path(str(value or "")).name


def network_folders() -> list[str]:
    if not MODELS_DIR.is_dir():
        return []
    return sorted(path.name for path in MODELS_DIR.iterdir() if path.is_dir())


def network_files(folder: str | None) -> list[str]:
    if not folder or not _plain_name(folder):
        return []
    directory = MODELS_DIR / folder
    if not directory.is_dir():
        return []
    return sorted(path.name for path in directory.glob("*.pth"))


def resolved_warehouse_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    root = config_manager.config_path.parent
    direct = root / path
    if direct.is_file():
        return direct
    return maps_dir() / path.name


def stored_warehouse_path(path: Path) -> str:
    root = config_manager.config_path.parent.resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)


def parse_form(values: dict) -> dict[str, object]:
    """Turns form fields into config values, or raises ValueError."""
    warehouse = str(values.get("warehouse_path") or "").strip()
    if not warehouse:
        raise ValueError("Choose a warehouse file on the server.")
    warehouse_file = resolved_warehouse_path(warehouse)
    if not warehouse_file.is_file():
        raise ValueError(f"Warehouse file not found on the server: {warehouse}")

    folder = str(values.get("network_folder") or "").strip()
    network_file = str(values.get("network_file") or "").strip()
    if not _plain_name(folder) or not _plain_name(network_file):
        raise ValueError("Choose a network folder and file on the server.")
    model_path = MODELS_DIR / folder / network_file
    if not model_path.is_file():
        raise ValueError(
            f"Network file not found on the server: {folder}/{network_file}"
        )

    max_robots = _positive_int(values.get("max_robots"), "Max robots")
    placement = str(values.get("placement") or "")
    try:
        PlacementStrategy(placement)
    except ValueError as exc:
        raise ValueError("Unknown placement strategy.") from exc

    parsed: dict[str, object] = {
        "WAREHOUSE_PATH": stored_warehouse_path(warehouse_file),
        "NEURAL_NETWORK_FOLDER": folder,
        "NEURAL_NETWORK_FILE": network_file,
        "MAX_ROBOTS": max_robots,
        "PLACEMENT_STRATEGY": placement,
    }
    labels = {
        "MOVE_TIME": "Move time",
        "WAIT_TIME": "Wait time",
        "TIME_TO_ENTER": "Time to enter",
        "TIME_TO_LEAVE": "Time to leave",
        "BASE_SHELL_INTERACTION_TIME": "Base shelf interaction time",
        "PER_LEVEL_SHELL_INTERACTION_TIME": "Per-level shelf interaction time",
    }
    fields = {
        "MOVE_TIME": values.get("move_time"),
        "WAIT_TIME": values.get("wait_time"),
        "TIME_TO_ENTER": values.get("enter_time"),
        "TIME_TO_LEAVE": values.get("leave_time"),
        "BASE_SHELL_INTERACTION_TIME": values.get("base_shelf"),
        "PER_LEVEL_SHELL_INTERACTION_TIME": values.get("per_level"),
    }
    for key in TIME_KEYS:
        parsed[key] = _positive_float(fields[key], labels[key])
    return parsed


def save_form(values: dict) -> str:
    """Writes config.json and reloads a stopped simulation. Returns a message."""
    if config_locked():
        raise ValueError(lock_message())
    parsed = parse_form(values)
    config_manager.update(parsed)
    _assert_saved(parsed)
    try:
        reload_after_config()
    except Exception as exc:
        raise ValueError(
            f"Saved to config.json, but the simulation could not reload: {exc}"
        ) from exc
    return "Saved to config.json."


def _assert_saved(parsed: dict[str, object]) -> None:
    saved = json.loads(config_manager.config_path.read_text(encoding="utf-8"))
    for key, value in parsed.items():
        if saved.get(key) != value:
            raise RuntimeError(f"config.json did not keep {key}.")


def _plain_name(value: str) -> bool:
    return bool(value) and Path(value).name == value and value not in {".", ".."}


def _positive_int(value, label: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a whole number.") from exc
    if number < 1 or float(value) != number:
        raise ValueError(f"{label} must be a whole number of at least 1.")
    return number


def _positive_float(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if number <= 0:
        raise ValueError(f"{label} must be greater than 0.")
    return number
