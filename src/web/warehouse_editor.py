"""In-memory warehouse map edited on the Warehouse page."""

from pathlib import Path

from simulation.config_manager import config_manager
from utils.enums import DepotType
from warehouse.warehouse_cells import Depot, FloorCell, ObstacleCell, StorageCell
from warehouse.warehouse_map import WarehouseMap

MAPS_DIR_NAME = "maps"
MAX_SIDE = 60
DEFAULT_CAPACITY = 4
# Same square range as the output-depot zone used by the warehouse and training.
DEPOT_CLEARANCE = 2

_map = WarehouseMap()
_name = ""


def reset_editor() -> None:
    """Clears the editor. Used by tests."""
    global _map, _name
    _map = WarehouseMap()
    _name = ""


def maps_dir() -> Path:
    return config_manager.config_path.parent / MAPS_DIR_NAME


def map_choices() -> list[str]:
    """JSON map file names in the maps folder on the server."""
    directory = maps_dir()
    if not directory.is_dir():
        return []
    return sorted(path.name for path in directory.glob("*.json"))


def current_map_file() -> str | None:
    """Saved file name for the open map, if that file is on the server."""
    if not _name:
        return None
    filename = f"{_name}.json"
    if filename in map_choices():
        return filename
    return None


def current_map() -> WarehouseMap:
    return _map


def current_name() -> str:
    return _name


def has_map() -> bool:
    return _map.width > 0 and _map.height > 0


def editor_fields() -> dict:
    """Height, width and name shown in the editor form."""
    if not has_map():
        return {"height": 20, "width": 20, "name": _name}
    return {
        "height": _map.height,
        "width": _map.width,
        "name": _name,
    }


def create_map(height, width, name) -> str:
    global _map, _name
    height = _side(height, "Height")
    width = _side(width, "Width")
    _name = _plain_name(name) if str(name or "").strip() else ""
    _map = WarehouseMap(width, height)
    label = _name or "map"
    return f"Created {label} ({width}x{height})."


def save_map(height, width, name) -> str:
    """Writes the current map. Height and width must match the open map."""
    if not has_map():
        raise ValueError("Create or load a map first.")
    height = _side(height, "Height")
    width = _side(width, "Width")
    name = _plain_name(name)
    if (width, height) != (_map.width, _map.height):
        raise ValueError("Create a map before changing height or width.")
    path = map_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    _map.save(path)
    global _name
    _name = name
    return f"Saved {name}.json."


def load_map(name) -> str:
    if not str(name or "").strip():
        raise ValueError("Choose a map file on the server.")
    name = _plain_name(name)
    path = map_path(name)
    if not path.is_file():
        raise ValueError(f"Warehouse file not found: {name}.json")
    load_path(path)
    return f"Loaded {name}."


def load_path(path: str | Path) -> None:
    global _map, _name
    path = Path(path)
    loaded = WarehouseMap()
    loaded.load(path)
    _map = loaded
    _name = path.stem


def map_path(name: str) -> Path:
    return maps_dir() / f"{_plain_name(name)}.json"


def paint_cell(x, y, kind: str, capacity=DEFAULT_CAPACITY) -> None:
    """Places the selected cell type on the open map."""
    if not has_map():
        raise ValueError("Create or load a map first.")
    pos = (int(x), int(y))
    if not (0 <= pos[0] < _map.width and 0 <= pos[1] < _map.height):
        raise ValueError("That cell is outside the warehouse.")
    if kind == "storage" and _near_depot(pos):
        raise ValueError("Storage cannot be placed within 2 cells of a depot.")
    _map.set_cell(pos, _cell_for(kind, pos, capacity))
    if kind in {"input", "output"}:
        _clear_storage_near(pos)


def figure_data() -> tuple[dict, dict]:
    """Layout and state for drawing the editor map without robots."""
    storage = sorted(_map.get_storage_cells().items())
    layout = {
        "width": _map.width,
        "height": _map.height,
        "obstacles": sorted(_map.get_obstacle_positions()),
        "input_depots": sorted(_map.get_input_depot_positions()),
        "output_depots": sorted(_map.get_output_depot_positions()),
        "storage_cells": [
            {"pos": pos, "max_capacity": cell.max_capacity}
            for pos, cell in storage
        ],
    }
    state = {
        "robots": [],
        "storage_cells": [
            {"pos": pos, "count": len(cell.containers)}
            for pos, cell in storage
        ],
    }
    return layout, state


def _near_depot(pos: tuple[int, int]) -> bool:
    depots = (
        _map.get_input_depot_positions() | _map.get_output_depot_positions()
    )
    return any(_in_depot_range(pos, depot) for depot in depots)


def _clear_storage_near(depot: tuple[int, int]) -> None:
    """Removes storage cells that sit within the depot clearance."""
    for storage_pos in list(_map.get_storage_cells()):
        if _in_depot_range(storage_pos, depot):
            _map.set_cell(storage_pos, FloorCell(storage_pos))


def _in_depot_range(pos: tuple[int, int], depot: tuple[int, int]) -> bool:
    return (
        max(abs(pos[0] - depot[0]), abs(pos[1] - depot[1])) <= DEPOT_CLEARANCE
    )


def _cell_for(kind: str, pos: tuple[int, int], capacity):
    if kind == "floor":
        return FloorCell(pos)
    if kind == "wall":
        return ObstacleCell(pos)
    if kind == "input":
        return Depot(pos, DepotType.INPUT)
    if kind == "output":
        return Depot(pos, DepotType.OUTPUT)
    if kind == "storage":
        return StorageCell(pos, _capacity(capacity))
    raise ValueError("Select a cell type.")


def _capacity(value) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Capacity must be a whole number.") from exc
    if number < 1 or float(value) != number:
        raise ValueError("Capacity must be a whole number of at least 1.")
    return number


def _side(value, label: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a whole number.") from exc
    if number < 1 or number > MAX_SIDE or float(value) != number:
        raise ValueError(
            f"{label} must be a whole number from 1 to {MAX_SIDE}."
        )
    return number


def _plain_name(value) -> str:
    name = str(value or "").strip()
    if name.lower().endswith(".json"):
        name = name[:-5]
    if (
        not name
        or Path(name).name != name
        or name in {".", ".."}
        or any(char in name for char in '\\/:*?"<>|')
    ):
        raise ValueError("Name must be a file name without a folder.")
    return name
