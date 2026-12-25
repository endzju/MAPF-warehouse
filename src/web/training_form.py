"""Defaults and architecture edits for the Training page."""

from copy import deepcopy

from simulation.config_manager import config_manager
from training.models.depot import Depot
from warehouse.warehouse_map import WarehouseMap
from web.config_form import (
    resolved_warehouse_path,
    warehouse_choice_name,
    warehouse_choices,
)

DEFAULT_MLP_NEURONS = 256
DEFAULT_CNN_LAYER = {"kernel": 3, "channels": 16, "padding": 1}
DEFAULT_GNN = {
    "cnn_layers": [deepcopy(DEFAULT_CNN_LAYER)],
    "central_mlp": [256],
    "neighbor_mlp": [256],
    "num_heads": 4,
    "attention_size": 64,
    "output_mlp": [128],
}

ENV_DEFAULTS = {
    "step_limit": 4000,
    "max_robots": 60,
    "num_tasks": 300,
    "batch_size": 16384,
    "num_batches": 100,
    "buffer_length": 500000,
    "target_update_interval": 10,
    "gamma": 0.95,
    "num_episodes": 1000,
    "epsilon_min": 0.01,
    "epsilon_decay": 0.995,
    "suffix": "",
    "evaluate_after_training": True,
}


def empty_architecture() -> dict:
    return {
        "mlp": False,
        "cnn": False,
        "gnn": False,
        "mlp_layers": [],
        "cnn_layers": [],
        "gnn_config": deepcopy(DEFAULT_GNN),
    }


def default_warehouse() -> str | None:
    maps = warehouse_choices()
    current = warehouse_choice_name(str(config_manager.get("WAREHOUSE_PATH")))
    if current in maps:
        return current
    return maps[0] if maps else None


def can_add(architecture: dict, kind: str) -> bool:
    has_mlp = bool(architecture.get("mlp"))
    has_cnn = bool(architecture.get("cnn"))
    has_gnn = bool(architecture.get("gnn"))
    if kind == "mlp":
        return not has_mlp and not has_gnn
    if kind == "cnn":
        return not has_cnn and not has_gnn
    if kind == "cnn_mlp":
        return not has_mlp and not has_cnn and not has_gnn
    if kind == "gnn":
        return not has_mlp and not has_cnn and not has_gnn
    return False


def add_block(architecture: dict, kind: str) -> dict:
    updated = deepcopy(architecture)
    if not can_add(updated, kind):
        return updated
    if kind in {"mlp", "cnn_mlp"}:
        updated["mlp"] = True
        if not updated["mlp_layers"]:
            updated["mlp_layers"] = [DEFAULT_MLP_NEURONS]
    if kind in {"cnn", "cnn_mlp"}:
        updated["cnn"] = True
        if not updated["cnn_layers"]:
            updated["cnn_layers"] = [deepcopy(DEFAULT_CNN_LAYER)]
    if kind == "gnn":
        updated["gnn"] = True
        updated["gnn_config"] = deepcopy(DEFAULT_GNN)
    return updated


def remove_block(architecture: dict, kind: str) -> dict:
    updated = deepcopy(architecture)
    if kind == "mlp":
        updated["mlp"] = False
        updated["mlp_layers"] = []
    elif kind == "cnn":
        updated["cnn"] = False
        updated["cnn_layers"] = []
    elif kind == "gnn":
        updated["gnn"] = False
        updated["gnn_config"] = deepcopy(DEFAULT_GNN)
    return updated


def add_mlp_layer(architecture: dict) -> dict:
    updated = deepcopy(architecture)
    if updated.get("mlp"):
        updated["mlp_layers"] = [*updated.get("mlp_layers", []), DEFAULT_MLP_NEURONS]
    return updated


def remove_mlp_layer(architecture: dict, index: int) -> dict:
    updated = deepcopy(architecture)
    layers = list(updated.get("mlp_layers") or [])
    if updated.get("mlp") and 0 <= index < len(layers) and len(layers) > 1:
        del layers[index]
        updated["mlp_layers"] = layers
    return updated


def add_cnn_layer(architecture: dict) -> dict:
    updated = deepcopy(architecture)
    if updated.get("cnn"):
        updated["cnn_layers"] = [
            *updated.get("cnn_layers", []),
            deepcopy(DEFAULT_CNN_LAYER),
        ]
    return updated


def remove_cnn_layer(architecture: dict, index: int) -> dict:
    updated = deepcopy(architecture)
    layers = list(updated.get("cnn_layers") or [])
    if updated.get("cnn") and 0 <= index < len(layers) and len(layers) > 1:
        del layers[index]
        updated["cnn_layers"] = layers
    return updated


def add_gnn_cnn_layer(architecture: dict) -> dict:
    updated = deepcopy(architecture)
    if updated.get("gnn"):
        config = deepcopy(updated.get("gnn_config") or DEFAULT_GNN)
        config["cnn_layers"] = [
            *(_cnn_layer_dicts(config.get("cnn_layers")) or [deepcopy(DEFAULT_CNN_LAYER)]),
            deepcopy(DEFAULT_CNN_LAYER),
        ]
        updated["gnn_config"] = config
    return updated


def remove_gnn_cnn_layer(architecture: dict, index: int) -> dict:
    updated = deepcopy(architecture)
    if not updated.get("gnn"):
        return updated
    config = deepcopy(updated.get("gnn_config") or DEFAULT_GNN)
    layers = _cnn_layer_dicts(config.get("cnn_layers"))
    if 0 <= index < len(layers) and len(layers) > 1:
        del layers[index]
        config["cnn_layers"] = layers
        updated["gnn_config"] = config
    return updated


def add_gnn_mlp_layer(architecture: dict, key: str) -> dict:
    updated = deepcopy(architecture)
    if not updated.get("gnn") or key not in {"central_mlp", "neighbor_mlp", "output_mlp"}:
        return updated
    config = deepcopy(updated.get("gnn_config") or DEFAULT_GNN)
    config[key] = [*config.get(key, []), DEFAULT_MLP_NEURONS]
    updated["gnn_config"] = config
    return updated


def remove_gnn_mlp_layer(architecture: dict, key: str, index: int) -> dict:
    updated = deepcopy(architecture)
    if not updated.get("gnn") or key not in {"central_mlp", "neighbor_mlp", "output_mlp"}:
        return updated
    config = deepcopy(updated.get("gnn_config") or DEFAULT_GNN)
    layers = list(config.get(key) or [])
    if 0 <= index < len(layers) and len(layers) > 1:
        del layers[index]
        config[key] = layers
        updated["gnn_config"] = config
    return updated


def with_layer_values(
    architecture: dict,
    mlp_layers: list | None = None,
    cnn_kernels: list | None = None,
    cnn_channels: list | None = None,
    cnn_paddings: list | None = None,
    gnn_central: list | None = None,
    gnn_neighbor: list | None = None,
    gnn_output: list | None = None,
    gnn_heads=None,
    gnn_attention=None,
    gnn_cnn_kernels: list | None = None,
    gnn_cnn_channels: list | None = None,
    gnn_cnn_paddings: list | None = None,
) -> dict:
    """Copies typed layer values onto the architecture, keeping defaults if empty."""
    updated = deepcopy(architecture)
    if updated.get("mlp") and mlp_layers is not None:
        updated["mlp_layers"] = [
            _int_or(value, DEFAULT_MLP_NEURONS) for value in mlp_layers
        ]
    if updated.get("cnn") and cnn_kernels is not None:
        updated["cnn_layers"] = _cnn_layers_from_inputs(
            cnn_kernels, cnn_channels, cnn_paddings
        )
    if updated.get("gnn"):
        config = deepcopy(updated.get("gnn_config") or DEFAULT_GNN)
        if gnn_cnn_kernels is not None:
            config["cnn_layers"] = _cnn_layers_from_inputs(
                gnn_cnn_kernels, gnn_cnn_channels, gnn_cnn_paddings
            )
        if gnn_central is not None:
            config["central_mlp"] = [
                _int_or(value, DEFAULT_MLP_NEURONS) for value in gnn_central
            ]
        if gnn_neighbor is not None:
            config["neighbor_mlp"] = [
                _int_or(value, DEFAULT_MLP_NEURONS) for value in gnn_neighbor
            ]
        if gnn_output is not None:
            config["output_mlp"] = [
                _int_or(value, DEFAULT_MLP_NEURONS) for value in gnn_output
            ]
        if gnn_heads is not None:
            config["num_heads"] = _int_or(gnn_heads, DEFAULT_GNN["num_heads"])
        if gnn_attention is not None:
            config["attention_size"] = _int_or(
                gnn_attention, DEFAULT_GNN["attention_size"]
            )
        updated["gnn_config"] = config
    return updated


def _cnn_layers_from_inputs(kernels, channels, paddings) -> list[dict]:
    kernels = kernels or []
    channels = channels or []
    paddings = paddings or []
    count = max(len(kernels), len(channels), len(paddings), 1)
    layers = []
    for index in range(count):
        layers.append(
            {
                "kernel": _int_or(_at(kernels, index), DEFAULT_CNN_LAYER["kernel"]),
                "channels": _int_or(
                    _at(channels, index), DEFAULT_CNN_LAYER["channels"]
                ),
                "padding": _int_or(
                    _at(paddings, index), DEFAULT_CNN_LAYER["padding"]
                ),
            }
        )
    return layers


def _cnn_layer_dicts(layers) -> list[dict]:
    result = []
    for layer in layers or []:
        if isinstance(layer, dict):
            result.append(
                {
                    "kernel": int(layer.get("kernel", DEFAULT_CNN_LAYER["kernel"])),
                    "channels": int(
                        layer.get("channels", DEFAULT_CNN_LAYER["channels"])
                    ),
                    "padding": int(layer.get("padding", DEFAULT_CNN_LAYER["padding"])),
                }
            )
        else:
            kernel, channels, padding = layer
            result.append(
                {
                    "kernel": int(kernel),
                    "channels": int(channels),
                    "padding": int(padding),
                }
            )
    return result


def _cnn_layer_tuples(layers) -> list[tuple[int, int, int]]:
    return [
        (layer["kernel"], layer["channels"], layer["padding"])
        for layer in _cnn_layer_dicts(layers or [DEFAULT_CNN_LAYER])
    ]


def _at(values: list, index: int):
    if 0 <= index < len(values):
        return values[index]
    return None


def _int_or(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def architecture_ready(architecture: dict) -> bool:
    return bool(
        architecture.get("mlp") or architecture.get("cnn") or architecture.get("gnn")
    )


def hidden_layers_from_architecture(architecture: dict) -> tuple[str, dict]:
    """Returns the model kind and hidden-layer config for a built network."""
    if not architecture_ready(architecture):
        raise ValueError("Add a network architecture before starting training.")
    if architecture.get("gnn"):
        config = architecture.get("gnn_config") or DEFAULT_GNN
        return "gnn", {
            "cnn_layers": _cnn_layer_tuples(
                config.get("cnn_layers") or DEFAULT_GNN["cnn_layers"]
            ),
            "central_mlp": list(config.get("central_mlp") or DEFAULT_GNN["central_mlp"]),
            "neighbor_mlp": list(
                config.get("neighbor_mlp") or DEFAULT_GNN["neighbor_mlp"]
            ),
            "num_heads": int(config.get("num_heads") or DEFAULT_GNN["num_heads"]),
            "attention_size": int(
                config.get("attention_size") or DEFAULT_GNN["attention_size"]
            ),
            "output_mlp": list(config.get("output_mlp") or DEFAULT_GNN["output_mlp"]),
        }
    hidden_layers: dict = {}
    if architecture.get("cnn"):
        hidden_layers["cnn_layers"] = _cnn_layer_tuples(
            architecture.get("cnn_layers") or [DEFAULT_CNN_LAYER]
        )
        hidden_layers["mlp_layers"] = list(architecture.get("mlp_layers") or [])
        return "cnn", hidden_layers
    hidden_layers["mlp_layers"] = list(
        architecture.get("mlp_layers") or [DEFAULT_MLP_NEURONS]
    )
    return "mlp", hidden_layers


def warehouse_training_layout(warehouse_name: str) -> dict:
    """Grid size, obstacles and depots taken from a warehouse map."""
    name = str(warehouse_name or "").strip()
    if not name:
        raise ValueError("Choose a warehouse for training.")
    path = resolved_warehouse_path(name)
    if not path.is_file():
        raise ValueError(f"Warehouse file not found on the server: {name}")
    warehouse_map = WarehouseMap()
    warehouse_map.load(path)
    input_positions = sorted(warehouse_map.get_input_depot_positions())
    output_positions = sorted(warehouse_map.get_output_depot_positions())
    if input_positions and output_positions:
        if len(input_positions) != len(output_positions):
            raise ValueError(
                "The warehouse needs the same number of input and output depots."
            )
        input_depots = [Depot(pos) for pos in input_positions]
        output_depots = [Depot(pos) for pos in output_positions]
    else:
        input_depots = None
        output_depots = None
    return {
        "path": path,
        "grid_size": (warehouse_map.width, warehouse_map.height),
        "obstacles": set(warehouse_map.get_obstacle_positions()),
        "input_depots": input_depots,
        "output_depots": output_depots,
    }


def parse_training_request(values: dict) -> dict:
    """Turns Training page fields into a runnable training request."""
    architecture = with_layer_values(
        values.get("architecture") or empty_architecture(),
        mlp_layers=values.get("mlp_layers"),
        cnn_kernels=values.get("cnn_kernels"),
        cnn_channels=values.get("cnn_channels"),
        cnn_paddings=values.get("cnn_paddings"),
        gnn_central=values.get("gnn_central"),
        gnn_neighbor=values.get("gnn_neighbor"),
        gnn_output=values.get("gnn_output"),
        gnn_heads=values.get("gnn_heads"),
        gnn_attention=values.get("gnn_attention"),
        gnn_cnn_kernels=values.get("gnn_cnn_kernels"),
        gnn_cnn_channels=values.get("gnn_cnn_channels"),
        gnn_cnn_paddings=values.get("gnn_cnn_paddings"),
    )
    model_kind, hidden_layers = hidden_layers_from_architecture(architecture)
    layout = warehouse_training_layout(values.get("warehouse"))
    evaluate = values.get("evaluate")
    if isinstance(evaluate, list):
        evaluate_after = "evaluate" in evaluate
    else:
        evaluate_after = bool(evaluate)
    return {
        "model_kind": model_kind,
        "hidden_layers": hidden_layers,
        "warehouse": layout,
        "step_limit": _positive_int(values.get("step_limit"), "Step limit"),
        "max_robots": _positive_int(values.get("max_robots"), "Max robots"),
        "num_tasks": _positive_int(values.get("num_tasks"), "Tasks per episode"),
        "batch_size": _positive_int(values.get("batch_size"), "Batch size"),
        "num_batches": _positive_int(values.get("num_batches"), "num_batches"),
        "buffer_length": _positive_int(values.get("buffer_length"), "Buffer length"),
        "target_update_interval": _positive_int(
            values.get("target_update_interval"), "target_update_interval"
        ),
        "gamma": _unit_float(values.get("gamma"), "Discount factor"),
        "num_episodes": _positive_int(values.get("num_episodes"), "num_episodes"),
        "epsilon_min": _unit_float(values.get("epsilon_min"), "epsilon_min"),
        "epsilon_decay": _unit_float(values.get("epsilon_decay"), "epsilon_decay"),
        "suffix": str(values.get("suffix") or ""),
        "evaluate_after_training": evaluate_after,
    }


def _positive_int(value, label: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a whole number.") from exc
    if number < 1:
        raise ValueError(f"{label} must be at least 1.")
    return number


def _unit_float(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if number < 0 or number > 1:
        raise ValueError(f"{label} must be between 0 and 1.")
    return number
