"""Defaults and architecture edits for the Training page."""

from copy import deepcopy

from simulation.config_manager import config_manager
from web.config_form import warehouse_choice_name, warehouse_choices

DEFAULT_MLP_NEURONS = 256
DEFAULT_CNN_LAYER = {"kernel": 3, "channels": 16, "padding": 1}
DEFAULT_GNN = {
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
) -> dict:
    """Copies typed layer values onto the architecture, keeping defaults if empty."""
    updated = deepcopy(architecture)
    if updated.get("mlp") and mlp_layers is not None:
        updated["mlp_layers"] = [
            _int_or(value, DEFAULT_MLP_NEURONS) for value in mlp_layers
        ]
    if updated.get("cnn") and cnn_kernels is not None:
        kernels = cnn_kernels or []
        channels = cnn_channels or []
        paddings = cnn_paddings or []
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
        updated["cnn_layers"] = layers
    if updated.get("gnn"):
        config = deepcopy(updated.get("gnn_config") or DEFAULT_GNN)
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


def _at(values: list, index: int):
    if 0 <= index < len(values):
        return values[index]
    return None


def _int_or(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
