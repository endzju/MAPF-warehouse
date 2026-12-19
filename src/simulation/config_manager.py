import json
from pathlib import Path

from utils.enums import PlacementStrategy

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

DEFAULTS: dict[str, object] = {
    "WAREHOUSE_PATH": "maps/warehouse_20x20.json",
    "NEURAL_NETWORK_FOLDER": "CNN_k3c16p1MLP_256",
    "NEURAL_NETWORK_FILE": "v9_r60_u10_l500000_s16384_b30_g0950_t4000_d0995_4dims4.pth",
    "TRAINING_GRID_SIZE": [20, 20],
    "MAX_ROBOTS": 30,
    "PLACEMENT_STRATEGY": PlacementStrategy.CLOSEST.value,
    "TICK_TIME": 0.1,
    "MOVE_TIME": 0.5,
    "WAIT_TIME": 0.5,
    "TIME_TO_ENTER": 1.0,
    "TIME_TO_LEAVE": 1.0,
    "BASE_SHELL_INTERACTION_TIME": 1.0,
    "PER_LEVEL_SHELL_INTERACTION_TIME": 0.2,
}


class ConfigManager:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)
        self.data_keys = set(DEFAULTS)
        self._data: dict[str, object] = self._load()

    def reload(self) -> None:
        self._data = self._load()

    def _load(self) -> dict[str, object]:
        if not self.config_path.exists():
            return dict(DEFAULTS)
        saved = json.loads(self.config_path.read_text(encoding="utf-8") or "{}")
        unknown = set(saved) - self.data_keys
        if unknown:
            raise KeyError(f"Unknown config keys in {self.config_path}: {unknown}")
        return DEFAULTS | saved

    def _save(self) -> None:
        self.config_path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get(self, key: str) -> object:
        if key not in self.data_keys:
            raise KeyError(f"Unknown config key: {key}")
        return self._data[key]

    def set(self, key: str, value: object) -> None:
        if key not in self.data_keys:
            raise KeyError(f"Unknown config key: {key}")
        self._data[key] = value
        self._save()

    def update(self, values: dict[str, object]) -> None:
        """Replaces several keys and writes config.json once."""
        unknown = set(values) - self.data_keys
        if unknown:
            raise KeyError(f"Unknown config keys: {unknown}")
        self._data.update(values)
        self._save()

    def as_dict(self) -> dict[str, object]:
        return dict(self._data)

    def to_ticks(self, seconds: float) -> int:
        """Converts a duration to a whole number of ticks (at least one)."""
        return max(1, round(seconds / self.tick_time))

    @property
    def warehouse_path(self) -> Path:
        path = Path(str(self.get("WAREHOUSE_PATH")))
        if not path.is_absolute():
            path = self.config_path.parent / path
        return path

    @property
    def tick_time(self) -> float:
        return float(self.get("TICK_TIME"))

    @property
    def moving_time(self) -> float:
        return float(self.get("MOVE_TIME"))

    @property
    def waiting_time(self) -> float:
        return float(self.get("WAIT_TIME"))

    @property
    def entering_time(self) -> float:
        return float(self.get("TIME_TO_ENTER"))

    @property
    def leaving_time(self) -> float:
        return float(self.get("TIME_TO_LEAVE"))

    @property
    def base_shelf_interaction_time(self) -> float:
        return float(self.get("BASE_SHELL_INTERACTION_TIME"))

    @property
    def per_level_shelf_interaction_time(self) -> float:
        return float(self.get("PER_LEVEL_SHELL_INTERACTION_TIME"))

    @property
    def max_robots(self) -> int:
        return int(self.get("MAX_ROBOTS"))

    @property
    def placement_strategy(self) -> PlacementStrategy:
        return PlacementStrategy(self.get("PLACEMENT_STRATEGY"))

    @property
    def training_grid_size(self) -> tuple[int, int]:
        width, height = self.get("TRAINING_GRID_SIZE")
        return int(width), int(height)

    @property
    def neural_network_folder(self) -> str:
        return str(self.get("NEURAL_NETWORK_FOLDER"))

    @property
    def neural_network_file(self) -> str:
        return str(self.get("NEURAL_NETWORK_FILE"))


config_manager = ConfigManager()
