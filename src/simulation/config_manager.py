import json
from pathlib import Path


class ConfigManager:
    def __init__(self, config_path: str | Path = "config.json") -> None:
        self.config_path = Path(config_path)
        self._data: dict[str, str] = self._load()
        self.data_keys = {
            "WAREHOUSE_PATH",
            "NEURAL_NETWORK",
            "MAX_ROBOTS",
            "MOVE_TIME",
            "TIME_TO_ENTER",
            "TIME_TO_LEAVE",
            "BASE_SHELL_INTERACTION_TIME",
            "PER_LEVEL_SHELL_INTERACTION_TIME",
        }

    def _load(self) -> dict[str, str]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file doesn't exist: {self.config_path}")
        saved = json.loads(self.config_path.read_text(encoding="utf-8"))
        return saved

    def _save(self) -> None:
        self.config_path.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get(self, key: str) -> str:
        return self._data.get(key)

    def set(self, key: str, value: str) -> None:
        if key not in self.data_keys:
            raise KeyError(f"Unknown config key: {key}")
        self._data[key] = value
        self._save()

    @property
    def moving_time(self):
        return self.get("MOVING_TIME")

    @property
    def entering_time(self):
        return self.get("TIME_TO_ENTER")

    @property
    def leaving_time(self):
        return self.get("TIME_TO_LEAVE")

    @property
    def base_shelf_interaction_time(self):
        return self.get("BASE_SHELL_INTERACTION_TIME")

    @property
    def per_level_shelf_interaction_time(self):
        return self.get("PER_LEVEL_SHELL_INTERACTION_TIME")

    @property
    def max_robots(self):
        return self.get("MAX_ROBOTS")

    @property
    def waiting_time(self):
        return self.get("WAIT_TIME")


config_manager = ConfigManager()
