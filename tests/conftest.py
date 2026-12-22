import pytest
from helpers import GreedyDecisionManager, build_small_map

from robots.decision_manager import MODELS_DIR, DecisionManager
from simulation.config_manager import config_manager
from simulation.simulation_manager import SimulationManager


@pytest.fixture
def small_map_path(tmp_path):
    path = tmp_path / "small_map.json"
    build_small_map().save(path)
    return path


@pytest.fixture
def use_map(monkeypatch):
    """Points the global config to another map without touching config.json."""

    def _use_map(path):
        monkeypatch.setitem(config_manager._data, "WAREHOUSE_PATH", str(path))

    return _use_map


@pytest.fixture
def small_sim(small_map_path, use_map) -> SimulationManager:
    use_map(small_map_path)
    return SimulationManager(seed=0, decision_manager=GreedyDecisionManager())


@pytest.fixture(scope="session")
def decision_manager() -> DecisionManager:
    model_path = (
        MODELS_DIR / config_manager.neural_network_folder
    ) / config_manager.neural_network_file
    if not model_path.exists():
        pytest.skip(f"Configured model not found: {model_path}")
    return DecisionManager()


@pytest.fixture
def sim(decision_manager, tmp_path, use_map) -> SimulationManager:
    """Simulation on a copy of the configured map, driven by the network."""
    source = config_manager.warehouse_path
    copy = tmp_path / source.name
    copy.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    use_map(copy)
    return SimulationManager(seed=0, decision_manager=decision_manager)
