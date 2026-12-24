import numpy as np
import pytest
import torch

from robots.decision_manager import DecisionManager
from utils.enums import Action


def test_parse_hidden_layers():
    parse = DecisionManager._parse_hidden_layers
    assert parse("MLP_512_256") == {"mlp_layers": [512, 256]}
    assert parse("CNN_k3c16p1MLP_256") == {
        "cnn_layers": [(3, 16, 1)],
        "mlp_layers": [256],
    }
    assert parse("CNN_k5c32p1_k3c32p1MLP_256")["cnn_layers"] == [
        (5, 32, 1),
        (3, 32, 1),
    ]
    with pytest.raises(NotImplementedError):
        parse("GNN_1")


def test_parse_file_name_params():
    name = "v9_r60_u10_l500000_s16384_b30_g0950_t4000_d0995_search1"
    assert DecisionManager._int_param(name, "v") == 9
    assert DecisionManager._int_param(name, "s") == 16384
    assert DecisionManager._int_param(name, "g") == 950
    assert DecisionManager._int_param("v7_g0990_t1500", "d", 995) == 995
    with pytest.raises(ValueError):
        DecisionManager._int_param(name, "x")

    modulo = "v7_modX(1, -1)_modY(5, -5)_dis5"
    assert DecisionManager._tuple_param(modulo, "modX") == (1, -1)
    assert DecisionManager._tuple_param(modulo, "modY") == (5, -5)
    assert DecisionManager._tuple_param(name, "modX") == ()


def test_infer_view_dims():
    cnn_state = {"cnn.0.weight": torch.zeros(16, 3, 3, 3), "cnn.0.bias": None}
    assert DecisionManager._infer_view_dims(cnn_state, 9, 2) == 3
    mlp_state = {"network.0.weight": torch.zeros(512, 4 * 7 * 7 + 2)}
    assert DecisionManager._infer_view_dims(mlp_state, 7, 2) == 4


def test_int_to_action_matches_training_order():
    assert [DecisionManager.int_to_action(i) for i in range(5)] == [
        Action.UP,
        Action.RIGHT,
        Action.DOWN,
        Action.LEFT,
        Action.WAIT,
    ]
    with pytest.raises(ValueError):
        DecisionManager.int_to_action(5)


def test_missing_model_file_raises():
    with pytest.raises(FileNotFoundError):
        DecisionManager("MLP_512", "does_not_exist.pth")


def test_model_config_keeps_the_file_suffix():
    from robots.decision_manager import MODELS_DIR

    folder = "MLP_512_256"
    file_name = "v7_r60_u30_l500000_s32768_b10_g0950_t3000_d0995_search1.pth"
    if not (MODELS_DIR / folder / file_name).exists():
        pytest.skip(f"Model not found: {folder}/{file_name}")
    manager = DecisionManager(folder, file_name)
    assert manager.model_config.suffix == "search1"
    assert manager.model_config.get_model_path().name == file_name


def test_configured_model_loads_and_returns_actions(decision_manager):
    config = decision_manager.model_config
    assert config.grid_size == (20, 20)
    observations = {
        robot_id: {
            "view": np.zeros(config.get_view_input_shape(), dtype=np.uint8),
            "additional_input": np.zeros(
                config.get_additional_input_size(), dtype=np.float32
            ),
        }
        for robot_id in (3, 11)
    }
    actions = decision_manager.get_actions(observations)
    assert set(actions) == {3, 11}
    assert all(isinstance(a, Action) for a in actions.values())
    assert decision_manager.get_actions({}) == {}
