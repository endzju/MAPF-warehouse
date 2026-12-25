import torch

from training.neural_networks.architectures.gat import (
    EDGE_FEATURE_SIZE,
    GAT,
    build_edge_features,
)
from training.neural_networks.model_config import ModelConfig


def _gat_config():
    return ModelConfig(
        model_class=GAT,
        hidden_layers={
            "cnn_layers": [(3, 16, 1)],
            "central_mlp": [32],
            "neighbor_mlp": [32],
            "num_heads": 2,
            "attention_size": 8,
            "output_mlp": [16],
        },
        device=torch.device("cpu"),
        grid_size=(8, 8),
        step_limit=20,
        view_size=7,
        view_dims=4,
        num_robots=3,
    )


def test_edge_features_include_neighbor_goal_offset():
    positions = torch.tensor([[[1.0, 2.0], [4.0, 6.0]]])
    goals = torch.tensor([[[0.0, 0.0], [5.0, 1.0]]])

    edges = build_edge_features(positions, goals)

    assert edges.shape == (1, 2, 2, EDGE_FEATURE_SIZE)
    # From agent 0 to the goal of agent 1.
    assert edges[0, 0, 1, 3].item() == 4.0
    assert edges[0, 0, 1, 4].item() == -1.0


def test_gat_forward_uses_cnn_and_neighbor_features_without_views():
    config = _gat_config()
    model = GAT(model_config=config)
    batch, agents = 2, 3
    views = torch.zeros(batch, agents, config.view_dims, config.view_size, config.view_size)
    additional = torch.zeros(batch, agents, config.get_additional_input_size())
    positions = torch.tensor(
        [
            [[0.0, 0.0], [1.0, 0.0], [2.0, 2.0]],
            [[3.0, 3.0], [3.0, 4.0], [5.0, 5.0]],
        ]
    )
    goals = torch.tensor(
        [
            [[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]],
            [[4.0, 3.0], [3.0, 5.0], [6.0, 5.0]],
        ]
    )
    mask = torch.ones(batch, agents, dtype=torch.bool)
    edges = build_edge_features(positions, goals)

    q_values = model(views, additional, edges, mask)

    assert q_values.shape == (batch, agents, config.n_actions)
    neighbor_linear = model.neighbor_mlp[0]
    assert neighbor_linear.in_features == config.get_additional_input_size()
    first_cnn = model.cnn[0]
    assert first_cnn.in_channels == config.view_dims
