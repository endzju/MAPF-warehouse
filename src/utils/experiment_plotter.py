from itertools import product

import torch

from training.neural_networks.architectures.cnn import CNN
from training.neural_networks.architectures.gat import GAT
from training.neural_networks.architectures.mlp import MLP
from training.neural_networks.model_config import ModelConfig
from training.train.plots import plot_delivery_efficiency, plot_delivery_throughput


def add_product(train_params_grid: dict, models_settings: list[dict]):
    keys = train_params_grid.keys()
    values = train_params_grid.values()
    new_settings = [dict(zip(keys, combo)) for combo in product(*values)]
    models_settings.extend(new_settings)


if __name__ == "__main__":
    model_classes = [MLP, CNN, GAT]
    models_settings = []
    eval_robot_list = [n for n in range(10, 101, 5)]
    train_workers = 4
    device = torch.device("cpu")

    base_params = {
        "grid_size": [(20, 20)],
        "step_limit": [1000],
        "task_length": [5],
        "device": [device],
        "model_class": [CNN],
        "hidden_layers": [
            {"cnn_layers": [(3, 16, 1)], "mlp_layers": [256]},
        ],
        "view_size": [11],
        "buffer_length": [500_000],
        "num_robots": [60],
        "target_update_interval": [4],
        "suffix": ["sample1"],
        "batch_size": [4096 * 16],
        "num_batches": [25],
        "num_episodes": [1200],
        "gamma": [0.95],
        "float_goal_vector": [True],
    }
    variations = [
        # {
        #     "model_class": [GAT],
        #     "hidden_layers": [
        #         {
        #             "cnn_layers": [(3, 16, 1)],
        #             "central_mlp": [512],
        #             "neighbor_mlp": [512],
        #             "num_heads": 4,
        #             "attention_size": 512,
        #             "output_mlp": [512],
        #         },
        #         {
        #             "cnn_layers": [(3, 16, 1)],
        #             "central_mlp": [256],
        #             "neighbor_mlp": [256],
        #             "num_heads": 4,
        #             "attention_size": 256,
        #             "output_mlp": [256],
        #         },
        #         {
        #             "cnn_layers": [(3, 16, 1)],
        #             "central_mlp": [256],
        #             "neighbor_mlp": [256],
        #             "num_heads": 4,
        #             "attention_size": 512,
        #             "output_mlp": [256],
        #         },
        #     ],
        #     "step_limit": [4000],
        #     "num_batches": [15],
        #     "gamma": [0.950],
        #     "buffer_length": [8_000],
        #     "suffix": [""],
        #     "batch_size": [1024],
        #     "num_episodes": [1000],
        #     "float_goal_vector": [True],
        #     "num_robots": [60],
        #     "target_update_interval": [4],
        #     "view_size": [9],
        # },
        # {
        #     "model_class": [CNN],
        #     "hidden_layers": [
        #         {"mlp_layers": [512], "cnn_layers": [(3, 16, 1)]},
        #     ],
        #     "step_limit": [4000],
        #     "num_batches": [15, 20, 25],
        #     "gamma": [0.950],
        #     "buffer_length": [500_000],
        #     "suffix": ["best1"],
        #     "batch_size": [4096 * 16],
        #     "num_episodes": [1000],
        #     "float_goal_vector": [True],
        #     "num_robots": [60],
        #     "target_update_interval": [4],
        #     "view_size": [9],
        # },
        {
            "model_class": [GAT],
            "hidden_layers": [
                {
                    "cnn_layers": [(3, 16, 1)],
                    "central_mlp": [256],
                    "neighbor_mlp": [256],
                    "num_heads": 4,
                    "attention_size": 256,
                    "output_mlp": [256],
                },
                {
                    "cnn_layers": [(3, 16, 1)],
                    "central_mlp": [256],
                    "neighbor_mlp": [256],
                    "num_heads": 8,
                    "attention_size": 256,
                    "output_mlp": [256],
                },
                {
                    "cnn_layers": [(3, 16, 1)],
                    "central_mlp": [256],
                    "neighbor_mlp": [256],
                    "num_heads": 16,
                    "attention_size": 256,
                    "output_mlp": [256],
                },
            ],
            "step_limit": [4000],
            "num_batches": [15],
            "gamma": [0.950],
            "buffer_length": [8_000],
            "suffix": [""],
            "batch_size": [1024],
            "num_episodes": [1000],
            "float_goal_vector": [True],
            "num_robots": [60],
            "target_update_interval": [4],
            "view_size": [9],
        },
        # {
        #     "model_class": [GAT],
        #     "hidden_layers": [
        #         {
        #             "cnn_layers": [(3, 16, 1)],
        #             "central_mlp": [256],
        #             "neighbor_mlp": [256],
        #             "num_heads": 4,
        #             "attention_size": 256,
        #             "output_mlp": [256],
        #         },
        #     ],
        #     "step_limit": [4000],
        #     "num_batches": [10, 15, 20, 25, 30],
        #     "gamma": [0.950],
        #     "buffer_length": [8_000],
        #     "suffix": [""],
        #     "batch_size": [1024],
        #     "num_episodes": [1000],
        #     "float_goal_vector": [True],
        #     "num_robots": [60],
        #     "target_update_interval": [4],
        #     "view_size": [9],
        # },
        # {
        #     "model_class": [GAT],
        #     "hidden_layers": [
        #         {
        #             "cnn_layers": [(3, 16, 1)],
        #             "central_mlp": [256],
        #             "neighbor_mlp": [256],
        #             "num_heads": 4,
        #             "attention_size": 256,
        #             "output_mlp": [256],
        #         },
        #     ],
        #     "step_limit": [4000],
        #     "num_batches": [20, 25, 30, 35],
        #     "gamma": [0.950],
        #     "buffer_length": [8_000],
        #     "suffix": [""],
        #     "batch_size": [512],
        #     "num_episodes": [1000],
        #     "float_goal_vector": [True],
        #     "num_robots": [60],
        #     "target_update_interval": [4],
        #     "view_size": [9],
        # },
        # {
        #     "model_class": [GAT],
        #     "hidden_layers": [
        #         {
        #             "cnn_layers": [(3, 16, 1)],
        #             "central_mlp": [256],
        #             "neighbor_mlp": [256],
        #             "num_heads": 4,
        #             "attention_size": 256,
        #             "output_mlp": [256],
        #         },
        #     ],
        #     "step_limit": [4000],
        #     "num_batches": [15],
        #     "gamma": [0.950],
        #     "buffer_length": [8_000],
        #     "suffix": [""],
        #     "batch_size": [1024],
        #     "num_episodes": [1000],
        #     "float_goal_vector": [False, True],
        #     "num_robots": [60],
        #     "target_update_interval": [4],
        #     "view_size": [9],
        # },
        # {
        #     "model_class": [GAT],
        #     "hidden_layers": [
        #         {
        #             "cnn_layers": [(3, 16, 1)],
        #             "central_mlp": [256],
        #             "neighbor_mlp": [256],
        #             "num_heads": 4,
        #             "attention_size": 256,
        #             "output_mlp": [256],
        #         },
        #     ],
        #     "step_limit": [4000],
        #     "num_batches": [15],
        #     "gamma": [0.950],
        #     "buffer_length": [8_000],
        #     "suffix": [""],
        #     "batch_size": [1024],
        #     "num_episodes": [1000],
        #     "float_goal_vector": [True],
        #     "num_robots": [60],
        #     "target_update_interval": [4, 8, 12, 16, 20],
        #     "view_size": [9],
        # },
        {
            "model_class": [GAT],
            "hidden_layers": [
                {
                    "cnn_layers": [(3, 16, 1)],
                    "central_mlp": [256],
                    "neighbor_mlp": [256],
                    "num_heads": 4,
                    "attention_size": 256,
                    "output_mlp": [256],
                },
            ],
            "step_limit": [4000],
            "num_batches": [15],
            "gamma": [0.950],
            "buffer_length": [2000, 4000, 8000, 16000],
            "suffix": [""],
            "batch_size": [1024],
            "num_episodes": [1000],
            "float_goal_vector": [True],
            "num_robots": [60],
            "target_update_interval": [4],
            "view_size": [9],
        },
        # {
        #     "model_class": [GAT],
        #     "hidden_layers": [
        #         {
        #             "cnn_layers": [(3, 16, 1)],
        #             "central_mlp": [256],
        #             "neighbor_mlp": [256],
        #             "num_heads": 4,
        #             "attention_size": 256,
        #             "output_mlp": [256],
        #         },
        #     ],
        #     "step_limit": [4000],
        #     "num_batches": [15],
        #     "gamma": [0.950],
        #     "buffer_length": [8_000],
        #     "suffix": [""],
        #     "batch_size": [1024],
        #     "num_episodes": [1000],
        #     "float_goal_vector": [True],
        #     "num_robots": [60],
        #     "target_update_interval": [4],
        #     "view_size": [7, 9, 11],
        # },
    ]

    for var in variations:
        grid = base_params.copy()
        grid.update(var)
        add_product(grid, models_settings)

    model_configs = []
    for model_setting in models_settings:
        model_configs.append(ModelConfig(**model_setting))

    x_ticks = [n for n in range(10, 101, 5)]

    plot_delivery_efficiency(model_configs=model_configs, x_ticks=x_ticks)
    plot_delivery_throughput(model_configs=model_configs, x_ticks=x_ticks)
