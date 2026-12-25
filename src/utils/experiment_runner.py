from itertools import product

import torch

from training.neural_networks.architectures.cnn import CNN
from training.neural_networks.architectures.gat import GAT
from training.neural_networks.architectures.mlp import MLP
from training.neural_networks.model_config import ModelConfig
from training.train.evaluate import run_evaluation
from training.train.train import run_training

_ = [MLP, CNN, GAT]


def add_product(train_params_grid: dict, models_settings: list[dict]):
    keys = train_params_grid.keys()
    values = train_params_grid.values()
    new_settings = [dict(zip(keys, combo)) for combo in product(*values)]
    models_settings.extend(new_settings)


def run_experiments(force_train: bool = True, eval: bool = True):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # CONFIG
    models_settings = []
    eval_robot_list = [n for n in range(10, 101, 5)]
    train_workers = 1
    eval_workers = 4

    base_params = {
        "grid_size": [(20, 20)],
        "step_limit": [4000],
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
        "num_episodes": [1000],
        "gamma": [0.95],
        "float_goal_vector": [True],
    }
    # v9_r60_u30_l500000_s65536_b30_g0950_t4000_d0995_search1 -> 55.6 tasks / 100 ticks, very good with large number of robots

    variations = [
        {
            "view_dims": [4],
            "grid_size": [(20, 20)],
            "step_limit": [4000],
            "model_class": [GAT],
            "hidden_layers": [
                {
                    "central_mlp": [512],
                    "neighbor_mlp": [512],
                    "num_heads": 4,
                    "attention_size": 512,
                    "output_mlp": [512],
                },
            ],
            "view_size": [9],
            "buffer_length": [4000],
            "num_robots": [60],
            "target_update_interval": [5],
            "suffix": [""],
            "batch_size": [1024],
            "num_batches": [15],
            "float_goal_vector": [True],
        },
        {
            "view_dims": [4],
            "grid_size": [(20, 20)],
            "step_limit": [4000],
            "model_class": [GAT],
            "hidden_layers": [
                {
                    "central_mlp": [256],
                    "neighbor_mlp": [256],
                    "num_heads": 4,
                    "attention_size": 256,
                    "output_mlp": [256],
                },
            ],
            "view_size": [9],
            "buffer_length": [4000],
            "num_robots": [60],
            "target_update_interval": [2, 4, 6, 8, 10],
            "suffix": [""],
            "batch_size": [1024],
            "num_batches": [15],
            "float_goal_vector": [True],
        },
        {
            "view_dims": [4],
            "grid_size": [(20, 20)],
            "step_limit": [4000],
            "model_class": [GAT],
            "hidden_layers": [
                {
                    "central_mlp": [256],
                    "neighbor_mlp": [256],
                    "num_heads": 4,
                    "attention_size": 256,
                    "output_mlp": [256],
                },
            ],
            "view_size": [9],
            "buffer_length": [4000],
            "num_robots": [60],
            "target_update_interval": [5],
            "suffix": [""],
            "batch_size": [1024],
            "num_batches": [5, 10, 15, 20, 25],
            "float_goal_vector": [True],
        },
        {
            "view_dims": [4],
            "grid_size": [(20, 20)],
            "step_limit": [4000],
            "model_class": [GAT],
            "hidden_layers": [
                {
                    "central_mlp": [256],
                    "neighbor_mlp": [256],
                    "num_heads": 4,
                    "attention_size": 256,
                    "output_mlp": [256],
                },
            ],
            "view_size": [9],
            "buffer_length": [4000],
            "num_robots": [60],
            "target_update_interval": [5],
            "suffix": [""],
            "batch_size": [2048],
            "num_batches": [5, 10, 15],
            "float_goal_vector": [True],
        },
        {
            "view_dims": [4],
            "grid_size": [(20, 20)],
            "step_limit": [4000],
            "model_class": [GAT],
            "hidden_layers": [
                {
                    "central_mlp": [256],
                    "neighbor_mlp": [256],
                    "num_heads": 4,
                    "attention_size": 256,
                    "output_mlp": [256],
                },
            ],
            "view_size": [9],
            "buffer_length": [4000],
            "num_robots": [60],
            "target_update_interval": [5],
            "suffix": [""],
            "batch_size": [1024],
            "num_batches": [15],
            "float_goal_vector": [True, False],
        },
        {
            "view_dims": [4],
            "grid_size": [(20, 20)],
            "step_limit": [4000],
            "model_class": [GAT],
            "hidden_layers": [
                {
                    "central_mlp": [1024],
                    "neighbor_mlp": [1024],
                    "num_heads": 4,
                    "attention_size": 1024,
                    "output_mlp": [1024],
                },
            ],
            "view_size": [9],
            "buffer_length": [4000],
            "num_robots": [60],
            "target_update_interval": [5],
            "suffix": [""],
            "batch_size": [1024],
            "num_batches": [15],
            "float_goal_vector": [True],
        },
    ]

    # MLP 512 -
    # batch_size 4096 * 8
    # best num batches ~ 10
    # best gamma ~ 0.950
    # best buffor length ~ 500_000
    # best step limit >= 3000
    #

    # best CNN params:
    # "cnn_layers": [(3, 16, 1)]        retrain with higher batch size
    # "mlp_layers": [256]
    # "target_update_interval": ~ 2 - 6    ?
    # "num_robots": 60
    # best buffor length ~ 500_000      retrain with higher batch size
    # batch_size = 4096 * 16

    # best GNN params
    #
    # central_mlp:          >=128
    # neighbor_mlp:         >=128
    # num_heads:            low with simple network
    # attention_size:       >=128
    # output_mlp:           >=128
    # buffer_length:        >= 8000
    # target_update_interval:   very low <= 5 and very high >= 40 are good.
    #                           however low look more promising (more stable)
    # view_size             better results with higher value, we train on v9
    # batch_size            higher = better ~ >=1024
    # num_batches           ~15 lower num, higher size.

    # best models:
    # CNN_k3c16p1MLP_512 v9_r60_u30_l500000_s16384_b20_g0950_t4000_d0995_search1 -> 54.5 tasks / 100 ticks, very good with large number of robots
    # v9_r60_u30_l500000_s65536_b30_g0950_t4000_d0995_search1 -> 55.6 tasks / 100 ticks, very good with large number of robots

    for var in variations:
        grid = base_params.copy()
        grid.update(var)
        add_product(grid, models_settings)

    # End of config

    model_configs = []
    for model_setting in models_settings:
        model_configs.append(ModelConfig(**model_setting))

    # TRAINING
    run_training(
        model_configs=model_configs,
        force_train=force_train,
        num_processes=train_workers,
    )

    # EVALUATION
    if eval:
        run_evaluation(
            model_configs=model_configs,
            eval_robot_list=eval_robot_list,
            num_simulations=50,
            num_processes=eval_workers,
        )


if __name__ == "__main__":
    print("Running experiments...")
    run_experiments(force_train=False, eval=True)
    # try:
    #     run_experiments(train=False, eval=False)
    # except KeyboardInterrupt:
    #     print("Stopped experiments")
    # except Exception as e:
    #     print(e)
    # else:
    #     print("Experiments completed.")
