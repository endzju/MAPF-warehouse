import time
from pathlib import Path

import torch

from training.agents.action_agent import ActionAgent
from training.core.MultiRobotGridEnv import MultiRobotGridEnv
from training.neural_networks.architectures.cnn import CNN
from training.neural_networks.architectures.mlp import MLP
from training.neural_networks.model_config import ModelConfig
from utils.enums import TrainTaskType

_ = [CNN, MLP]


def get_hidden_layers(model_name):
    hidden_layers = {}
    mlp_name = model_name[model_name.index("MLP_") :]
    mlp_layers = mlp_name.removeprefix("MLP_").split("_")
    mlp_layers = [int(layer) for layer in mlp_layers]
    hidden_layers["mlp_layers"] = mlp_layers
    return hidden_layers


def main(
    model: Path,
    env: MultiRobotGridEnv,
    render=True,
):
    observations, _info = env.reset()
    if render:
        env.render()
    terminated = False
    truncated = False
    while not (terminated or truncated):
        quit_requested, pause_pressed = False, False
        if render:
            quit_requested, pause_pressed = env.handle_events()
        if quit_requested:
            break
        if pause_pressed:
            env.paused = not env.paused
        if env.paused and render:
            env.render(paused=True)
            time.sleep(0.1)
            continue
        # 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT, 4=WAIT
        model.cpu().eval()
        dqn_agent = ActionAgent(model, epsilon=0, epsilon_min=0, decay=0)
        actions = {
            agent_id: dqn_agent.get_action(obs, device="cpu")
            for agent_id, obs in observations.items()
        }
        observations, _rewards, terminated, truncated, _info = env.step(actions)
        if render:
            env.render_move(move_time=0.1, fps=30)
            # time.sleep(0.07)
    if render:
        time.sleep(0.2)
    return env.avg_manhattan_distance, env.avg_delivery_time


if __name__ == "__main__":
    models_path = Path(__file__).resolve().parent / "neural_networks" / "models"

    # CONFIG

    config1 = {
        "model_class": [CNN],
        "hidden_layers": [
            {"mlp_layers": [512], "cnn_layers": [(3, 16, 1)]},
        ],
        "step_limit": [4000],
        "num_batches": [25],
        "gamma": [0.950],
        "buffer_length": [500_000],
        "suffix": ["search1"],
        "batch_size": [4096 * 16],
        "num_episodes": [1000],
        "float_goal_vector": [True],
        "num_robots": [60],
        "target_update_interval": [4],
        "view_size": [11],
    }

    def_conf = {
        "grid_size": (20, 20),
        "device": torch.device("cpu"),
    }

    config = {k: v[0] if isinstance(v, list) else v for k, v in config1.items()}

    model_config = ModelConfig(**(def_conf | config))
    model = model_config.load_model().to("cpu")

    model_config.num_robots = 60

    manhattan_delivery_times = []
    delivery_times = []
    action_times = {
        TrainTaskType.ENTER: 1,
        TrainTaskType.PICKUP: 1,
        TrainTaskType.LEAVE: 1,
        TrainTaskType.MOVE: 1,
    }
    env = MultiRobotGridEnv(
        **model_config.get_env_params(),
        action_times=action_times,
    )
    env.num_tasks = 10000
    env.step_limit = 50000
    # try:
    avg_manhattan_delivery_time, avg_delivery_time = main(
        model=model,
        env=env,
        render=True,
    )
    print()

    # except KeyboardInterrupt:
    #     print("Przerwano program")

    # except Exception as e:
    #     print(e)
