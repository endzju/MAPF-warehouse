import inspect
import re
from pathlib import Path

import numpy as np
import torch

from simulation.config_manager import config_manager
from training.agents.action_agent import ActionAgent
from training.neural_networks.architectures.cnn import CNN
from training.neural_networks.architectures.mlp import MLP
from training.neural_networks.model_config import ModelConfig
from utils.enums import Action

MODELS_DIR = Path(inspect.getfile(ModelConfig)).parent / "models"

# Network output order: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT, 4=WAIT
ACTIONS = (Action.UP, Action.RIGHT, Action.DOWN, Action.LEFT, Action.WAIT)


class DecisionManager:
    def __init__(
        self,
        network_folder: str | None = None,
        network_file: str | None = None,
        training_grid_size: tuple[int, int] | None = None,
    ):
        self._network_folder = network_folder or config_manager.neural_network_folder
        self._network_file = network_file or config_manager.neural_network_file
        self._training_grid_size = (
            training_grid_size or config_manager.training_grid_size
        )
        self._device = torch.device("cpu")

        model_path = MODELS_DIR / self._network_folder / self._network_file
        if not model_path.exists():
            raise FileNotFoundError(f"Model file doesn't exist: {model_path}")
        state_dict = torch.load(
            model_path, map_location=self._device, weights_only=True
        )

        self._model_config = self._get_model_config(state_dict)
        self._model = self._model_config.build_model()
        self._model.load_state_dict(state_dict)
        self._model.eval()
        self._action_agent = ActionAgent(self._model)

    @property
    def model_config(self) -> ModelConfig:
        return self._model_config

    @property
    def model_name(self) -> str:
        return f"{self._network_folder}/{self._network_file}"

    @staticmethod
    def _parse_hidden_layers(folder: str) -> dict[str, list]:
        hidden_layers = {}
        for part in re.split(r"(?=MLP|CNN|GNN)", folder):
            if not part:
                continue
            name, *layers = part.strip("_").split("_")
            if name == "MLP":
                hidden_layers["mlp_layers"] = [int(layer) for layer in layers]
            elif name == "CNN":
                hidden_layers["cnn_layers"] = [
                    tuple(
                        int(x)
                        for x in re.fullmatch(r"k(\d+)c(\d+)p(\d+)", layer).groups()
                    )
                    for layer in layers
                ]
            elif name == "GNN":
                raise NotImplementedError("GNN not implemented yet")
            else:
                raise ValueError(f"Unknown network part {part!r} in {folder!r}")
        return hidden_layers

    @staticmethod
    def _int_param(name: str, prefix: str, default: int | None = None) -> int:
        match = re.search(rf"(?:^|_){prefix}(\d+)(?=_|$)", name)
        if match is None:
            if default is None:
                raise ValueError(f"Parameter {prefix!r} not found in {name!r}")
            return default
        return int(match.group(1))

    @staticmethod
    def _tuple_param(name: str, prefix: str) -> tuple[int, ...]:
        match = re.search(rf"{prefix}\(([^)]*)\)", name)
        if match is None:
            return ()
        return tuple(int(x) for x in match.group(1).split(",") if x.strip())

    @staticmethod
    def _infer_view_dims(
        state_dict: dict[str, torch.Tensor], view_size: int, additional_size: int
    ) -> int:
        first_weight = next(t for k, t in state_dict.items() if k.endswith("weight"))
        if first_weight.dim() == 4:
            return first_weight.shape[1]
        return (first_weight.shape[1] - additional_size) // (view_size * view_size)

    def _get_model_config(self, state_dict: dict[str, torch.Tensor]) -> ModelConfig:
        hidden_layers = self._parse_hidden_layers(self._network_folder)
        model_class = CNN if "cnn_layers" in hidden_layers else MLP
        name = Path(self._network_file).stem
        float_pos = re.search(r"floatpos(XY|X|Y)(?=_|$)", name)
        float_pos_axes = float_pos.group(1) if float_pos else ""

        model_setting = {
            "device": self._device,
            "grid_size": self._training_grid_size,
            "model_class": model_class,
            "hidden_layers": hidden_layers,
            "view_size": self._int_param(name, "v"),
            "num_robots": self._int_param(name, "r"),
            "target_update_interval": self._int_param(name, "u"),
            "buffer_length": self._int_param(name, "l"),
            "batch_size": self._int_param(name, "s"),
            "num_batches": self._int_param(name, "b"),
            "gamma": self._int_param(name, "g") / 1000,
            "step_limit": self._int_param(name, "t"),
            "epsilon_decay": self._int_param(name, "d", 995) / 1000,
            "float_goal_vector": "int_goal" not in name,
            "modulo_reward_x": self._tuple_param(name, "modX"),
            "modulo_reward_y": self._tuple_param(name, "modY"),
            "x_position_float": "X" in float_pos_axes,
            "y_position_float": "Y" in float_pos_axes,
        }
        model_config = ModelConfig(**model_setting)
        model_config.view_dims = self._infer_view_dims(
            state_dict, model_config.view_size, model_config.get_additional_input_size()
        )
        reconstructed = model_config.get_params_string()
        if name != reconstructed and name.startswith(f"{reconstructed}_"):
            model_config.suffix = name[len(reconstructed) + 1 :]
        return model_config

    @staticmethod
    def int_to_action(number: int) -> Action:
        if not 0 <= number < len(ACTIONS):
            raise ValueError(f"Invalid action number: {number}")
        return ACTIONS[number]

    def get_actions(
        self, observations: dict[int, dict[str, np.ndarray]]
    ) -> dict[int, Action]:
        """Observations and returned actions are keyed by robot id."""
        if not observations:
            return {}
        previous_threads = torch.get_num_threads()
        # Small batched views run faster, and with less CPU, on one thread.
        torch.set_num_threads(1)
        try:
            actions = self._action_agent.get_actions(observations, self._device)
        finally:
            torch.set_num_threads(previous_threads)
        return {
            int(robot_id): self.int_to_action(number)
            for robot_id, number in actions.items()
        }
