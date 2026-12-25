import numpy as np
import torch
from torch import nn

from training.neural_networks.architectures.gat import GAT, build_edge_features


class ActionAgent:
    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 0,
        epsilon_min: float = 0,
        decay: float = 0,
    ):
        self.model = model
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.decay = decay
        self.n_actions = 5

    def get_action(self, obs: dict, device="cpu") -> int:

        if np.random.rand() <= self.epsilon:
            return np.random.randint(self.n_actions)

        view = torch.FloatTensor(obs["view"]).unsqueeze(0).to(device)
        additional_input = (
            torch.FloatTensor(obs["additional_input"]).unsqueeze(0).to(device)
        )

        with torch.no_grad():
            q_values = self.model(view, additional_input)

        return torch.argmax(q_values).item()

    def get_actions(
        self,
        obs_dict: dict[dict],
        device="cpu",
        positions: dict[int, tuple[int, int]] | None = None,
        goals: dict[int, tuple[int, int]] | None = None,
    ) -> dict[int, int]:
        actions = {}
        if not obs_dict:
            return actions

        indices = np.fromiter(obs_dict.keys(), dtype=np.int32)
        mask = np.random.rand(len(indices)) > self.epsilon
        network_indices = indices[mask]
        random_indices = indices[~mask]
        random_actions = np.random.randint(self.n_actions, size=len(random_indices))
        for idx, action in zip(random_indices, random_actions, strict=True):
            actions[idx] = int(action)

        if network_indices.size == 0:
            return actions

        if isinstance(self.model, GAT):
            network_actions = self._get_gat_actions(
                obs_dict=obs_dict,
                network_indices=network_indices,
                device=device,
                positions=positions,
                goals=goals,
            )
        else:
            views_tensor = torch.as_tensor(
                np.array(
                    [obs_dict[i]["view"] for i in network_indices], dtype=np.float32
                ),
                device=device,
            )
            additional_input_tensor = torch.as_tensor(
                np.array(
                    [obs_dict[i]["additional_input"] for i in network_indices],
                    dtype=np.float32,
                ),
                device=device,
            )

            with torch.inference_mode():
                q_values = self.model(views_tensor, additional_input_tensor)
                network_actions = q_values.argmax(dim=1).cpu()

        for idx, action in zip(network_indices, network_actions, strict=True):
            actions[idx] = int(action)

        return actions

    def _get_gat_actions(
        self,
        obs_dict,
        network_indices,
        device,
        positions,
        goals,
    ):
        """Run one joint GAT pass so every chosen action sees the same graph."""
        if positions is None:
            raise ValueError("GAT action selection requires agent positions")
        if goals is None:
            raise ValueError("GAT action selection requires agent goals")

        agent_ids = list(obs_dict.keys())
        num_slots = max(agent_ids) + 1
        view_shape = np.asarray(obs_dict[agent_ids[0]]["view"]).shape
        additional_size = np.asarray(obs_dict[agent_ids[0]]["additional_input"]).shape[0]

        views = np.zeros((1, num_slots, *view_shape), dtype=np.float32)
        additional_inputs = np.zeros((1, num_slots, additional_size), dtype=np.float32)
        agent_positions = np.zeros((1, num_slots, 2), dtype=np.float32)
        agent_goals = np.zeros((1, num_slots, 2), dtype=np.float32)
        agent_mask = np.zeros((1, num_slots), dtype=np.bool_)

        # Include every observed robot as a neighbor, even if that robot acts randomly.
        for agent_id, obs in obs_dict.items():
            views[0, agent_id] = obs["view"]
            additional_inputs[0, agent_id] = obs["additional_input"]
            agent_positions[0, agent_id] = positions[agent_id]
            if agent_id in goals:
                agent_goals[0, agent_id] = goals[agent_id]
            agent_mask[0, agent_id] = True

        views_tensor = torch.as_tensor(views, device=device)
        additional_tensor = torch.as_tensor(additional_inputs, device=device)
        positions_tensor = torch.as_tensor(agent_positions, device=device)
        goals_tensor = torch.as_tensor(agent_goals, device=device)
        mask_tensor = torch.as_tensor(agent_mask, device=device)
        edge_features = build_edge_features(positions_tensor, goals_tensor)

        with torch.inference_mode():
            q_values = self.model(
                views_tensor, additional_tensor, edge_features, mask_tensor
            )
            chosen = q_values[0, network_indices].argmax(dim=1).cpu()

        return chosen

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decay)
