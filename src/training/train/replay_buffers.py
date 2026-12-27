from abc import ABC, abstractmethod

import numpy as np
import torch

from training.neural_networks.architectures.gat import build_edge_features
from training.train.device_memory import (
    available_ram_bytes,
    format_gb,
    gat_replay_buffer_bytes,
)


class ReplayBuffer(ABC):
    @abstractmethod
    def get_tensors(self):
        pass

    @abstractmethod
    def push(self):
        pass


class EfficientReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, view_shape, additional_input_shape):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0

        self.views = np.zeros((capacity, *view_shape), dtype=np.float32)
        self.next_views = np.zeros((capacity, *view_shape), dtype=np.float32)
        self.additional_inputs = np.zeros(
            (capacity, *additional_input_shape), dtype=np.float32
        )
        self.next_additional_inputs = np.zeros(
            (capacity, *additional_input_shape), dtype=np.float32
        )

        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def push(self, state, action, reward, next_state, done):
        idx = self.ptr
        self.views[idx] = state["view"]
        self.next_views[idx] = next_state["view"]
        self.additional_inputs[idx] = state["additional_input"]
        self.next_additional_inputs[idx] = next_state["additional_input"]
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            self.views[idxs],
            self.additional_inputs[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_views[idxs],
            self.next_additional_inputs[idxs],
            self.dones[idxs],
        )

    def get_tensors(self, device, batch_size):
        batch = self.sample(batch_size)
        (
            views_np,
            additional_inputs_np,
            actions_np,
            rewards_np,
            next_views_np,
            next_additional_inputs_np,
            dones_np,
        ) = batch

        views = torch.from_numpy(views_np).to(device, non_blocking=True)
        additional_inputs = torch.from_numpy(additional_inputs_np).to(
            device, non_blocking=True
        )
        actions = (
            torch.from_numpy(actions_np).to(device, non_blocking=True).unsqueeze(1)
        )
        rewards = torch.from_numpy(rewards_np).to(device, non_blocking=True)
        next_views = torch.from_numpy(next_views_np).to(device, non_blocking=True)
        next_additional_inputs = torch.from_numpy(next_additional_inputs_np).to(
            device, non_blocking=True
        )
        dones = torch.from_numpy(dones_np).to(device, non_blocking=True)

        return (
            actions,
            rewards,
            dones,
            (views, additional_inputs),
            (next_views, next_additional_inputs),
        )

    def __len__(self):
        return self.size


class GATReplayBuffer(ReplayBuffer):
    def __init__(
        self,
        capacity: int,
        num_agents: int,
        view_shape: tuple,
        additional_input_shape: tuple,
    ):
        self.capacity = capacity
        self.num_agents = num_agents

        self.ptr = 0
        self.size = 0

        additional_input_size = (
            additional_input_shape[0]
            if additional_input_shape
            else 0
        )
        needed = gat_replay_buffer_bytes(
            capacity, num_agents, view_shape, additional_input_size
        )
        available = available_ram_bytes()
        if available is not None and needed > int(available * 0.45):
            raise ValueError(
                "GAT replay buffer needs about "
                f"{format_gb(needed)} RAM for {num_agents} robots and "
                f"buffer length {capacity}. Reduce Buffer length or Max number of robots."
            )

        # Obserwacje wszystkich agentów
        self.views = np.zeros(
            (capacity, num_agents, *view_shape),
            dtype=np.float32,
        )
        self.next_views = np.zeros_like(self.views)

        # Dodatkowe informacje, np. wektory celu
        self.additional_inputs = np.zeros(
            (capacity, num_agents, *additional_input_shape),
            dtype=np.float32,
        )
        self.next_additional_inputs = np.zeros_like(self.additional_inputs)

        # Pozycje agentów (x, y)
        self.positions = np.zeros(
            (capacity, num_agents, 2),
            dtype=np.float32,
        )
        self.next_positions = np.zeros_like(self.positions)

        # Cele agentów (x, y)
        self.goals = np.zeros(
            (capacity, num_agents, 2),
            dtype=np.float32,
        )
        self.next_goals = np.zeros_like(self.goals)

        # Akcje, nagrody i zakończenie dla każdego agenta
        self.actions = np.zeros(
            (capacity, num_agents),
            dtype=np.int64,
        )
        self.rewards = np.zeros(
            (capacity, num_agents),
            dtype=np.float32,
        )
        self.dones = np.zeros(
            (capacity, num_agents),
            dtype=np.float32,
        )
        self.active = np.zeros(
            (capacity, num_agents),
            dtype=np.bool_,
        )
        self.next_active = np.zeros_like(self.active)

    def push(
        self,
        state,
        actions,
        rewards,
        next_state,
        dones,
    ):
        idx = self.ptr

        self.views[idx] = state["views"]
        self.additional_inputs[idx] = state["additional_inputs"]
        self.positions[idx] = state["positions"]
        self.goals[idx] = state["goals"]
        self.active[idx] = state["active"]

        self.next_views[idx] = next_state["views"]
        self.next_additional_inputs[idx] = next_state["additional_inputs"]
        self.next_positions[idx] = next_state["positions"]
        self.next_goals[idx] = next_state["goals"]
        self.next_active[idx] = next_state["active"]

        self.actions[idx] = actions
        self.rewards[idx] = rewards
        self.dones[idx] = dones

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idxs = np.random.randint(0, self.size, size=batch_size)

        return (
            self.actions[idxs],
            self.rewards[idxs],
            self.dones[idxs],
            ################
            self.views[idxs],
            self.additional_inputs[idxs],
            self.positions[idxs],
            self.goals[idxs],
            self.active[idxs],
            ################
            self.next_views[idxs],
            self.next_additional_inputs[idxs],
            self.next_positions[idxs],
            self.next_goals[idxs],
            self.next_active[idxs],
        )

    def get_tensors(self, device, batch_size):
        batch = self.sample(batch_size)
        (
            actions_np,
            rewards_np,
            dones_np,
            ################
            views_np,
            additional_inputs_np,
            positions_np,
            goals_np,
            active_np,
            ################
            next_views_np,
            next_additional_inputs_np,
            next_positions_np,
            next_goals_np,
            next_active_np,
        ) = batch

        # Keep the agent axis: current and next Q-values must stay aligned by id.
        actions = (
            torch.from_numpy(actions_np).to(device, non_blocking=True).unsqueeze(-1)
        )
        rewards = torch.from_numpy(rewards_np).to(device, non_blocking=True)
        dones = torch.from_numpy(dones_np).to(device, non_blocking=True)

        active = torch.from_numpy(active_np).to(device, non_blocking=True).bool()
        views = torch.from_numpy(views_np).to(device, non_blocking=True)
        additional_inputs = torch.from_numpy(additional_inputs_np).to(
            device, non_blocking=True
        )
        positions = torch.from_numpy(positions_np).to(device, non_blocking=True)
        goals = torch.from_numpy(goals_np).to(device, non_blocking=True)
        edge_features = build_edge_features(positions, goals)

        next_active = (
            torch.from_numpy(next_active_np).to(device, non_blocking=True).bool()
        )
        next_views = torch.from_numpy(next_views_np).to(device, non_blocking=True)
        next_additional_inputs = torch.from_numpy(next_additional_inputs_np).to(
            device, non_blocking=True
        )
        next_positions = torch.from_numpy(next_positions_np).to(
            device, non_blocking=True
        )
        next_goals = torch.from_numpy(next_goals_np).to(device, non_blocking=True)
        next_edge_features = build_edge_features(next_positions, next_goals)

        return (
            actions,
            rewards,
            dones,
            (views, additional_inputs, edge_features, active),
            (next_views, next_additional_inputs, next_edge_features, next_active),
        )

    def __len__(self):
        return self.size
