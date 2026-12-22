import numpy as np


class EfficientReplayBuffer:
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

    def __len__(self):
        return self.size


class GATReplayBuffer:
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
        self.active[idx] = state["active"]

        self.next_views[idx] = next_state["views"]
        self.next_additional_inputs[idx] = next_state["additional_inputs"]
        self.next_positions[idx] = next_state["positions"]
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
            self.active[idxs],
            ################
            self.next_views[idxs],
            self.next_additional_inputs[idxs],
            self.next_positions[idxs],
            self.next_active[idxs],
        )

    def __len__(self):
        return self.size
