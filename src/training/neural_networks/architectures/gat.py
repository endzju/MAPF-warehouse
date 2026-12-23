import torch
from torch import nn

from training.neural_networks.architectures.base_model import BaseModel

# Edge features stored per ordered agent pair: dx, dy, Euclidean distance.
EDGE_FEATURE_SIZE = 3


def build_edge_features(positions: torch.Tensor) -> torch.Tensor:
    """
    Build pairwise relative geometry for a batch of agent graphs.

    positions: [B, A, 2]
    returns:   [B, A, A, 3] with (dx, dy, distance) from agent i to agent j
    """
    relative = positions.unsqueeze(2) - positions.unsqueeze(1)
    dx = relative[..., 0]
    dy = relative[..., 1]
    distance = torch.sqrt(dx * dx + dy * dy)
    return torch.stack([dx, dy, distance], dim=-1)


class GraphAttentionHead(nn.Module):
    def __init__(self, central_size, neighbor_size, hidden_size):
        super().__init__()

        self.query = nn.Linear(central_size, hidden_size, bias=False)
        self.key = nn.Linear(neighbor_size, hidden_size, bias=False)
        self.value = nn.Linear(neighbor_size, hidden_size, bias=False)
        # Relative pose should change how strongly one robot attends to another.
        self.edge_score = nn.Linear(EDGE_FEATURE_SIZE, 1, bias=False)

        self.attention_src = nn.Parameter(torch.empty(hidden_size))
        self.attention_dst = nn.Parameter(torch.empty(hidden_size))

        nn.init.xavier_uniform_(self.attention_src.unsqueeze(0))
        nn.init.xavier_uniform_(self.attention_dst.unsqueeze(0))

        self.activation = nn.LeakyReLU(0.2)

    def forward(self, central, neighbors, edge_features, agent_mask=None):
        """
        central:       [B, A, Dc]
        neighbors:     [B, A, Dn]
        edge_features: [B, A, A, 3]
        agent_mask:    [B, A] True for agents that belong to the graph

        returns:       [B, A, H]
        """

        query = self.query(central)  # [B, A, H]
        key = self.key(neighbors)  # [B, A, H]
        value = self.value(neighbors)  # [B, A, H]

        # Attention scores between every pair of agents
        score_src = (query * self.attention_src).sum(dim=-1).unsqueeze(-1)  # [B, A, 1]
        score_dst = (key * self.attention_dst).sum(dim=-1).unsqueeze(-2)  # [B, 1, A]
        scores = self.activation(score_src + score_dst)
        scores = scores + self.edge_score(edge_features).squeeze(-1)

        if agent_mask is not None:
            # Inactive slots stay in the [B, A] axis, but must not send messages.
            # Self-attention is kept so a fully padded row still has a valid softmax.
            key_mask = agent_mask.unsqueeze(1)  # [B, 1, A]
            self_mask = torch.eye(
                agent_mask.size(-1), device=agent_mask.device, dtype=torch.bool
            )
            valid_keys = key_mask | self_mask
            scores = scores.masked_fill(
                ~valid_keys, torch.finfo(scores.dtype).min
            )

        attention = torch.softmax(scores, dim=-1)

        # Weighted aggregation of all agents
        output = torch.matmul(attention, value)  # [B, A, H]
        if agent_mask is not None:
            output = output * agent_mask.unsqueeze(-1)
        return output


class GAT(BaseModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        config = self.hidden_layers

        # Input size for every agent
        input_size = self.view_input_size + self.additional_input_size

        # Central agent MLP
        self.central_mlp = self._build_mlp(
            input_size,
            config["central_mlp"],
        )

        central_size = config["central_mlp"][-1]

        # Neighbor agent MLP
        self.neighbor_mlp = self._build_mlp(
            input_size,
            config["neighbor_mlp"],
        )

        neighbor_size = config["neighbor_mlp"][-1]

        # Multi-head graph attention
        self.heads = nn.ModuleList(
            [
                GraphAttentionHead(
                    central_size=central_size,
                    neighbor_size=neighbor_size,
                    hidden_size=config["attention_size"],
                )
                for _ in range(config.get("num_heads", 4))
            ]
        )

        gat_size = config.get("num_heads", 4) * config["attention_size"]

        # Final output MLP
        self.output_mlp = self._build_mlp(
            central_size + gat_size,
            config["output_mlp"],
            output_size=self.output_size,
        )

    @staticmethod
    def _build_mlp(input_size, hidden_sizes, output_size=None):
        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.extend(
                [
                    nn.Linear(prev_size, hidden_size),
                    nn.ReLU(),
                ]
            )
            prev_size = hidden_size

        if output_size is not None:
            layers.append(nn.Linear(prev_size, output_size))

        return nn.Sequential(*layers)

    def forward(
        self,
        views_tensor: torch.Tensor,
        additional_input_tensor: torch.Tensor,
        edge_features: torch.Tensor | None = None,
        agent_mask: torch.Tensor | None = None,
    ):
        """
        Joint multi-agent forward used by training and action selection.

        views:             [B, A, C, H, W]
        additional_input:  [B, A, F]
        edge_features:     [B, A, A, 3]
        agent_mask:        [B, A] optional; inactive agents are ignored by attention

        returns:           [B, A, output_size]
        """

        # Flatten spatial dimensions
        views_flat = views_tensor.flatten(start_dim=2)

        # Combine view and additional information
        agent_input = torch.cat(
            [views_flat, additional_input_tensor],
            dim=-1,
        )

        if edge_features is None:
            batch_size, num_agents = views_tensor.shape[:2]
            edge_features = views_tensor.new_zeros(
                batch_size, num_agents, num_agents, EDGE_FEATURE_SIZE
            )

        # Extract features for all agents simultaneously
        central_features = self.central_mlp(agent_input)
        neighbor_features = self.neighbor_mlp(agent_input)

        # Independent attention heads over the same agent graph
        attention_outputs = [
            head(central_features, neighbor_features, edge_features, agent_mask)
            for head in self.heads
        ]

        # Concatenate attention heads
        graph_features = torch.cat(
            attention_outputs,
            dim=-1,
        )

        # Preserve central agent representation
        combined = torch.cat(
            [central_features, graph_features],
            dim=-1,
        )

        # Calculate Q-values for every agent
        q_values = self.output_mlp(combined)
        if agent_mask is not None:
            q_values = q_values * agent_mask.unsqueeze(-1)
        return q_values

    @property
    def model_name(self):
        config = self.hidden_layers

        return (
            f"GAT_"
            f"C{'_'.join(map(str, config['central_mlp']))}_"
            f"N{'_'.join(map(str, config['neighbor_mlp']))}_"
            f"H{config.get('num_heads', 4)}x{config['attention_size']}_"
            f"O{'_'.join(map(str, config['output_mlp']))}"
        )
