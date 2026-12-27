import pytest

from training.train.device_memory import (
    ensure_training_memory_fits,
    gat_batch_vram_bytes,
    gat_replay_buffer_bytes,
    release_cuda_memory,
)
from training.train.replay_buffers import GATReplayBuffer


def test_release_cuda_memory_is_safe_without_a_live_training_job():
    release_cuda_memory()


def test_gat_replay_buffer_bytes_grow_with_robots_and_capacity():
    small = gat_replay_buffer_bytes(32, 2, (4, 7, 7), 2)
    large = gat_replay_buffer_bytes(500_000, 60, (4, 7, 7), 2)
    assert small > 0
    assert large > small * 1000
    assert large > 20 * 1024**3


def test_default_gat_batch_needs_more_vram_than_a_laptop_gpu():
    needed = gat_batch_vram_bytes(16384, 60, (4, 7, 7))
    safe = gat_batch_vram_bytes(256, 60, (4, 7, 7))
    assert needed > 6 * 1024**3
    assert safe < needed


def test_ensure_training_memory_fits_rejects_default_gat_settings():
    with pytest.raises(ValueError, match="GAT"):
        ensure_training_memory_fits(
            {
                "model_kind": "gnn",
                "max_robots": 60,
                "buffer_length": 500_000,
                "batch_size": 16384,
                "hidden_layers": {
                    "cnn_layers": [(3, 16, 1)],
                    "num_heads": 4,
                },
            }
        )


def test_ensure_training_memory_fits_allows_mlp_defaults():
    ensure_training_memory_fits(
        {
            "model_kind": "mlp",
            "max_robots": 60,
            "buffer_length": 500_000,
            "batch_size": 16384,
        }
    )


def test_gat_replay_buffer_rejects_a_huge_allocation():
    with pytest.raises(ValueError, match="GAT replay buffer"):
        GATReplayBuffer(
            capacity=500_000,
            num_agents=60,
            view_shape=(4, 7, 7),
            additional_input_shape=(2,),
        )
