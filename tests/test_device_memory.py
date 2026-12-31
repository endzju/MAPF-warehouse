from training.train.device_memory import (
    efficient_replay_buffer_bytes,
    estimate_training_memory,
    gat_batch_vram_bytes,
    gat_replay_buffer_bytes,
    release_cuda_memory,
    training_memory_warning,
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


def test_efficient_replay_buffer_bytes_grow_with_capacity():
    small = efficient_replay_buffer_bytes(32, (4, 7, 7), 2)
    large = efficient_replay_buffer_bytes(500_000, (4, 7, 7), 2)
    assert small > 0
    assert large > small * 1000


def test_default_gat_batch_needs_more_vram_than_a_laptop_gpu():
    needed = gat_batch_vram_bytes(16384, 60, (4, 7, 7))
    safe = gat_batch_vram_bytes(256, 60, (4, 7, 7))
    assert needed > 6 * 1024**3
    assert safe < needed


def test_training_memory_warning_reports_ram_and_vram_without_blocking():
    ram_bytes, vram_bytes = estimate_training_memory(
        model_kind="gnn",
        num_agents=60,
        buffer_length=128_000,
        batch_size=1024,
        view_size=9,
        hidden_layers={"cnn_layers": [(3, 16, 1)], "num_heads": 4},
    )
    warning = training_memory_warning(
        model_kind="gnn",
        num_agents=60,
        buffer_length=128_000,
        batch_size=1024,
        view_size=9,
        hidden_layers={"cnn_layers": [(3, 16, 1)], "num_heads": 4},
    )
    assert ram_bytes > 0
    assert vram_bytes > 0
    assert warning.startswith("Warning:")
    assert "RAM" in warning
    assert "VRAM" in warning


def test_gat_replay_buffer_can_be_created_without_a_ram_cap():
    memory = GATReplayBuffer(
        capacity=32,
        num_agents=2,
        view_shape=(4, 7, 7),
        additional_input_shape=(2,),
    )
    assert memory.capacity == 32
