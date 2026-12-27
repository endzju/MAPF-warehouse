"""RAM and CUDA memory helpers for training jobs."""

from __future__ import annotations

import ctypes
import gc
import subprocess
import sys
from ctypes import wintypes

_RAM_FRACTION = 0.45
_VRAM_FRACTION = 0.85
_DEFAULT_VIEW_SIZE = 7
_DEFAULT_VIEW_DIMS = 4
_DEFAULT_ADDITIONAL_SIZE = 2


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def release_cuda_memory() -> None:
    """Drops unused tensors and returns cached CUDA blocks to the driver."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()


def available_ram_bytes() -> int | None:
    if sys.platform == "win32":
        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return int(status.ullAvailPhys)
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def cuda_memory_bytes() -> tuple[int, int] | None:
    """Returns (free, total) VRAM from nvidia-smi without opening a CUDA context."""
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 or not completed.stdout.strip():
        return None
    first = completed.stdout.strip().splitlines()[0]
    parts = [part.strip() for part in first.split(",")]
    if len(parts) < 2:
        return None
    try:
        free = int(float(parts[0]) * 1024 * 1024)
        total = int(float(parts[1]) * 1024 * 1024)
    except ValueError:
        return None
    return free, total


def gat_replay_buffer_bytes(
    capacity: int,
    num_agents: int,
    view_shape: tuple[int, ...],
    additional_input_size: int,
) -> int:
    view_elems = 1
    for dim in view_shape:
        view_elems *= int(dim)
    per_state = (
        num_agents * view_elems * 4
        + num_agents * additional_input_size * 4
        + num_agents * 2 * 4
        + num_agents * 2 * 4
        + num_agents
    )
    per_transition = (
        2 * per_state
        + num_agents * 8
        + num_agents * 4
        + num_agents * 4
    )
    return int(capacity) * per_transition


def gat_batch_vram_bytes(
    batch_size: int,
    num_agents: int,
    view_shape: tuple[int, ...],
    cnn_channels: int = 16,
    num_heads: int = 4,
) -> int:
    view_elems = 1
    for dim in view_shape:
        view_elems *= int(dim)
    views = batch_size * num_agents * view_elems * 4
    cnn = batch_size * num_agents * cnn_channels * view_shape[-1] * view_shape[-2] * 4
    edges = batch_size * num_agents * num_agents * 5 * 4
    attention = num_heads * batch_size * num_agents * num_agents * 4
    # Forward activations, autograd graph and the target-network pass.
    return int(3.5 * (views + cnn + edges + attention))


def format_gb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.1f} GB"


def ensure_training_memory_fits(request: dict) -> None:
    """Raises ValueError when a GAT run cannot fit in RAM or VRAM."""
    if request.get("model_kind") != "gnn":
        return
    view_size = int(request.get("view_size") or _DEFAULT_VIEW_SIZE)
    view_dims = int(request.get("view_dims") or _DEFAULT_VIEW_DIMS)
    additional = int(request.get("additional_input_size") or _DEFAULT_ADDITIONAL_SIZE)
    view_shape = (view_dims, view_size, view_size)
    num_agents = int(request["max_robots"])
    capacity = int(request["buffer_length"])
    batch_size = int(request["batch_size"])
    hidden = request.get("hidden_layers") or {}
    cnn_layers = hidden.get("cnn_layers") or []
    cnn_channels = int(cnn_layers[-1][1]) if cnn_layers else 16
    num_heads = int(hidden.get("num_heads") or 4)

    buffer_bytes = gat_replay_buffer_bytes(
        capacity, num_agents, view_shape, additional
    )
    available_ram = available_ram_bytes()
    if available_ram is not None and buffer_bytes > int(available_ram * _RAM_FRACTION):
        raise ValueError(
            "GAT replay buffer needs about "
            f"{format_gb(buffer_bytes)} RAM for {num_agents} robots and "
            f"buffer length {capacity}. Reduce Buffer length or Max number of robots."
        )

    cuda_memory = cuda_memory_bytes()
    if cuda_memory is None:
        return
    free_vram, _total = cuda_memory
    batch_bytes = gat_batch_vram_bytes(
        batch_size,
        num_agents,
        view_shape,
        cnn_channels=cnn_channels,
        num_heads=num_heads,
    )
    if batch_bytes > int(free_vram * _VRAM_FRACTION):
        raise ValueError(
            "GAT batch size "
            f"{batch_size} needs about {format_gb(batch_bytes)} GPU memory "
            f"for {num_agents} robots. Reduce Batch size."
        )
