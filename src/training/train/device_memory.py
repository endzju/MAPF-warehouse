"""RAM and CUDA memory helpers for training jobs."""

from __future__ import annotations

import ctypes
import gc
import subprocess
import sys
from ctypes import wintypes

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


def efficient_replay_buffer_bytes(
    capacity: int,
    view_shape: tuple[int, ...],
    additional_input_size: int,
) -> int:
    view_elems = 1
    for dim in view_shape:
        view_elems *= int(dim)
    per_transition = (
        2 * view_elems * 4
        + 2 * additional_input_size * 4
        + 8
        + 4
        + 4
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


def mlp_cnn_batch_vram_bytes(
    batch_size: int,
    view_shape: tuple[int, ...],
    additional_input_size: int,
    cnn_channels: int = 0,
    hidden_width: int = 256,
) -> int:
    view_elems = 1
    for dim in view_shape:
        view_elems *= int(dim)
    views = batch_size * view_elems * 4
    additional = batch_size * additional_input_size * 4
    cnn = 0
    if cnn_channels:
        cnn = batch_size * cnn_channels * view_shape[-1] * view_shape[-2] * 4
    hidden = batch_size * hidden_width * 4
    # Policy and target-network passes, plus the autograd graph.
    return int(3.5 * (views + additional + cnn + hidden))


def format_memory(num_bytes: int) -> str:
    gb = num_bytes / (1024 ** 3)
    if gb >= 1:
        return f"{gb:.1f} GB"
    mb = num_bytes / (1024 ** 2)
    if mb >= 1:
        return f"{mb:.0f} MB"
    return f"{max(num_bytes, 0) / 1024:.0f} KB"


def estimate_training_memory(
    *,
    model_kind: str,
    num_agents: int,
    buffer_length: int,
    batch_size: int,
    view_size: int = _DEFAULT_VIEW_SIZE,
    view_dims: int = _DEFAULT_VIEW_DIMS,
    additional_input_size: int = _DEFAULT_ADDITIONAL_SIZE,
    hidden_layers: dict | None = None,
) -> tuple[int, int]:
    """Returns estimated (RAM, VRAM) bytes for one training run."""
    hidden = hidden_layers or {}
    view_shape = (int(view_dims), int(view_size), int(view_size))
    cnn_layers = hidden.get("cnn_layers") or []
    cnn_channels = int(cnn_layers[-1][1]) if cnn_layers else 0
    if model_kind == "gnn":
        ram_bytes = gat_replay_buffer_bytes(
            buffer_length, num_agents, view_shape, additional_input_size
        )
        vram_bytes = gat_batch_vram_bytes(
            batch_size,
            num_agents,
            view_shape,
            cnn_channels=cnn_channels or 16,
            num_heads=int(hidden.get("num_heads") or 4),
        )
        return ram_bytes, vram_bytes

    ram_bytes = efficient_replay_buffer_bytes(
        buffer_length, view_shape, additional_input_size
    )
    mlp_layers = hidden.get("mlp_layers") or [256]
    vram_bytes = mlp_cnn_batch_vram_bytes(
        batch_size,
        view_shape,
        additional_input_size,
        cnn_channels=cnn_channels,
        hidden_width=int(mlp_layers[-1]) if mlp_layers else 256,
    )
    return ram_bytes, vram_bytes


def training_memory_warning(
    *,
    model_kind: str,
    num_agents: int,
    buffer_length: int,
    batch_size: int,
    view_size: int = _DEFAULT_VIEW_SIZE,
    view_dims: int = _DEFAULT_VIEW_DIMS,
    additional_input_size: int = _DEFAULT_ADDITIONAL_SIZE,
    hidden_layers: dict | None = None,
) -> str:
    """Describes estimated RAM and VRAM without blocking the run."""
    ram_bytes, vram_bytes = estimate_training_memory(
        model_kind=model_kind,
        num_agents=num_agents,
        buffer_length=buffer_length,
        batch_size=batch_size,
        view_size=view_size,
        view_dims=view_dims,
        additional_input_size=additional_input_size,
        hidden_layers=hidden_layers,
    )
    message = (
        "Warning: estimated memory usage is "
        f"{format_memory(ram_bytes)} RAM and {format_memory(vram_bytes)} VRAM."
    )
    available_ram = available_ram_bytes()
    cuda_memory = cuda_memory_bytes()
    extras = []
    if available_ram is not None:
        extras.append(f"{format_memory(available_ram)} RAM free")
        if ram_bytes > available_ram:
            extras.append("RAM may be too small")
    if cuda_memory is not None:
        free_vram, _total = cuda_memory
        extras.append(f"{format_memory(free_vram)} VRAM free")
        if vram_bytes > free_vram:
            extras.append("VRAM may be too small")
    if extras:
        message = f"{message} Available: {', '.join(extras)}."
    return message


def training_memory_warning_for_request(request: dict) -> str:
    return training_memory_warning(
        model_kind=str(request.get("model_kind") or "mlp"),
        num_agents=int(request["max_robots"]),
        buffer_length=int(request["buffer_length"]),
        batch_size=int(request["batch_size"]),
        view_size=int(request.get("view_size") or _DEFAULT_VIEW_SIZE),
        view_dims=int(request.get("view_dims") or _DEFAULT_VIEW_DIMS),
        additional_input_size=int(
            request.get("additional_input_size") or _DEFAULT_ADDITIONAL_SIZE
        ),
        hidden_layers=request.get("hidden_layers") or {},
    )


def training_memory_warning_for_config(model_config) -> str:
    hidden = model_config.hidden_layers or {}
    if "neighbor_mlp" in hidden:
        model_kind = "gnn"
    elif "cnn_layers" in hidden:
        model_kind = "cnn"
    else:
        model_kind = "mlp"
    return training_memory_warning(
        model_kind=model_kind,
        num_agents=int(model_config.num_robots),
        buffer_length=int(model_config.buffer_length),
        batch_size=int(model_config.batch_size),
        view_size=int(model_config.view_size),
        view_dims=int(model_config.view_dims),
        additional_input_size=int(model_config.get_additional_input_size()),
        hidden_layers=hidden,
    )
