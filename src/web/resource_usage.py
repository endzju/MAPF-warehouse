"""Live CPU, RAM, GPU and VRAM usage for the site navbar."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import time
from collections import deque
from ctypes import wintypes

_cpu_sample: tuple[int, int] | None = None
_gpu_cache: tuple[float, dict] | None = None
_GPU_CACHE_SECONDS = 0.4
_AVERAGE_SECONDS = 5.0
_MIN_SAMPLE_GAP = 0.2
_history: deque[tuple[float, dict]] = deque()


class _FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", wintypes.DWORD),
        ("dwHighDateTime", wintypes.DWORD),
    ]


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


def resource_snapshot() -> dict:
    """Returns CPU, RAM, GPU and VRAM usage averaged over the last 5 seconds."""
    now = time.monotonic()
    if not _history or now - _history[-1][0] >= _MIN_SAMPLE_GAP:
        _history.append((now, _instant_snapshot()))
    cutoff = now - _AVERAGE_SECONDS
    while _history and _history[0][0] < cutoff:
        _history.popleft()
    return _average_history()


def _instant_snapshot() -> dict:
    cpu = _cpu_percent()
    ram_used, ram_total = _ram_bytes()
    gpu = _gpu_usage()
    return {
        "cpu_percent": cpu,
        "ram_used": ram_used,
        "ram_total": ram_total,
        "ram_percent": _percent(ram_used, ram_total),
        "gpu_percent": gpu["percent"],
        "vram_used": gpu["used"],
        "vram_total": gpu["total"],
        "vram_percent": _percent(gpu["used"], gpu["total"]),
    }


def _average_history() -> dict:
    samples = [sample for _, sample in _history]
    latest = samples[-1]
    ram_used = _rounded_mean(sample["ram_used"] for sample in samples)
    ram_total = latest["ram_total"]
    vram_used = _rounded_mean(sample["vram_used"] for sample in samples)
    vram_total = _latest(sample["vram_total"] for sample in samples)
    return {
        "cpu_percent": _mean(sample["cpu_percent"] for sample in samples),
        "ram_used": ram_used,
        "ram_total": ram_total,
        "ram_percent": _percent(ram_used, ram_total),
        "gpu_percent": _mean(sample["gpu_percent"] for sample in samples),
        "vram_used": vram_used,
        "vram_total": vram_total,
        "vram_percent": _percent(vram_used, vram_total),
    }


def _mean(values):
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _rounded_mean(values):
    average = _mean(values)
    if average is None:
        return None
    return int(round(average))


def _latest(values):
    latest = None
    for value in values:
        if value is not None:
            latest = value
    return latest


def resource_view(usage: dict | None = None, compact: bool = False):
    from dash import html

    usage = usage or resource_snapshot()
    memory_text = _compact_memory_text if compact else _memory_text
    return [
        _meter("CPU", _percent_text(usage["cpu_percent"]), usage["cpu_percent"]),
        _meter(
            "RAM",
            memory_text(usage["ram_used"], usage["ram_total"]),
            usage["ram_percent"],
        ),
        _meter("GPU", _percent_text(usage["gpu_percent"]), usage["gpu_percent"]),
        _meter(
            "VRAM",
            memory_text(usage["vram_used"], usage["vram_total"]),
            usage["vram_percent"],
        ),
    ]


def _meter(label: str, value: str, percent):
    from dash import html

    width = 0 if percent is None else max(0, min(100, round(percent)))
    return html.Div(
        className="nav-resource",
        children=[
            html.Div(
                className="nav-resource-head",
                children=[
                    html.Span(label, className="nav-resource-label"),
                    html.Span(value, className="nav-resource-value"),
                ],
            ),
            html.Div(
                className="nav-resource-track",
                children=[
                    html.Div(
                        className="nav-resource-fill",
                        style={"width": f"{width}%"},
                    )
                ],
            ),
        ],
    )


def _percent_text(value) -> str:
    if value is None:
        return "—"
    return f"{round(value)}%"


def _memory_text(used, total) -> str:
    if used is None or total is None or total <= 0:
        return "—"
    return f"{_gb(used)} / {_gb(total)} GB"


def _compact_memory_text(used, total) -> str:
    if used is None or total is None or total <= 0:
        return "—"
    return f"{_gb(used)}/{_gb(total)}G"


def _gb(value: int) -> str:
    return f"{value / (1024 ** 3):.1f}"


def _percent(used, total):
    if used is None or total is None or total <= 0:
        return None
    return max(0.0, min(100.0, 100.0 * used / total))


def _cpu_percent():
    global _cpu_sample
    times = _cpu_times()
    if times is None:
        return None
    idle, total = times
    previous = _cpu_sample
    _cpu_sample = times
    if previous is None:
        time.sleep(0.05)
        times = _cpu_times()
        if times is None:
            return None
        idle, total = times
        previous = _cpu_sample
        _cpu_sample = times
    idle_delta = idle - previous[0]
    total_delta = total - previous[1]
    if total_delta <= 0:
        return 0.0
    busy = 1.0 - (idle_delta / total_delta)
    return max(0.0, min(100.0, busy * 100.0))


def _cpu_times():
    if sys.platform == "win32":
        idle = _FILETIME()
        kernel = _FILETIME()
        user = _FILETIME()
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            return None
        idle_ticks = _filetime_int(idle)
        total_ticks = _filetime_int(kernel) + _filetime_int(user)
        return idle_ticks, total_ticks
    try:
        with open("/proc/stat", encoding="utf-8") as handle:
            parts = handle.readline().split()
        values = [int(part) for part in parts[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        return idle, sum(values)
    except (OSError, ValueError, IndexError):
        return None


def _filetime_int(value: _FILETIME) -> int:
    return (int(value.dwHighDateTime) << 32) + int(value.dwLowDateTime)


def _ram_bytes():
    if sys.platform == "win32":
        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None, None
        total = int(status.ullTotalPhys)
        used = total - int(status.ullAvailPhys)
        return used, total
    try:
        info = {}
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                key, raw = line.split(":", 1)
                info[key] = int(raw.strip().split()[0]) * 1024
        total = info["MemTotal"]
        available = info.get("MemAvailable", info.get("MemFree", 0))
        return total - available, total
    except (OSError, ValueError, KeyError):
        return None, None


def _gpu_usage() -> dict:
    global _gpu_cache
    now = time.monotonic()
    if _gpu_cache and now - _gpu_cache[0] < _GPU_CACHE_SECONDS:
        return dict(_gpu_cache[1])
    usage = _nvidia_smi_usage() or _torch_vram_usage() or {
        "percent": None,
        "used": None,
        "total": None,
    }
    _gpu_cache = (now, usage)
    return dict(usage)


def _nvidia_smi_usage() -> dict | None:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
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
    if len(parts) < 3:
        return None
    try:
        percent = float(parts[0])
        used = int(float(parts[1]) * 1024 * 1024)
        total = int(float(parts[2]) * 1024 * 1024)
    except ValueError:
        return None
    return {"percent": percent, "used": used, "total": total}


def _torch_vram_usage() -> dict | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    used = int(total - free)
    percent = None
    try:
        percent = float(torch.cuda.utilization())
    except Exception:
        percent = None
    return {"percent": percent, "used": used, "total": int(total)}
