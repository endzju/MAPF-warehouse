import web.resource_usage as resource_usage
from web.resource_usage import resource_snapshot, resource_view


def test_resource_snapshot_reports_cpu_ram_gpu_and_vram():
    usage = resource_snapshot()
    assert usage["cpu_percent"] is None or 0 <= usage["cpu_percent"] <= 100
    assert usage["ram_used"] > 0
    assert usage["ram_total"] >= usage["ram_used"]
    assert 0 <= usage["ram_percent"] <= 100
    if usage["gpu_percent"] is not None:
        assert 0 <= usage["gpu_percent"] <= 100
    if usage["vram_total"]:
        assert usage["vram_used"] <= usage["vram_total"]
        assert 0 <= usage["vram_percent"] <= 100


def test_resource_view_shows_the_four_meters():
    view = resource_view(
        {
            "cpu_percent": 12.4,
            "ram_used": 8 * 1024**3,
            "ram_total": 32 * 1024**3,
            "ram_percent": 25,
            "gpu_percent": 40,
            "vram_used": 2 * 1024**3,
            "vram_total": 6 * 1024**3,
            "vram_percent": 33.3,
        }
    )
    labels = [meter.children[0].children[0].children for meter in view]
    values = [meter.children[0].children[1].children for meter in view]
    assert labels == ["CPU", "RAM", "GPU", "VRAM"]
    assert values == ["12%", "8.0 / 32.0 GB", "40%", "2.0 / 6.0 GB"]


def test_compact_resource_view_shortens_memory_text():
    view = resource_view(
        {
            "cpu_percent": 12.4,
            "ram_used": 8 * 1024**3,
            "ram_total": 32 * 1024**3,
            "ram_percent": 25,
            "gpu_percent": 40,
            "vram_used": 2 * 1024**3,
            "vram_total": 6 * 1024**3,
            "vram_percent": 33.3,
        },
        compact=True,
    )
    values = [meter.children[0].children[1].children for meter in view]
    assert values == ["12%", "8.0/32.0G", "40%", "2.0/6.0G"]


def test_resource_snapshot_averages_the_last_five_seconds(monkeypatch):
    resource_usage._history.clear()
    samples = iter(
        [
            _usage(cpu=10, ram_used=10, gpu=20, vram_used=2),
            _usage(cpu=30, ram_used=30, gpu=40, vram_used=4),
            _usage(cpu=50, ram_used=50, gpu=60, vram_used=6),
            _usage(cpu=90, ram_used=90, gpu=80, vram_used=8),
        ]
    )
    times = iter([0.0, 1.0, 2.0, 6.0])
    monkeypatch.setattr(resource_usage, "_instant_snapshot", lambda: next(samples))
    monkeypatch.setattr(resource_usage.time, "monotonic", lambda: next(times))

    resource_snapshot()
    resource_snapshot()
    resource_snapshot()
    usage = resource_snapshot()

    assert usage["cpu_percent"] == 170 / 3
    assert usage["ram_used"] == 57
    assert usage["ram_percent"] == 57
    assert usage["gpu_percent"] == 60
    assert usage["vram_used"] == 6
    assert usage["vram_percent"] == 60


def _usage(*, cpu, ram_used, gpu, vram_used):
    return {
        "cpu_percent": cpu,
        "ram_used": ram_used,
        "ram_total": 100,
        "ram_percent": ram_used,
        "gpu_percent": gpu,
        "vram_used": vram_used,
        "vram_total": 10,
        "vram_percent": vram_used * 10,
    }
