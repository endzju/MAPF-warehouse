import os
from pathlib import Path

from web.evaluation_form import (
    DEFAULT_CPU_PROCESSES,
    DEFAULT_ROBOT_COUNTS,
    DEFAULT_SIMULATIONS,
    default_cpu_processes,
    default_robot_counts_text,
    deselect_folder_models,
    filter_models,
    group_models,
    list_trained_models,
    merge_selection,
    parse_cpu_processes,
    parse_robot_counts,
    parse_simulations,
    select_folder_models,
)


def test_evaluation_defaults_match_the_form():
    assert DEFAULT_SIMULATIONS == 50
    assert DEFAULT_ROBOT_COUNTS == list(range(10, 101, 5))
    assert DEFAULT_CPU_PROCESSES == 4
    assert default_cpu_processes() == min(4, os.cpu_count() or 1)
    assert default_robot_counts_text().startswith("10, 15, 20")
    assert default_robot_counts_text().endswith("90, 95, 100")


def test_list_trained_models_uses_the_full_name(tmp_path: Path):
    folder = tmp_path / "MLP_256"
    folder.mkdir()
    (folder / "v7_r60_u10_l500000_s16384_b100_g0950_t4000_d0995.pth").write_bytes(b"")
    (tmp_path / "skip.txt").write_text("nope", encoding="utf-8")

    models = list_trained_models(tmp_path)
    assert models == [
        {
            "id": "MLP_256/v7_r60_u10_l500000_s16384_b100_g0950_t4000_d0995.pth",
            "full_name": "MLP_256_v7_r60_u10_l500000_s16384_b100_g0950_t4000_d0995",
            "folder": "MLP_256",
            "file": "v7_r60_u10_l500000_s16384_b100_g0950_t4000_d0995.pth",
        }
    ]


def test_group_models_keeps_folder_order():
    models = [
        {"id": "b1", "folder": "MLP_256", "full_name": "MLP_256_b"},
        {"id": "a1", "folder": "CNN_k3", "full_name": "CNN_k3_a"},
        {"id": "b2", "folder": "MLP_256", "full_name": "MLP_256_c"},
    ]
    grouped = group_models(models)
    assert [group["folder"] for group in grouped] == ["CNN_k3", "MLP_256"]
    assert [model["id"] for model in grouped[1]["models"]] == ["b1", "b2"]


def test_filter_models_matches_the_full_name():
    models = [
        {"id": "a", "full_name": "MLP_256_v7_r60"},
        {"id": "b", "full_name": "CNN_k3c16p1MLP_256_v9"},
    ]
    assert [model["id"] for model in filter_models(models, "cnn_k3")] == ["b"]
    assert [model["id"] for model in filter_models(models, "")] == ["a", "b"]


def test_select_folder_models_adds_visible_models_in_the_folder():
    models = [
        {"id": "MLP_256/a.pth", "folder": "MLP_256", "full_name": "MLP_256_a"},
        {"id": "MLP_256/b.pth", "folder": "MLP_256", "full_name": "MLP_256_b"},
        {"id": "CNN_k3/c.pth", "folder": "CNN_k3", "full_name": "CNN_k3_c"},
    ]
    selected = select_folder_models(["CNN_k3/c.pth"], models, "MLP_256")
    assert selected == ["CNN_k3/c.pth", "MLP_256/a.pth", "MLP_256/b.pth"]
    filtered = select_folder_models([], models, "MLP_256", "mlp_256_b")
    assert filtered == ["MLP_256/b.pth"]
    remaining = deselect_folder_models(selected, models, "MLP_256")
    assert remaining == ["CNN_k3/c.pth"]


def test_merge_selection_keeps_hidden_models():
    selected = merge_selection(["hidden", "visible-a"], ["visible-a", "visible-b"], ["visible-b"])
    assert selected == ["hidden", "visible-b"]


def test_parse_evaluation_fields():
    assert parse_simulations(50) == 50
    assert parse_robot_counts("10, 15, 20") == [10, 15, 20]
    assert parse_cpu_processes(2, available=8) == 2
