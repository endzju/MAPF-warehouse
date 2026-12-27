from pathlib import Path

import pytest

from web.evaluation_form import default_robot_counts_text
from web.plot_view import (
    build_plot_images,
    find_training_plot,
    parse_plot_request,
    training_plot_src,
)


MODELS = [
    {
        "id": "MLP_256/a.pth",
        "full_name": "MLP_256_a",
        "folder": "MLP_256",
        "file": "a.pth",
    },
    {
        "id": "MLP_256/b.pth",
        "full_name": "MLP_256_b",
        "folder": "MLP_256",
        "file": "b.pth",
    },
]


def test_parse_plot_request_requires_models_and_a_metric():
    with pytest.raises(ValueError, match="trained model"):
        parse_plot_request({"selected": [], "plots": ["throughput"]}, models=MODELS)
    with pytest.raises(ValueError, match="Throughput"):
        parse_plot_request({"selected": ["MLP_256/a.pth"], "plots": []}, models=MODELS)
    request = parse_plot_request(
        {
            "selected": ["MLP_256/a.pth"],
            "plots": ["efficiency", "other"],
            "robot_counts": default_robot_counts_text(),
        },
        models=MODELS,
    )
    assert request["plots"] == ["efficiency"]
    assert request["models"][0]["full_name"] == "MLP_256_a"
    assert request["robot_counts"][0] == 10
    assert request["robot_counts"][-1] == 100


def test_build_plot_images_returns_legend_and_selected_plots(tmp_path: Path):
    folder = tmp_path / "MLP_256"
    folder.mkdir()
    (folder / "a.json").write_text(
        """
        {
            "10": {"movement_efficiency": 1.1, "robot_throughput_per_100ticks": 8.5},
            "15": {"movement_efficiency": 1.2, "robot_throughput_per_100ticks": 9.5}
        }
        """,
        encoding="utf-8",
    )
    images = build_plot_images(
        {
            "models": [MODELS[0], MODELS[1]],
            "plots": ["throughput", "efficiency"],
            "robot_counts": [10, 15],
        },
        eval_dir=tmp_path,
    )
    assert images["legend"].startswith("data:image/png;base64,")
    assert images["efficiency"].startswith("data:image/png;base64,")
    assert images["throughput"].startswith("data:image/png;base64,")
    assert images["missing"] == ["MLP_256_b"]


def test_build_plot_images_requires_evaluation_data(tmp_path: Path):
    with pytest.raises(ValueError, match="No evaluation data"):
        build_plot_images(
            {"models": [MODELS[0]], "plots": ["efficiency"], "robot_counts": [10]},
            eval_dir=tmp_path,
        )


def test_find_training_plot_matches_current_and_legacy_names(tmp_path: Path):
    folder = tmp_path / "MLP_1024"
    folder.mkdir()
    current = folder / "v7_r60_u30_l500000_s32768_b4_g0950_t3000_d0995_search1.png"
    current.write_bytes(b"png-current")
    legacy = folder / "v7_r60_u30_l500000_s32768_b50_g0990_t3000_search1_avg_delivery_times.png"
    legacy.write_bytes(b"png-legacy")
    model = {
        "id": "MLP_1024/v7_r60_u30_l500000_s32768_b4_g0950_t3000_d0995_search1.pth",
        "full_name": "MLP_1024_v7_r60_u30_l500000_s32768_b4_g0950_t3000_d0995_search1",
        "folder": "MLP_1024",
        "file": "v7_r60_u30_l500000_s32768_b4_g0950_t3000_d0995_search1.pth",
    }
    older = {
        "id": "MLP_1024/v7_r60_u30_l500000_s32768_b50_g0990_t3000_d0995_search1.pth",
        "full_name": "MLP_1024_v7_r60_u30_l500000_s32768_b50_g0990_t3000_d0995_search1",
        "folder": "MLP_1024",
        "file": "v7_r60_u30_l500000_s32768_b50_g0990_t3000_d0995_search1.pth",
    }

    assert find_training_plot(model, tmp_path) == current
    assert find_training_plot(older, tmp_path) == legacy
    assert training_plot_src(model, tmp_path).startswith("data:image/png;base64,")
    assert find_training_plot({**model, "file": "missing.pth"}, tmp_path) is None
    assert find_training_plot({**model, "folder": "../MLP_1024"}, tmp_path) is None
    with pytest.raises(FileNotFoundError):
        training_plot_src({**model, "file": "missing.pth"}, tmp_path)
