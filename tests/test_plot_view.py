from pathlib import Path

import pytest

from web.evaluation_form import default_robot_counts_text
from web.plot_view import build_plot_images, parse_plot_request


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
