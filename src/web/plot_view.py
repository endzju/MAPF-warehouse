"""Build evaluation plots for the Plots page."""

from __future__ import annotations

import base64
import json
import re
from io import BytesIO
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from training.train.plots import plot_colors, plot_lines, plot_markers
from web.evaluation_form import (
    DEFAULT_ROBOT_COUNTS,
    list_trained_models,
    parse_robot_counts,
)

EVAL_DIR = Path(__file__).resolve().parents[1] / "training" / "data" / "eval"
PLOTS_DIR = Path(__file__).resolve().parents[1] / "training" / "neural_networks" / "plots"
THROUGHPUT = "throughput"
EFFICIENCY = "efficiency"
PLOT_CHOICES = (THROUGHPUT, EFFICIENCY)
_DECAY_TOKEN = re.compile(r"_d\d{4}")


def parse_plot_request(values: dict, models: list[dict] | None = None) -> dict:
    selected = list(values.get("selected") or [])
    if not selected:
        raise ValueError("Select at least one trained model.")
    plots = [choice for choice in values.get("plots") or [] if choice in PLOT_CHOICES]
    if not plots:
        raise ValueError("Select Throughput, Efficiency, or both.")
    robot_counts = parse_robot_counts(values.get("robot_counts"))
    available = {model["id"]: model for model in (models or list_trained_models())}
    chosen = []
    for model_id in selected:
        model = available.get(model_id)
        if model is None:
            raise ValueError(f"Trained model not found: {model_id}")
        chosen.append(model)
    return {"models": chosen, "plots": plots, "robot_counts": robot_counts}


def build_plot_images(request: dict, eval_dir: Path | None = None) -> dict:
    robot_counts = list(request.get("robot_counts") or DEFAULT_ROBOT_COUNTS)
    series, missing = _load_series(
        request["models"], eval_dir or EVAL_DIR, robot_counts
    )
    if not series:
        raise ValueError("No evaluation data found for the selected models.")
    images = {"legend": _legend_image(series), "missing": missing}
    if EFFICIENCY in request["plots"]:
        images["efficiency"] = _metric_image(
            series,
            title="Movement Efficiency",
            ylabel="Movement length relative to optimum [%]",
            value_of=lambda info: round(info["movement_efficiency"] * 100, 2),
            ylim_bottom=100,
        )
    if THROUGHPUT in request["plots"]:
        images["throughput"] = _metric_image(
            series,
            title="Average Robot Throughput",
            ylabel="Avg Robot throughput per 100 ticks",
            value_of=lambda info: round(info["robot_throughput_per_100ticks"], 2),
            mark_max=True,
        )
    return images


def _load_series(
    models: list[dict], eval_dir: Path, robot_counts: list[int]
) -> tuple[list[dict], list[str]]:
    wanted = set(robot_counts)
    series = []
    missing = []
    for model in models:
        path = eval_dir / model["folder"] / f"{Path(model['file']).stem}.json"
        if not path.exists():
            missing.append(model["full_name"])
            continue
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        points = []
        for key, info in data.items():
            try:
                robots = int(key)
            except (TypeError, ValueError):
                continue
            if robots not in wanted:
                continue
            if (
                "movement_efficiency" not in info
                or "robot_throughput_per_100ticks" not in info
            ):
                continue
            points.append((robots, info))
        if not points:
            missing.append(model["full_name"])
            continue
        points.sort(key=lambda item: item[0])
        series.append({"name": model["full_name"], "points": points})
    return series, missing


def _metric_image(
    series: list[dict],
    *,
    title: str,
    ylabel: str,
    value_of,
    ylim_bottom: float | None = None,
    mark_max: bool = False,
) -> str:
    figure = Figure(figsize=(10, 6))
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    max_y = None
    max_style = None
    for index, item in enumerate(series):
        x = [robots for robots, _info in item["points"]]
        y = [value_of(info) for _robots, info in item["points"]]
        color = plot_colors[index % len(plot_colors)]
        linestyle = plot_lines[(index // len(plot_colors)) % len(plot_lines)]
        marker = plot_markers[
            (index // len(plot_colors) // len(plot_lines)) % len(plot_markers)
        ]
        axes.plot(
            x,
            y,
            label=item["name"],
            color=color,
            linestyle=linestyle,
            marker=marker,
        )
        if mark_max and y:
            current_max = max(y)
            if max_y is None or current_max > max_y:
                max_y = current_max
                max_style = (linestyle, color)
    if mark_max and max_y is not None and max_style is not None:
        axes.axhline(y=max_y, linestyle=max_style[0], color=max_style[1])
        axes.text(
            0.99,
            max_y,
            f"Max = {max_y:.2f}",
            transform=axes.get_yaxis_transform(),
            ha="right",
            va="bottom",
        )
    axes.set_xlabel("Number of Robots")
    axes.set_ylabel(ylabel)
    axes.set_title(title)
    axes.set_xticks(DEFAULT_ROBOT_COUNTS)
    axes.set_xlim(DEFAULT_ROBOT_COUNTS[0] - 2, DEFAULT_ROBOT_COUNTS[-1] + 2)
    if ylim_bottom is not None:
        axes.set_ylim(bottom=ylim_bottom)
    axes.grid(True)
    figure.tight_layout()
    return _figure_src(figure)


def _legend_image(series: list[dict]) -> str:
    figure = Figure(figsize=(10, 6))
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    for index, item in enumerate(series):
        axes.plot(
            [],
            [],
            label=item["name"],
            color=plot_colors[index % len(plot_colors)],
            linestyle=plot_lines[(index // len(plot_colors)) % len(plot_lines)],
            marker=plot_markers[
                (index // len(plot_colors) // len(plot_lines)) % len(plot_markers)
            ],
        )
    legend = figure.legend(
        *axes.get_legend_handles_labels(),
        loc="center",
        frameon=True,
        fontsize=9,
        handlelength=1.8,
        handletextpad=0.45,
        borderpad=0.35,
        labelspacing=0.35,
    )
    axes.remove()
    figure.canvas.draw()
    bbox = legend.get_window_extent().transformed(figure.dpi_scale_trans.inverted())
    figure.set_size_inches(max(bbox.width + 0.35, 1.8), max(bbox.height + 0.25, 0.5))
    legend.set_loc("center")
    return _figure_src(figure, dpi=120)


def _figure_src(figure: Figure, dpi: int = 140) -> str:
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def find_training_plot(model: dict, plots_dir: Path | None = None) -> Path | None:
    """Return the saved training plot for a trained model, if one exists."""
    root = (plots_dir or PLOTS_DIR).resolve()
    folder = str(model.get("folder") or "")
    filename = str(model.get("file") or "")
    if Path(folder).name != folder or Path(filename).name != filename:
        return None
    stem = Path(filename).stem
    names = [f"{stem}.png", f"{stem}_avg_delivery_times.png"]
    decayless = _DECAY_TOKEN.sub("", stem)
    if decayless != stem:
        names.extend([f"{decayless}.png", f"{decayless}_avg_delivery_times.png"])
    for name in names:
        path = _safe_plot_file(root, folder, name)
        if path is not None:
            return path
    return None


def training_plot_src(model: dict, plots_dir: Path | None = None) -> str:
    path = find_training_plot(model, plots_dir)
    if path is None:
        raise FileNotFoundError(model.get("full_name") or model.get("id") or "model")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _safe_plot_file(root: Path, folder: str, filename: str) -> Path | None:
    path = (root / folder / filename).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    return path
