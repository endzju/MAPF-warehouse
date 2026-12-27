from urllib.parse import quote

from dash import Patch, no_update

FLOOR = "#f3efe4"
OBSTACLE = "#2a2a2a"
INPUT_CELL = "#d7f0e2"
OUTPUT_CELL = "#f8d6d2"
INPUT_DEPOT = "#1f7a45"
OUTPUT_DEPOT = "#b42318"
STORAGE_FILL = "#f7f4ee"
STORAGE_BORDER = "#8f897c"
STORAGE_TEXT = "#243028"
FILL_GREEN = (46, 160, 67)
FILL_YELLOW = (230, 184, 32)
FILL_RED = (214, 69, 61)
SELECTED_HALO = "#f5c400"
GOAL_FILL = "rgba(245, 196, 0, 0.22)"

_ICON_CACHE: dict[tuple, str] = {}

ROBOT_COLORS = (
    "#1f4b99",
    "#b45309",
    "#0f766e",
    "#9f1239",
    "#6d28d9",
    "#3f6212",
    "#9a3412",
    "#155e75",
    "#a16207",
    "#1e3a8a",
)


def _svg_uri(svg: str) -> str:
    return "data:image/svg+xml;charset=utf-8," + quote(svg)


def _robot_icon(color: str, carrying: bool) -> str:
    key = ("robot", color, carrying)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached
    crate = ""
    if carrying:
        crate = (
            '<rect x="11" y="3" width="10" height="7" rx="1" '
            'fill="#c4a574" stroke="#5c4630" stroke-width="1"/>'
        )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        f"{crate}"
        f'<rect x="7" y="10" width="18" height="12" rx="3" fill="{color}" '
        'stroke="#1c1f24" stroke-width="1.2"/>'
        f'<rect x="10" y="13" width="5" height="3.2" rx="0.6" fill="#f7f5f0"/>'
        f'<rect x="17" y="13" width="5" height="3.2" rx="0.6" fill="#f7f5f0"/>'
        '<circle cx="11" cy="24" r="2.3" fill="#1c1f24"/>'
        '<circle cx="21" cy="24" r="2.3" fill="#1c1f24"/>'
        "</svg>"
    )
    uri = _svg_uri(svg)
    _ICON_CACHE[key] = uri
    return uri


def _depot_icon(kind: str) -> str:
    key = ("depot", kind)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached
    color = INPUT_DEPOT if kind == "input" else OUTPUT_DEPOT
    if kind == "input":
        arrow = (
            '<path d="M16 8 v10" stroke="#f7f5f0" stroke-width="2.2" '
            'stroke-linecap="round"/>'
            '<path d="M11.5 14.5 L16 19.5 L20.5 14.5" fill="none" '
            'stroke="#f7f5f0" stroke-width="2.2" stroke-linecap="round" '
            'stroke-linejoin="round"/>'
        )
    else:
        arrow = (
            '<path d="M16 20 v-10" stroke="#f7f5f0" stroke-width="2.2" '
            'stroke-linecap="round"/>'
            '<path d="M11.5 13.5 L16 8.5 L20.5 13.5" fill="none" '
            'stroke="#f7f5f0" stroke-width="2.2" stroke-linecap="round" '
            'stroke-linejoin="round"/>'
        )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        f'<rect x="4" y="4" width="24" height="24" rx="4" fill="{color}"/>'
        f"{arrow}"
        "</svg>"
    )
    uri = _svg_uri(svg)
    _ICON_CACHE[key] = uri
    return uri


def _image(source: str, x: float, y: float, size: float) -> dict:
    return dict(
        source=source,
        xref="x",
        yref="y",
        x=x,
        y=y,
        sizex=size,
        sizey=size,
        xanchor="center",
        yanchor="middle",
        layer="above",
        sizing="contain",
    )


def storage_labels(layout: dict, state: dict) -> list[list[str]]:
    """Capacity text for the heatmap, one row per warehouse row."""
    width, height = layout["width"], layout["height"]
    storage_capacity = {
        tuple(cell["pos"]): cell["max_capacity"] for cell in layout["storage_cells"]
    }
    fill = {
        tuple(cell["pos"]): _storage_count(cell) for cell in state["storage_cells"]
    }
    labels = []
    for y in range(height):
        row = []
        for x in range(width):
            capacity = storage_capacity.get((x, y))
            if capacity is None:
                row.append("")
            else:
                row.append(f"{fill.get((x, y), 0)}/{capacity}")
        labels.append(row)
    return labels


def _storage_count(cell: dict) -> int:
    if "count" in cell:
        return cell["count"]
    return len(cell["containers"])


def _fill_color(ratio: float) -> str:
    """Green at empty-to-low, yellow at half, red when full."""
    ratio = min(1.0, max(0.0, ratio))
    if ratio <= 0.5:
        start, end, t = FILL_GREEN, FILL_YELLOW, ratio / 0.5
    else:
        start, end, t = FILL_YELLOW, FILL_RED, (ratio - 0.5) / 0.5
    rgb = tuple(round(a + (b - a) * t) for a, b in zip(start, end))
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _storage_overlay(layout: dict, state: dict) -> dict:
    """One image of storage fills and capacity labels, above the heatmap."""
    width, height = layout["width"], layout["height"]
    labels = storage_labels(layout, state)
    capacity = {
        tuple(cell["pos"]): cell["max_capacity"] for cell in layout["storage_cells"]
    }
    fill = {
        tuple(cell["pos"]): _storage_count(cell) for cell in state["storage_cells"]
    }
    key = ("storage", width, height, tuple(tuple(row) for row in labels))
    cached = _ICON_CACHE.get(key)
    if cached is None:
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {width} {height}">'
        ]
        inset = 0.04
        inner = 1 - 2 * inset
        for y in range(height):
            for x in range(width):
                text = labels[y][x]
                if not text:
                    continue
                left = x + inset
                top = y + inset
                parts.append(
                    f'<rect x="{left:.3f}" y="{top:.3f}" width="{inner:.3f}" '
                    f'height="{inner:.3f}" fill="{STORAGE_FILL}"/>'
                )
                max_capacity = capacity.get((x, y), 0)
                count = fill.get((x, y), 0)
                ratio = 0.0 if max_capacity <= 0 else count / max_capacity
                ratio = min(1.0, max(0.0, ratio))
                if ratio > 0:
                    fill_h = inner * ratio
                    parts.append(
                        f'<rect x="{left:.3f}" y="{top + inner - fill_h:.3f}" '
                        f'width="{inner:.3f}" height="{fill_h:.3f}" '
                        f'fill="{_fill_color(ratio)}"/>'
                    )
                parts.append(
                    f'<text x="{x + 0.5:.3f}" y="{y + 0.54:.3f}" '
                    f'text-anchor="middle" dominant-baseline="middle" '
                    f'font-family="Segoe UI, sans-serif" font-size="0.30" '
                    f'fill="{STORAGE_TEXT}" stroke="{STORAGE_FILL}" '
                    f'stroke-width="0.045" paint-order="stroke">{text}</text>'
                )
        parts.append("</svg>")
        cached = _svg_uri("".join(parts))
        _ICON_CACHE[key] = cached
    return dict(
        source=cached,
        xref="x",
        yref="y",
        x=-0.5,
        y=-0.5,
        sizex=width,
        sizey=height,
        xanchor="left",
        yanchor="top",
        layer="above",
        sizing="stretch",
    )


def _circle(
    x: float,
    y: float,
    radius: float,
    color: str,
    width: float,
    fill: str = "rgba(0,0,0,0)",
) -> dict:
    return {
        "type": "circle",
        "xref": "x",
        "yref": "y",
        "x0": x - radius,
        "x1": x + radius,
        "y0": y - radius,
        "y1": y + radius,
        "line": {"color": color, "width": width},
        "fillcolor": fill,
        "layer": "above",
    }


def _cell(pos) -> tuple[float, float] | None:
    if pos is None:
        return None
    return float(pos[0]), float(pos[1])


def _pos_key(pos) -> list[float] | None:
    cell = _cell(pos)
    if cell is None:
        return None
    return [cell[0], cell[1]]


def visible_robots(state: dict) -> list[dict]:
    """Robots that can be drawn, ordered by id so image slots stay stable."""
    robots = [robot for robot in state["robots"] if robot["display_pos"] is not None]
    robots.sort(key=lambda robot: robot["id"])
    return robots


def robot_image_offset(layout: dict) -> int:
    """Index of the first robot icon in the figure image list."""
    return 1 + len(layout["input_depots"]) + len(layout["output_depots"])


def moving_parts(
    layout: dict, state: dict, selected_id: int | None = None
) -> tuple[dict, list[dict], list[dict]]:
    """Robot markers, icons, and the selection, goal, or target outlines."""
    images = [_storage_overlay(layout, state)]
    images.extend(
        _image(_depot_icon("input"), x, y, 0.78)
        for x, y in (tuple(pos) for pos in layout["input_depots"])
    )
    images.extend(
        _image(_depot_icon("output"), x, y, 0.78)
        for x, y in (tuple(pos) for pos in layout["output_depots"])
    )
    shapes = []
    robots = visible_robots(state)
    scatter = {
        "type": "scatter",
        "x": [robot["display_pos"][0] for robot in robots],
        "y": [robot["display_pos"][1] for robot in robots],
        "mode": "markers",
        "marker": {"size": 18, "color": "rgba(0,0,0,0)", "opacity": 0},
        "text": [_robot_label(robot) for robot in robots],
        "customdata": [robot["id"] for robot in robots],
        "hovertemplate": "%{text}<extra></extra>",
        "showlegend": False,
    }
    for robot in robots:
        x, y = robot["display_pos"]
        color = ROBOT_COLORS[robot["id"] % len(ROBOT_COLORS)]
        images.append(
            _image(
                _robot_icon(color, bool(robot["container"])),
                x,
                y,
                0.96,
            )
        )
        if robot["id"] != selected_id:
            continue
        shapes.append(_circle(x, y, 0.58, SELECTED_HALO, 3.4))
        goal = _cell(robot.get("destination"))
        if goal is not None:
            shapes.append(_circle(goal[0], goal[1], 0.42, SELECTED_HALO, 3, GOAL_FILL))
    for robot in robots:
        target = _cell(robot.get("manual_target"))
        if target is None:
            continue
        shapes.append(_circle(target[0], target[1], 0.38, "#b42318", 2))
    return scatter, images, shapes


def build_figure(
    layout: dict, state: dict, selected_id: int | None = None
) -> dict:
    """Warehouse grid with robots drawn at their interpolated positions."""
    width, height = layout["width"], layout["height"]
    storage_capacity = {
        tuple(cell["pos"]): cell["max_capacity"] for cell in layout["storage_cells"]
    }

    obstacles = {tuple(pos) for pos in layout["obstacles"]}
    inputs = {tuple(pos) for pos in layout["input_depots"]}
    outputs = {tuple(pos) for pos in layout["output_depots"]}

    colors = [FLOOR, OBSTACLE, INPUT_CELL, OUTPUT_CELL, STORAGE_FILL]
    grid = []
    for y in range(height):
        row = []
        for x in range(width):
            pos = (x, y)
            if pos in obstacles:
                row.append(1)
            elif pos in inputs:
                row.append(2)
            elif pos in outputs:
                row.append(3)
            elif pos in storage_capacity:
                row.append(4)
            else:
                row.append(0)
        grid.append(row)
    labels = storage_labels(layout, state)

    scatter, images, shapes = moving_parts(layout, state, selected_id)
    axis = {
        "autorange": False,
        "dtick": 1,
        "showgrid": False,
        "zeroline": False,
        "showticklabels": False,
        "ticks": "",
        "showline": False,
        "constrain": "domain",
        "fixedrange": True,
    }
    return {
        "data": [
            {
                "type": "heatmap",
                "z": grid,
                "x": list(range(width)),
                "y": list(range(height)),
                "text": [["" for _ in row] for row in labels],
                "texttemplate": "%{text}",
                "textfont": {"size": 9, "color": STORAGE_TEXT},
                "colorscale": _discrete_scale(colors),
                "zmin": 0,
                "zmax": len(colors) - 1,
                "showscale": False,
                "hoverinfo": "skip",
                "xgap": 2,
                "ygap": 2,
            },
            scatter,
        ],
        "layout": {
            "shapes": shapes,
            "images": images,
            "margin": {"l": 8, "r": 8, "t": 8, "b": 8},
            "paper_bgcolor": "#f7f5f0",
            "plot_bgcolor": STORAGE_BORDER,
            "uirevision": "warehouse",
            "dragmode": False,
            "xaxis": {**axis, "range": [-0.65, width - 0.35]},
            "yaxis": {
                **axis,
                "range": [height - 0.35, -0.65],
                "scaleanchor": "x",
                "scaleratio": 1,
            },
        },
    }


def _discrete_scale(colors: list[str]) -> list[list]:
    scale = []
    step = 1 / len(colors)
    for i, color in enumerate(colors):
        scale.append([i * step, color])
        scale.append([(i + 1) * step, color])
    return scale


def _robot_label(robot: dict) -> str:
    container = robot["container"]["label"] if robot["container"] else "empty"
    return f"Robot {robot['id']} · {robot['status']} · {container}"


def view_signature(state: dict, selected_id: int | None, labels: list) -> dict:
    robots = []
    for robot in visible_robots(state):
        pos = robot["display_pos"]
        robots.append(
            [
                robot["id"],
                None if pos is None else [round(pos[0], 4), round(pos[1], 4)],
                robot["container"] is not None,
                robot.get("manual_target"),
                _pos_key(robot.get("destination")),
            ]
        )
    return {"robots": robots, "labels": labels, "selected": selected_id}


def _robot_layout(signature: dict | None) -> tuple:
    """Robot identities and icons, ignoring interpolated positions."""
    if not signature:
        return (), None
    robots = tuple(
        (robot[0], robot[2], robot[3]) for robot in signature.get("robots", [])
    )
    return robots, signature.get("selected")


def figure_update(layout, state, selected_id, previous):
    """Full figure on the first draw, then only the parts that moved."""
    labels = storage_labels(layout, state)
    signature = view_signature(state, selected_id, labels)
    if previous == signature:
        return no_update, no_update
    if previous is None:
        return build_figure(layout, state, selected_id), signature
    scatter, images, shapes = moving_parts(layout, state, selected_id)
    patched = Patch()
    labels_changed = previous.get("labels") != labels
    robots_changed = _robot_layout(previous) != _robot_layout(signature)
    if robots_changed:
        patched["data"][1] = scatter
        patched["layout"]["images"] = images
        patched["layout"]["shapes"] = shapes
        return patched, signature

    patched["data"][1]["x"] = scatter["x"]
    patched["data"][1]["y"] = scatter["y"]
    patched["data"][1]["text"] = scatter["text"]
    patched["data"][1]["customdata"] = scatter["customdata"]
    patched["layout"]["shapes"] = shapes
    offset = robot_image_offset(layout)
    for index, robot in enumerate(visible_robots(state)):
        x, y = robot["display_pos"]
        patched["layout"]["images"][offset + index]["x"] = x
        patched["layout"]["images"][offset + index]["y"] = y
    if labels_changed:
        patched["layout"]["images"][0] = images[0]
    return patched, signature
