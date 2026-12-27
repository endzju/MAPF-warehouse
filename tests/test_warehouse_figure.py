import json

from web.warehouse_figure import (
    build_figure,
    figure_update,
    storage_labels,
    view_signature,
)


def _layout():
    return {
        "width": 4,
        "height": 4,
        "obstacles": [],
        "input_depots": [[0, 0]],
        "output_depots": [[3, 3]],
        "output_depot_zone": [],
        "storage_cells": [{"pos": [1, 1], "max_capacity": 3}],
        "max_robots": 2,
        "tick_time": 0.1,
        "model": "test",
    }


def _state(x=1.0, y=1.0, count=1, destination=(3, 3)):
    return {
        "robots": [
            {
                "id": 0,
                "status": "MOVING",
                "display_pos": (x, y),
                "container": None,
                "manual_target": None,
                "destination": destination,
            }
        ],
        "storage_cells": [{"pos": [1, 1], "count": count}],
    }


def test_moving_robot_patch_does_not_resend_storage_overlay():
    layout = _layout()
    first = _state(1.0, 1.0)
    previous = view_signature(first, None, storage_labels(layout, first))
    moved = _state(1.4, 1.0)
    figure, signature = figure_update(layout, moved, None, previous)

    payload = json.dumps(figure.to_plotly_json())
    overlay = build_figure(layout, moved)["layout"]["images"][0]["source"]
    assert overlay not in payload
    assert len(payload) < 4000
    assert signature["robots"][0][1] == [1.4, 1.0]


def test_storage_change_updates_the_overlay_without_replacing_robot_images():
    layout = _layout()
    first = _state(count=1)
    previous = view_signature(first, None, storage_labels(layout, first))
    changed = _state(count=2)
    figure, _signature = figure_update(layout, changed, None, previous)

    payload = figure.to_plotly_json()
    operations = payload["operations"]
    assigned = [
        op
        for op in operations
        if op.get("operation") == "Assign" and op.get("location") == ["layout", "images", 0]
    ]
    assert assigned
    assert assigned[0]["params"]["value"]["source"]


def _circles(shapes):
    return [shape for shape in shapes if shape["type"] == "circle"]


def test_selected_robot_is_marked_with_a_yellow_circle_and_goal():
    layout = _layout()
    figure = build_figure(layout, _state(), selected_id=0)
    shapes = figure["layout"]["shapes"]

    assert all(shape["type"] != "rect" for shape in shapes)
    circles = _circles(shapes)
    assert len(circles) == 2
    selection, goal = circles
    assert selection["line"]["color"] == "#f5c400"
    assert selection["x0"] == 1.0 - 0.58
    assert selection["y0"] == 1.0 - 0.58
    assert goal["line"]["color"] == "#f5c400"
    assert goal["x0"] == 3.0 - 0.42
    assert goal["y0"] == 3.0 - 0.42


def test_unselected_map_does_not_show_robot_goals():
    figure = build_figure(_layout(), _state())
    assert figure["layout"]["shapes"] == []


def test_goal_change_updates_shapes_when_the_robot_stays_put():
    layout = _layout()
    first = _state(destination=(3, 3))
    previous = view_signature(first, 0, storage_labels(layout, first))
    moved_goal = _state(destination=(0, 3))
    figure, signature = figure_update(layout, moved_goal, 0, previous)

    payload = figure.to_plotly_json()
    shape_ops = [
        op
        for op in payload["operations"]
        if op.get("location") == ["layout", "shapes"]
    ]
    assert shape_ops
    goal = shape_ops[0]["params"]["value"][1]
    assert goal["x0"] == 0.0 - 0.42
    assert goal["y0"] == 3.0 - 0.42
    assert signature["robots"][0][4] == [0.0, 3.0]
