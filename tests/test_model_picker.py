from web.model_picker import _toggle_open_folder, folder_groups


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
    {
        "id": "MLP_512/c.pth",
        "full_name": "MLP_512_c",
        "folder": "MLP_512",
        "file": "c.pth",
    },
]


def _collect_ids(node, found: list) -> None:
    if isinstance(node, list):
        for child in node:
            _collect_ids(child, found)
        return
    if not hasattr(node, "to_plotly_json"):
        return
    payload = node.to_plotly_json()
    props = payload.get("props") or {}
    component_id = props.get("id")
    if component_id is not None:
        found.append(component_id)
    _collect_ids(props.get("children"), found)


def test_plots_folder_groups_skip_model_rows_until_a_folder_opens():
    collapsed = folder_groups(
        "plot", MODELS, [], query="", training_plots=True, open_folders=[]
    )
    collapsed_ids = []
    _collect_ids(collapsed, collapsed_ids)
    assert not any(
        isinstance(component_id, dict) and component_id.get("type") == "plot-model-check"
        for component_id in collapsed_ids
    )
    assert not any(
        isinstance(component_id, dict)
        and component_id.get("type") == "plot-training-show"
        for component_id in collapsed_ids
    )

    opened = folder_groups(
        "plot",
        MODELS,
        ["MLP_256/a.pth"],
        query="",
        training_plots=True,
        open_folders=["MLP_256"],
    )
    opened_ids = []
    _collect_ids(opened, opened_ids)
    checks = [
        component_id["index"]
        for component_id in opened_ids
        if isinstance(component_id, dict) and component_id.get("type") == "plot-model-check"
    ]
    buttons = [
        component_id["index"]
        for component_id in opened_ids
        if isinstance(component_id, dict)
        and component_id.get("type") == "plot-training-show"
    ]
    assert checks == ["MLP_256/a.pth", "MLP_256/b.pth"]
    assert buttons == ["MLP_256/a.pth", "MLP_256/b.pth"]


def test_evaluation_folder_groups_keep_folder_checklists():
    groups = folder_groups("eval", MODELS, [], query="")
    ids = []
    _collect_ids(groups, ids)
    folders = [
        component_id["index"]
        for component_id in ids
        if isinstance(component_id, dict) and component_id.get("type") == "eval-folder-list"
    ]
    assert folders == ["MLP_256", "MLP_512"]


def test_toggle_open_folder_opens_and_closes_one_folder():
    assert _toggle_open_folder([], "MLP_256") == ["MLP_256"]
    assert _toggle_open_folder(["MLP_256", "MLP_512"], "MLP_256") == ["MLP_512"]
