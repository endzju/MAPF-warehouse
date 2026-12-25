from web.training_form import (
    ENV_DEFAULTS,
    add_block,
    add_cnn_layer,
    add_mlp_layer,
    can_add,
    empty_architecture,
    hidden_layers_from_architecture,
    remove_block,
    remove_cnn_layer,
    remove_mlp_layer,
    with_layer_values,
)


def test_training_defaults_match_the_form():
    assert ENV_DEFAULTS["step_limit"] == 4000
    assert ENV_DEFAULTS["max_robots"] == 60
    assert ENV_DEFAULTS["num_tasks"] == 300
    assert ENV_DEFAULTS["batch_size"] == 16384
    assert ENV_DEFAULTS["num_batches"] == 100
    assert ENV_DEFAULTS["buffer_length"] == 500000
    assert ENV_DEFAULTS["target_update_interval"] == 10
    assert ENV_DEFAULTS["gamma"] == 0.95
    assert ENV_DEFAULTS["num_episodes"] == 1000
    assert ENV_DEFAULTS["epsilon_min"] == 0.01
    assert ENV_DEFAULTS["epsilon_decay"] == 0.995
    assert ENV_DEFAULTS["suffix"] == ""
    assert ENV_DEFAULTS["evaluate_after_training"] is True


def test_architecture_allows_one_mlp_one_cnn_or_one_gnn():
    architecture = empty_architecture()
    assert can_add(architecture, "mlp")
    assert can_add(architecture, "cnn")
    assert can_add(architecture, "cnn_mlp")
    assert can_add(architecture, "gnn")

    mlp = add_block(architecture, "mlp")
    assert mlp["mlp"] is True
    assert mlp["mlp_layers"] == [256]
    assert can_add(mlp, "cnn")
    assert not can_add(mlp, "mlp")
    assert not can_add(mlp, "gnn")

    cnn_mlp = add_block(mlp, "cnn")
    assert cnn_mlp["cnn"] is True
    assert cnn_mlp["cnn_layers"] == [{"kernel": 3, "channels": 16, "padding": 1}]
    assert not can_add(cnn_mlp, "cnn")
    assert not can_add(cnn_mlp, "mlp")

    gnn = add_block(architecture, "gnn")
    assert gnn["gnn"] is True
    assert gnn["gnn_config"]["cnn_layers"] == [
        {"kernel": 3, "channels": 16, "padding": 1}
    ]
    assert not can_add(gnn, "mlp")
    assert not can_add(gnn, "cnn")
    assert not can_add(gnn, "cnn_mlp")


def test_cnn_and_mlp_layers_can_be_added_and_removed():
    architecture = add_block(empty_architecture(), "cnn_mlp")
    architecture = add_cnn_layer(architecture)
    architecture = add_mlp_layer(architecture)
    architecture = with_layer_values(
        architecture,
        mlp_layers=[128, 64],
        cnn_kernels=[5, 3],
        cnn_channels=[32, 16],
        cnn_paddings=[2, 1],
    )
    assert architecture["cnn_layers"] == [
        {"kernel": 5, "channels": 32, "padding": 2},
        {"kernel": 3, "channels": 16, "padding": 1},
    ]
    assert architecture["mlp_layers"] == [128, 64]

    architecture = remove_cnn_layer(architecture, 0)
    architecture = remove_mlp_layer(architecture, 1)
    assert architecture["cnn_layers"] == [{"kernel": 3, "channels": 16, "padding": 1}]
    assert architecture["mlp_layers"] == [128]

    architecture = remove_cnn_layer(architecture, 0)
    architecture = remove_mlp_layer(architecture, 0)
    assert len(architecture["cnn_layers"]) == 1
    assert len(architecture["mlp_layers"]) == 1

    architecture = remove_block(architecture, "cnn")
    architecture = remove_block(architecture, "mlp")
    assert architecture["cnn"] is False
    assert architecture["mlp"] is False


def test_hidden_layers_follow_the_built_architecture():
    mlp = add_block(empty_architecture(), "mlp")
    kind, hidden = hidden_layers_from_architecture(mlp)
    assert kind == "mlp"
    assert hidden == {"mlp_layers": [256]}

    cnn = add_block(empty_architecture(), "cnn")
    kind, hidden = hidden_layers_from_architecture(cnn)
    assert kind == "cnn"
    assert hidden["cnn_layers"] == [(3, 16, 1)]
    assert hidden["mlp_layers"] == []

    cnn_mlp = add_block(empty_architecture(), "cnn_mlp")
    kind, hidden = hidden_layers_from_architecture(cnn_mlp)
    assert kind == "cnn"
    assert hidden["mlp_layers"] == [256]

    gnn = add_block(empty_architecture(), "gnn")
    kind, hidden = hidden_layers_from_architecture(gnn)
    assert kind == "gnn"
    assert hidden["cnn_layers"] == [(3, 16, 1)]
    assert hidden["central_mlp"] == [256]
    assert hidden["neighbor_mlp"] == [256]
    assert hidden["num_heads"] == 4
