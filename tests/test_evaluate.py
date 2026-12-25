from training.train.evaluate import evaluate


class _DummyEnv:
    max_robots = 10
    agent_view_size = 7


class _DummyModel:
    def eval(self):
        return self


def test_evaluate_records_zero_metrics_when_no_delivery_finishes(monkeypatch):
    monkeypatch.setattr(
        "training.train.evaluate.run_simulation",
        lambda model, env, render=False: (88.0, 0.0),
    )

    results = evaluate(num_simulations=3, env=_DummyEnv(), model=_DummyModel())

    assert results["delivery_times"] == [0.0, 0.0, 0.0]
    assert results["avg_delivery_time"] == 0.0
    assert results["robot_throughput_per_100ticks"] == 0.0
    assert results["movement_efficiency"] == 0.0
    assert results["avg_manhattan_delivery_time"] == 88.0


def test_evaluate_keeps_throughput_when_deliveries_finish(monkeypatch):
    monkeypatch.setattr(
        "training.train.evaluate.run_simulation",
        lambda model, env, render=False: (80.0, 100.0),
    )

    results = evaluate(num_simulations=2, env=_DummyEnv(), model=_DummyModel())

    assert results["avg_delivery_time"] == 100.0
    assert results["robot_throughput_per_100ticks"] == 10.0
    assert results["movement_efficiency"] == 1.25
