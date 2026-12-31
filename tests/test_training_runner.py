import time

import pytest

from web.training_form import (
    add_block,
    empty_architecture,
    parse_training_request,
    warehouse_training_layout,
)
from web.training_runner import (
    FINISHED,
    QUEUED,
    RUNNING,
    STOPPED,
    clear_jobs,
    job_label,
    network_progress,
    progress_percent,
    progress_text,
    reset_training_state,
    set_max_concurrent,
    snapshot,
    start_training,
    stop_job,
    stop_requested,
)


@pytest.fixture(autouse=True)
def _clean_runner():
    reset_training_state()
    yield
    reset_training_state()


def _request(**overrides):
    values = {
        "architecture": add_block(empty_architecture(), "mlp"),
        "warehouse": "small.json",
        "step_limit": 20,
        "max_robots": 2,
        "num_tasks": 2,
        "batch_size": 8,
        "num_batches": 1,
        "buffer_length": 32,
        "target_update_interval": 1,
        "gamma": 0.95,
        "num_episodes": 2,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.995,
        "suffix": "",
        "evaluate": [],
    }
    values.update(overrides)
    return parse_training_request(values)


def _wait_until(predicate, timeout=2):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


def test_progress_text_uses_completed_over_total():
    assert progress_text(1, 2) == "1/2"
    assert progress_percent(1, 2) == 50
    assert progress_percent(0, 0) == 0


def test_network_progress_counts_finished_networks_without_stopped():
    jobs = [
        {"status": FINISHED},
        {"status": RUNNING},
        {"status": QUEUED},
        {"status": STOPPED},
    ]
    assert network_progress(jobs) == (1, 3)
    assert network_progress([{"status": STOPPED}]) == (0, 0)


def test_parse_training_request_reads_the_form():
    request = _request()
    assert request["model_kind"] == "mlp"
    assert request["hidden_layers"]["mlp_layers"] == [256]
    assert request["num_episodes"] == 2
    assert request["warehouse"]["grid_size"] == (8, 8)
    assert request["evaluate_after_training"] is False
    assert job_label(request) == "MLP_256_v7_r2_u1_l32_s8_b1_g0950_t20_d0995"
    assert job_label(_request(suffix="queue1")).endswith("_queue1")


def test_parse_training_request_requires_an_architecture():
    with pytest.raises(ValueError, match="architecture"):
        _request(architecture=empty_architecture())


def test_warehouse_layout_loads_small_map_depots():
    layout = warehouse_training_layout("small.json")
    assert layout["grid_size"] == (8, 8)
    assert len(layout["input_depots"]) == 2
    assert len(layout["output_depots"]) == 2


def test_start_and_stop_update_progress():
    def fake_train(request, job_id):
        total = request["num_episodes"]
        for episode in range(1, total + 1):
            if stop_requested(job_id):
                return
            time.sleep(0.05)
            from web.training_runner import _set_progress

            _set_progress(job_id, episode, total)
            if episode == 1:
                time.sleep(0.2)

    job = start_training(_request(num_episodes=4), train_fn=fake_train)
    _wait_until(lambda: snapshot()["completed"] >= 1)
    assert snapshot()["status"] == RUNNING
    assert progress_text(snapshot()["completed"], snapshot()["total"]) == "1/4"

    stop_job(job["id"])
    _wait_until(lambda: snapshot()["status"] == STOPPED)
    assert snapshot()["completed"] >= 1


def test_finished_run_reaches_full_progress():
    def fake_train(request, job_id):
        from web.training_runner import _set_progress

        total = request["num_episodes"]
        for episode in range(1, total + 1):
            _set_progress(job_id, episode, total)

    start_training(_request(num_episodes=2), train_fn=fake_train)
    _wait_until(lambda: snapshot()["status"] == FINISHED)
    assert snapshot()["status"] == FINISHED
    assert progress_text(snapshot()["completed"], snapshot()["total"]) == "2/2"


def test_queue_runs_one_network_at_a_time_by_default():
    started = []

    def fake_train(request, job_id):
        started.append(job_id)
        time.sleep(0.15)

    start_training(_request(suffix="one"), train_fn=fake_train)
    start_training(_request(suffix="two"), train_fn=fake_train)
    _wait_until(lambda: snapshot()["running"] == 1)
    assert snapshot()["queued"] == 1
    assert snapshot()["jobs"][1]["status"] == QUEUED
    _wait_until(lambda: snapshot()["status"] == FINISHED and snapshot()["queued"] == 0)
    assert started == [1, 2]
    assert [job["status"] for job in snapshot()["jobs"]] == [FINISHED, FINISHED]


def test_max_concurrent_starts_two_networks_together():
    set_max_concurrent(2)
    running_together = {"value": False}

    def fake_train(request, job_id):
        time.sleep(0.05)
        if snapshot()["running"] == 2:
            running_together["value"] = True
        time.sleep(0.15)

    start_training(_request(suffix="one"), train_fn=fake_train)
    start_training(_request(suffix="two"), train_fn=fake_train)
    _wait_until(lambda: snapshot()["running"] == 2)
    _wait_until(lambda: all(job["status"] == FINISHED for job in snapshot()["jobs"]))
    assert running_together["value"] is True
    assert snapshot()["max_concurrent"] == 2


def test_stop_job_cancels_only_that_network():
    def fake_train(request, job_id):
        while not stop_requested(job_id):
            time.sleep(0.02)

    running = start_training(_request(suffix="one"), train_fn=fake_train)
    queued = start_training(_request(suffix="two"), train_fn=fake_train)
    _wait_until(lambda: snapshot()["running"] == 1 and snapshot()["queued"] == 1)

    stop_job(queued["id"])
    _wait_until(lambda: snapshot()["jobs"][1]["status"] == STOPPED)
    assert snapshot()["jobs"][0]["status"] == RUNNING
    assert snapshot()["running"] == 1

    stop_job(running["id"])
    _wait_until(lambda: snapshot()["jobs"][0]["status"] == STOPPED)
    assert snapshot()["queued"] == 0
    assert snapshot()["running"] == 0


def test_start_training_allows_large_gat_buffer():
    architecture = add_block(empty_architecture(), "gnn")

    def fake_train(request, job_id):
        from web.training_runner import _set_progress

        _set_progress(job_id, request["num_episodes"], request["num_episodes"])

    job = start_training(
        _request(
            architecture=architecture,
            max_robots=60,
            buffer_length=128000,
            batch_size=16384,
        ),
        train_fn=fake_train,
    )
    assert job["status"] in {QUEUED, RUNNING, FINISHED}
    warning = snapshot()["memory_warning"]
    assert warning.startswith("Warning:")
    assert "RAM" in warning
    assert "VRAM" in warning
    _wait_until(lambda: snapshot()["jobs"][0]["status"] == FINISHED)


def test_clear_stopped_and_finished_remove_only_those_jobs():
    def fake_train(request, job_id):
        if request["suffix"] == "stop-me":
            while not stop_requested(job_id):
                time.sleep(0.02)
            return
        from web.training_runner import _set_progress

        _set_progress(job_id, request["num_episodes"], request["num_episodes"])

    stopped = start_training(_request(suffix="stop-me"), train_fn=fake_train)
    finished = start_training(_request(suffix="done"), train_fn=fake_train)
    _wait_until(lambda: snapshot()["jobs"][0]["status"] == RUNNING)
    stop_job(stopped["id"])
    _wait_until(
        lambda: snapshot()["jobs"][0]["status"] == STOPPED
        and snapshot()["jobs"][1]["status"] == FINISHED
    )

    clear_jobs(STOPPED)
    remaining = snapshot()["jobs"]
    assert [job["id"] for job in remaining] == [finished["id"]]
    assert remaining[0]["status"] == FINISHED

    clear_jobs(FINISHED)
    assert snapshot()["jobs"] == []
    assert snapshot()["message"] == ""
