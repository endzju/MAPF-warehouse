import time

import pytest

from web.evaluation_runner import (
    FINISHED,
    QUEUED,
    RUNNING,
    STOPPED,
    progress_percent,
    progress_text,
    reset_evaluation_state,
    snapshot,
    start_evaluation,
    stop_job,
)


@pytest.fixture(autouse=True)
def _clean_runner():
    reset_evaluation_state()
    yield
    reset_evaluation_state()


def _request(**overrides):
    values = {
        "models": [
            {
                "id": "MLP_256/demo.pth",
                "full_name": "MLP_256_demo",
                "folder": "MLP_256",
                "file": "demo.pth",
            }
        ],
        "simulations": 1,
        "robot_counts": [10],
        "cpu_processes": 1,
    }
    values.update(overrides)
    return values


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


def test_evaluations_are_queued_one_at_a_time():
    started = []
    release = {"go": False}

    def fake_eval(request, job_id):
        started.append(job_id)
        deadline = time.time() + 2
        while time.time() < deadline and not release["go"]:
            time.sleep(0.02)

    start_evaluation(_request(), eval_fn=fake_eval)
    _wait_until(lambda: snapshot()["running"] == 1)
    start_evaluation(_request(simulations=2), eval_fn=fake_eval)
    current = snapshot()
    assert current["queued"] == 1
    assert current["message"] == "Evaluating"
    assert [job["status"] for job in current["jobs"]] == [RUNNING, QUEUED]
    release["go"] = True
    _wait_until(lambda: all(job["status"] == FINISHED for job in snapshot()["jobs"]))
    assert started == [1, 2]


def test_stop_queued_evaluation_skips_the_job():
    release = {"go": False}

    def fake_eval(request, job_id):
        deadline = time.time() + 2
        while time.time() < deadline and not release["go"]:
            time.sleep(0.02)

    start_evaluation(_request(), eval_fn=fake_eval)
    _wait_until(lambda: snapshot()["running"] == 1)
    queued = start_evaluation(_request(simulations=2), eval_fn=fake_eval)
    stop_job(queued["id"])
    assert snapshot()["jobs"][1]["status"] == STOPPED
    release["go"] = True
    _wait_until(lambda: snapshot()["jobs"][0]["status"] == FINISHED)
    assert snapshot()["jobs"][1]["status"] == STOPPED
