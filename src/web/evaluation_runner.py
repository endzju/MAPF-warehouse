"""Background evaluation queue controlled by the Evaluation page."""

from __future__ import annotations

import threading
from copy import deepcopy

IDLE = "idle"
QUEUED = "queued"
RUNNING = "running"
STOPPING = "stopping"
STOPPED = "stopped"
FINISHED = "finished"
ERROR = "error"

_TERMINAL = {STOPPED, FINISHED, ERROR}
_ACTIVE = {RUNNING, STOPPING}

_lock = threading.Lock()
_jobs: list[dict] = []
_threads: dict[int, threading.Thread] = {}
_next_id = 1
_message = ""
_eval_fn = None


def snapshot() -> dict:
    with _lock:
        return _snapshot_unlocked()


def progress_text(completed: int, total: int) -> str:
    return f"{completed}/{total}"


def progress_percent(completed: int, total: int) -> int:
    if total <= 0:
        return 0
    return max(0, min(100, round(100 * completed / total)))


def start_evaluation(request: dict, eval_fn=None) -> dict:
    """Adds an evaluation request to the queue and starts it when idle."""
    global _next_id, _eval_fn, _message
    total = _task_total(request)
    with _lock:
        if eval_fn is not None:
            _eval_fn = eval_fn
        job = {
            "id": _next_id,
            "label": _job_label(request),
            "request": deepcopy(request),
            "status": QUEUED,
            "completed": 0,
            "total": total,
            "message": "Queued",
            "stop": threading.Event(),
        }
        _next_id += 1
        _jobs.append(job)
        _set_message_unlocked()
        queued = _public_job(job)
    _pump()
    return queued


def set_idle_message(message: str) -> None:
    global _message
    with _lock:
        if any(job["status"] in _ACTIVE or job["status"] == QUEUED for job in _jobs):
            return
        _message = message


def stop_job(job_id: int) -> None:
    with _lock:
        job = _job_unlocked(int(job_id))
        if job is None:
            return
        if job["status"] == QUEUED:
            job["status"] = STOPPED
            job["message"] = "Stopped"
        elif job["status"] == RUNNING:
            job["status"] = STOPPING
            job["message"] = "Stopping"
            job["stop"].set()
    _refresh_message()


def clear_jobs(status: str) -> None:
    global _message
    if status not in {STOPPED, FINISHED}:
        return
    with _lock:
        kept = []
        for job in _jobs:
            if job["status"] == status:
                _threads.pop(job["id"], None)
                continue
            kept.append(job)
        _jobs[:] = kept
        if not _jobs:
            _message = ""
        else:
            _set_message_unlocked()


def reset_evaluation_state() -> None:
    global _jobs, _threads, _next_id, _message, _eval_fn
    with _lock:
        for job in _jobs:
            job["stop"].set()
        threads = list(_threads.values())
    for thread in threads:
        if thread.is_alive():
            thread.join(timeout=5)
    with _lock:
        _jobs = []
        _threads = {}
        _next_id = 1
        _message = ""
        _eval_fn = None


def _job_label(request: dict) -> str:
    models = request.get("models") or []
    if len(models) == 1:
        return models[0]["full_name"]
    return f"{len(models)} models"


def _task_total(request: dict) -> int:
    import json
    from pathlib import Path

    eval_root = Path(__file__).resolve().parents[1] / "training" / "data" / "eval"
    robot_counts = list(request["robot_counts"])
    total = 0
    for model in request["models"]:
        data_path = eval_root / model["folder"] / f"{Path(model['file']).stem}.json"
        if not data_path.exists():
            total += len(robot_counts)
            continue
        with open(data_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        done = {int(key) for key in data}
        total += sum(1 for count in robot_counts if count not in done)
    return total


def _model_config(model: dict):
    from robots.decision_manager import DecisionManager

    manager = DecisionManager(
        network_folder=model["folder"],
        network_file=model["file"],
    )
    return manager.model_config


def _snapshot_unlocked() -> dict:
    jobs = [_public_job(job) for job in _jobs]
    running = sum(1 for job in _jobs if job["status"] in _ACTIVE)
    queued = sum(1 for job in _jobs if job["status"] == QUEUED)
    counted = [job for job in _jobs if job["status"] != STOPPED]
    completed = sum(job["completed"] for job in counted)
    total = sum(job["total"] for job in counted)
    if not _jobs:
        status = IDLE
    elif running:
        status = RUNNING
    elif queued:
        status = QUEUED
    else:
        status = _jobs[-1]["status"]
    return {
        "status": status,
        "completed": completed,
        "total": total,
        "message": _message,
        "jobs": jobs,
        "running": running,
        "queued": queued,
    }


def _public_job(job: dict) -> dict:
    return {
        "id": job["id"],
        "label": job["label"],
        "status": job["status"],
        "completed": job["completed"],
        "total": job["total"],
        "message": job["message"],
    }


def _job_unlocked(job_id: int) -> dict | None:
    for job in _jobs:
        if job["id"] == job_id:
            return job
    return None


def _pump() -> None:
    with _lock:
        if any(job["status"] in _ACTIVE for job in _jobs):
            return
        nxt = next((job for job in _jobs if job["status"] == QUEUED), None)
        if nxt is None:
            return
        nxt["status"] = RUNNING
        nxt["message"] = "Evaluating"
        job_id = nxt["id"]
        request = deepcopy(nxt["request"])
        eval_fn = _eval_fn or _run_evaluation
        thread = threading.Thread(
            target=_run_job,
            args=(job_id, request, eval_fn),
            daemon=True,
        )
        _threads[job_id] = thread
        _set_message_unlocked()
    thread.start()


def _run_job(job_id: int, request: dict, eval_fn) -> None:
    try:
        eval_fn(request, job_id)
        with _lock:
            job = _job_unlocked(job_id)
            if job is None:
                return
            if job["stop"].is_set() or job["status"] == STOPPING:
                job["status"] = STOPPED
                job["message"] = "Stopped"
            else:
                job["status"] = FINISHED
                job["completed"] = job["total"]
                job["message"] = "Finished"
            _set_message_unlocked()
    except Exception as exc:
        with _lock:
            job = _job_unlocked(job_id)
            if job is not None:
                job["status"] = ERROR
                job["message"] = str(exc)
                _set_message_unlocked()
    finally:
        _pump()


def _run_evaluation(request: dict, job_id: int) -> None:
    from training.train.evaluate import run_evaluation

    configs = [_model_config(model) for model in request["models"]]

    def on_progress(completed: int, total: int) -> None:
        _set_progress(job_id, completed, total)

    def should_stop() -> bool:
        with _lock:
            job = _job_unlocked(job_id)
            return bool(job and job["stop"].is_set())

    run_evaluation(
        model_configs=configs,
        eval_robot_list=request["robot_counts"],
        num_simulations=request["simulations"],
        num_processes=request["cpu_processes"],
        on_progress=on_progress,
        should_stop=should_stop,
    )


def _set_progress(job_id: int, completed: int, total: int) -> None:
    with _lock:
        job = _job_unlocked(job_id)
        if job is None:
            return
        job["completed"] = completed
        job["total"] = total


def _refresh_message() -> None:
    with _lock:
        _set_message_unlocked()


def _set_message_unlocked() -> None:
    global _message
    if not _jobs:
        _message = ""
        return
    if any(job["status"] == RUNNING for job in _jobs):
        _message = "Evaluating"
        return
    if any(job["status"] == QUEUED for job in _jobs):
        _message = "Queued"
        return
    if all(job["status"] == FINISHED for job in _jobs):
        _message = "Finished"
        return
    if any(job["status"] == ERROR for job in _jobs):
        errors = [job["message"] for job in _jobs if job["status"] == ERROR]
        _message = errors[-1]
        return
    if any(job["status"] == STOPPED for job in _jobs):
        _message = "Stopped"
        return
    _message = _jobs[-1]["message"]
