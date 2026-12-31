"""Background training queue controlled by the Training page."""

from __future__ import annotations

import atexit
import multiprocessing as mp
import queue
import threading
import time
from copy import deepcopy
from inspect import signature

IDLE = "idle"
QUEUED = "queued"
RUNNING = "running"
STOPPING = "stopping"
STOPPED = "stopped"
FINISHED = "finished"
ERROR = "error"

_EVAL_SIMULATIONS = 3
_TERMINAL = {STOPPED, FINISHED, ERROR}
_ACTIVE = {RUNNING, STOPPING}

_STOP_GRACE_SECONDS = 30.0

_lock = threading.Lock()
_jobs: list[dict] = []
_threads: dict[int, threading.Thread] = {}
_processes: dict[int, mp.Process] = {}
_next_id = 1
_max_concurrent = 1
_message = ""
_memory_warning = ""
_train_fn = None


def snapshot() -> dict:
    with _lock:
        return _snapshot_unlocked()


def progress_text(completed: int, total: int) -> str:
    return f"{completed}/{total}"


def progress_percent(completed: int, total: int) -> int:
    if total <= 0:
        return 0
    return max(0, min(100, round(100 * completed / total)))


def network_progress(jobs: list[dict]) -> tuple[int, int]:
    """Finished networks over networks still in the run, excluding stopped jobs."""
    counted = [job for job in jobs if job["status"] != STOPPED]
    completed = sum(1 for job in counted if job["status"] == FINISHED)
    return completed, len(counted)


def is_busy(status: str | None = None) -> bool:
    if status is not None:
        return status in _ACTIVE or status == QUEUED
    current = snapshot()
    return current["running"] > 0 or current["queued"] > 0


def stop_requested(job_id: int | None = None) -> bool:
    with _lock:
        if job_id is None:
            return any(job["stop"].is_set() for job in _jobs if job["status"] in _ACTIVE)
        job = _job_unlocked(job_id)
        return bool(job and job["stop"].is_set())


def job_label(request: dict) -> str:
    return _model_config_from_request(request, device_name="cpu").get_model_full_name()


def set_max_concurrent(value) -> int:
    global _max_concurrent
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Training Processes must be a whole number.") from exc
    if number < 1:
        raise ValueError("Training Processes must be at least 1.")
    with _lock:
        _max_concurrent = number
    _pump()
    return number


def start_training(request: dict, train_fn=None) -> dict:
    """Adds a training request to the queue and starts jobs up to the limit."""
    global _next_id, _train_fn, _message, _memory_warning
    from training.train.device_memory import training_memory_warning_for_request

    warning = training_memory_warning_for_request(request)
    with _lock:
        if train_fn is not None:
            _train_fn = train_fn
        job = {
            "id": _next_id,
            "label": job_label(request),
            "request": deepcopy(request),
            "status": QUEUED,
            "completed": 0,
            "total": int(request["num_episodes"]),
            "message": "Queued",
            "stop": threading.Event(),
        }
        _next_id += 1
        _jobs.append(job)
        _message = "Queued"
        _memory_warning = warning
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
    """Stops one queued or running network."""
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
    """Removes finished or stopped networks from the queue."""
    global _message
    if status not in {STOPPED, FINISHED}:
        return
    with _lock:
        kept = []
        for job in _jobs:
            if job["status"] == status:
                _threads.pop(job["id"], None)
                _processes.pop(job["id"], None)
                continue
            kept.append(job)
        _jobs[:] = kept
        if not _jobs:
            _message = ""
        else:
            _set_message_unlocked()


def stop_training() -> None:
    """Stops every queued and running network. Used by tests and cleanup."""
    with _lock:
        job_ids = [job["id"] for job in _jobs]
    for job_id in job_ids:
        stop_job(job_id)


def reset_training_state() -> None:
    """Clears runner state. Used by tests."""
    global _jobs, _threads, _processes, _next_id, _max_concurrent, _message, _memory_warning, _train_fn
    stop_training()
    threads = []
    processes = []
    with _lock:
        threads = list(_threads.values())
        processes = list(_processes.values())
    for thread in threads:
        if thread.is_alive():
            thread.join(timeout=5)
    _terminate_processes(processes)
    with _lock:
        _jobs = []
        _threads = {}
        _processes = {}
        _next_id = 1
        _max_concurrent = 1
        _message = ""
        _memory_warning = ""
        _train_fn = None


def _snapshot_unlocked() -> dict:
    jobs = [_public_job(job) for job in _jobs]
    running = sum(1 for job in _jobs if job["status"] in _ACTIVE)
    queued = sum(1 for job in _jobs if job["status"] == QUEUED)
    if len(_jobs) == 1:
        job = _jobs[0]
        status = job["status"]
        completed = job["completed"]
        total = job["total"]
    elif _jobs:
        status = RUNNING if running else (QUEUED if queued else _jobs[-1]["status"])
        completed = sum(1 for job in _jobs if job["status"] in _TERMINAL)
        total = len(_jobs)
    else:
        status = IDLE
        completed = 0
        total = 0
    return {
        "status": status,
        "completed": completed,
        "total": total,
        "message": _message,
        "memory_warning": _memory_warning,
        "jobs": jobs,
        "max_concurrent": _max_concurrent,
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
    to_start: list[tuple[dict, object]] = []
    with _lock:
        running = sum(1 for job in _jobs if job["status"] in _ACTIVE)
        worker = _train_fn or _run_training
        for job in _jobs:
            if running >= _max_concurrent:
                break
            if job["status"] != QUEUED:
                continue
            job["status"] = RUNNING
            job["message"] = "Training"
            job["stop"].clear()
            running += 1
            to_start.append((job, worker))
        if to_start:
            _set_message_unlocked()
    for job, worker in to_start:
        thread = threading.Thread(
            target=_run_job,
            args=(job["id"], worker),
            daemon=True,
            name=f"training-run-{job['id']}",
        )
        with _lock:
            _threads[job["id"]] = thread
        thread.start()


def _call_train(train_fn, request: dict, job_id: int) -> None:
    parameters = signature(train_fn).parameters
    accepts_job_id = len(parameters) >= 2 or any(
        param.kind == param.VAR_POSITIONAL for param in parameters.values()
    )
    if accepts_job_id:
        train_fn(request, job_id)
        return
    train_fn(request)


def _run_job(job_id: int, train_fn) -> None:
    with _lock:
        job = _job_unlocked(job_id)
        request = deepcopy(job["request"]) if job else None
    if request is None:
        return
    try:
        if train_fn is _run_training:
            _run_training_process(job_id, request)
        else:
            _call_train(train_fn, request, job_id)
        with _lock:
            job = _job_unlocked(job_id)
            if job is None:
                return
            stopped = job["stop"].is_set() or job["status"] == STOPPING
            if stopped:
                job["status"] = STOPPED
                job["message"] = "Stopped"
            elif job["status"] != ERROR:
                job["status"] = FINISHED
                job["completed"] = job["total"]
                job["message"] = "Finished"
    except Exception as exc:
        with _lock:
            job = _job_unlocked(job_id)
            if job is not None:
                if job["stop"].is_set() or job["status"] == STOPPING:
                    job["status"] = STOPPED
                    job["message"] = "Stopped"
                else:
                    job["status"] = ERROR
                    job["message"] = str(exc) or "Training failed."
    finally:
        with _lock:
            _processes.pop(job_id, None)
        _refresh_message()
        _pump()


def _set_progress(job_id: int, completed: int, total: int) -> None:
    with _lock:
        job = _job_unlocked(job_id)
        if job is None:
            return
        job["completed"] = completed
        job["total"] = total
        if job["status"] == RUNNING:
            job["message"] = "Training"
        _set_message_unlocked()


def _refresh_message() -> None:
    with _lock:
        _set_message_unlocked()


def _set_message_unlocked() -> None:
    global _message
    running = [job for job in _jobs if job["status"] in _ACTIVE]
    queued = [job for job in _jobs if job["status"] == QUEUED]
    if any(job["status"] == STOPPING for job in running) and not queued:
        _message = "Stopping"
        return
    if running and queued:
        _message = f"Training {len(running)}, queued {len(queued)}"
        return
    if running:
        evaluating = any(job["message"] == "Evaluating" for job in running)
        _message = "Evaluating" if evaluating and len(running) == 1 else "Training"
        return
    if queued:
        _message = "Queued"
        return
    if not _jobs:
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


def _model_config_from_request(request: dict, device_name: str | None = None):
    import torch

    from training.neural_networks.architectures.cnn import CNN
    from training.neural_networks.architectures.gat import GAT
    from training.neural_networks.architectures.mlp import MLP
    from training.neural_networks.model_config import ModelConfig

    model_classes = {"mlp": MLP, "cnn": CNN, "gnn": GAT}
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    warehouse = request["warehouse"]
    return ModelConfig(
        model_class=model_classes[request["model_kind"]],
        hidden_layers=request["hidden_layers"],
        device=torch.device(device_name),
        grid_size=warehouse["grid_size"],
        step_limit=request["step_limit"],
        num_robots=request["max_robots"],
        num_tasks=request["num_tasks"],
        suffix=request["suffix"],
        batch_size=request["batch_size"],
        num_batches=request["num_batches"],
        buffer_length=request["buffer_length"],
        target_update_interval=request["target_update_interval"],
        gamma=request["gamma"],
        num_episodes=request["num_episodes"],
        epsilon_min=request["epsilon_min"],
        epsilon_decay=request["epsilon_decay"],
    )


def _run_training(
    request: dict,
    job_id: int | None = None,
    should_stop=None,
    on_episode=None,
    on_evaluating=None,
) -> None:
    import torch

    from training.core.MultiRobotGridEnv import MultiRobotGridEnv
    from training.train.device_memory import release_cuda_memory
    from training.train.evaluate import evaluate
    from training.train.train import train

    warehouse = request["warehouse"]
    model_config = _model_config_from_request(request)
    env_params = model_config.get_env_params()
    env_params["obstacles"] = warehouse["obstacles"]
    if warehouse["input_depots"] is not None:
        env_params["input_depots"] = warehouse["input_depots"]
        env_params["output_depots"] = warehouse["output_depots"]
    env = MultiRobotGridEnv(**env_params, stuck_time=6)

    if should_stop is None:
        def should_stop() -> bool:
            return stop_requested(job_id)

    if on_episode is None:
        def on_episode(completed: int, total: int) -> None:
            _set_progress(job_id, completed, total)

    best_model = None
    try:
        train_results = train(
            env=env,
            model_config=model_config,
            verbose=1,
            plot=False,
            should_stop=should_stop,
            on_episode=on_episode,
            **model_config.get_train_params(),
        )
        best_model, _, _, _ = train_results
        if best_model is None:
            return
        model_path = model_config.get_model_path()
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_model.state_dict(), model_path)

        if request["evaluate_after_training"] and not should_stop():
            if on_evaluating is not None:
                on_evaluating()
            elif job_id is not None:
                with _lock:
                    job = _job_unlocked(job_id)
                    if job is not None and job["status"] == RUNNING:
                        job["message"] = "Evaluating"
                        _set_message_unlocked()
            eval_env = MultiRobotGridEnv(**env_params, stuck_time=6)
            evaluate(
                num_simulations=_EVAL_SIMULATIONS,
                env=eval_env,
                model=best_model,
            )
    finally:
        best_model = None
        release_cuda_memory()


def _training_child(request: dict, stop_event, result_queue) -> None:
    def should_stop() -> bool:
        return stop_event.is_set()

    def on_episode(completed: int, total: int) -> None:
        result_queue.put(("progress", completed, total))

    def on_evaluating() -> None:
        result_queue.put(("evaluating", None, None))

    try:
        _run_training(
            request,
            should_stop=should_stop,
            on_episode=on_episode,
            on_evaluating=on_evaluating,
        )
        result_queue.put(("done", None, None))
    except Exception as exc:
        result_queue.put(("error", str(exc) or "Training failed.", None))


def _drain_training_queue(job_id: int, result_queue) -> str | None:
    error = None
    while True:
        try:
            kind, first, second = result_queue.get_nowait()
        except queue.Empty:
            break
        if kind == "progress":
            _set_progress(job_id, int(first), int(second))
        elif kind == "evaluating":
            with _lock:
                job = _job_unlocked(job_id)
                if job is not None and job["status"] == RUNNING:
                    job["message"] = "Evaluating"
                    _set_message_unlocked()
        elif kind == "error":
            error = str(first) or "Training failed."
    return error


def _run_training_process(job_id: int, request: dict) -> None:
    ctx = mp.get_context("spawn")
    stop_event = ctx.Event()
    result_queue = ctx.Queue()
    process = ctx.Process(
        target=_training_child,
        args=(request, stop_event, result_queue),
        daemon=False,
        name=f"training-proc-{job_id}",
    )
    with _lock:
        _processes[job_id] = process
    process.start()
    stop_started = None
    error = None
    try:
        while process.is_alive():
            drained = _drain_training_queue(job_id, result_queue)
            if drained:
                error = drained
            if stop_requested(job_id):
                stop_event.set()
                if stop_started is None:
                    stop_started = time.monotonic()
                elif time.monotonic() - stop_started >= _STOP_GRACE_SECONDS:
                    process.terminate()
                    break
            process.join(timeout=0.2)
        process.join(timeout=2)
        drained = _drain_training_queue(job_id, result_queue)
        if drained:
            error = drained
        if process.is_alive():
            process.kill()
            process.join(timeout=2)
        if error:
            raise RuntimeError(error)
        if process.exitcode not in (0, None) and not stop_requested(job_id):
            raise RuntimeError("Training process exited unexpectedly.")
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join(timeout=1)


def _terminate_processes(processes: list) -> None:
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join(timeout=1)


def _shutdown_training_processes() -> None:
    with _lock:
        processes = list(_processes.values())
        for job in _jobs:
            job["stop"].set()
    _terminate_processes(processes)


atexit.register(_shutdown_training_processes)
