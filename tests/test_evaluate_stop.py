import time
from concurrent.futures import ProcessPoolExecutor

from training.train.evaluate import terminate_evaluation_pool


def _sleep_worker(_value):
    time.sleep(30)
    return True


def _wait_until(predicate, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition not reached")


def test_terminate_evaluation_pool_stops_busy_workers():
    executor = ProcessPoolExecutor(max_workers=2)
    try:
        futures = [executor.submit(_sleep_worker, index) for index in range(2)]
        _wait_until(lambda: bool(getattr(executor, "_processes", None)))
        processes = list(executor._processes.values())
        assert processes
        assert all(process.is_alive() for process in processes)
        terminate_evaluation_pool(executor)
        assert all(not process.is_alive() for process in processes)
        assert all(
            not future.done() or future.cancelled() or future.exception()
            for future in futures
        )
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
