from collections import deque
from typing import TYPE_CHECKING

from orders.task import Task
from utils.enums import TaskStatus, TaskType
from warehouse.container import Container

if TYPE_CHECKING:
    from robots.robot_manager import RobotManager


class TaskManager:
    def __init__(self, robot_manager: "RobotManager"):
        self._robot_manager = robot_manager
        self._tasks: dict[int, Task] = {}
        self._queued_tasks: deque[Task] = deque()
        self._next_task_id = 1

    def create_task(
        self, container: Container, task_type: TaskType, tick: int = 0
    ) -> Task:
        task = Task(
            id=self._next_task_id,
            container=container,
            task_type=task_type,
            created_tick=tick,
        )
        self._next_task_id += 1
        self._tasks[task.id] = task
        return task

    def queue_task(self, task: Task) -> None:
        self._queued_tasks.append(task)

    def has_task_queued(self) -> bool:
        return len(self._queued_tasks) > 0

    def get_task(self, task_id: int) -> Task | None:
        return self._tasks.get(task_id)

    def get_all_tasks(self) -> list[Task]:
        return list(self._tasks.values())

    def is_task_completed(self, task_id: int) -> bool:
        task = self._tasks.get(task_id)
        return task is not None and task.is_completed()

    def cancel_task(self, task_id: int, tick: int) -> bool:
        """
        True  -> task never started, caller must release its reservations
        False -> task is finished or a robot is handling it (robot releases them)
        """
        task = self._tasks.get(task_id)
        if task is None or task.is_finished():
            return False
        if task.status == TaskStatus.IN_PROGRESS:
            self._robot_manager.extract_robot(task)
            return False
        if task in self._queued_tasks:
            self._queued_tasks.remove(task)
        task.cancel(tick)
        return True

    def execute_tick(self, tick: int) -> None:
        while self._queued_tasks:
            task = self._queued_tasks[0]
            if self._robot_manager.try_deploy_robot(task, tick) is None:
                break
            self._queued_tasks.popleft()
