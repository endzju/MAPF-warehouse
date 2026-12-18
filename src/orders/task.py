from utils.enums import TaskStatus, TaskType
from warehouse.container import Container


class Task:
    """A single container to bring into (STORE) or out of (RETRIEVE) the warehouse.

    The storage cell is chosen when a robot is deployed, since stacks change
    while the task waits in the queue.
    """

    def __init__(
        self,
        id: int,
        container: Container,
        task_type: TaskType,
        created_tick: int = 0,
    ):
        self._id = id
        self._container = container
        self._task_type = task_type
        self._status = TaskStatus.QUEUED
        self._robot_id: int | None = None
        self._created_tick = created_tick
        self._started_tick: int | None = None
        self._finished_tick: int | None = None

    @property
    def id(self) -> int:
        return self._id

    @property
    def container(self) -> Container:
        return self._container

    @property
    def task_type(self) -> TaskType:
        return self._task_type

    @property
    def status(self) -> TaskStatus:
        return self._status

    @property
    def robot_id(self) -> int | None:
        return self._robot_id

    @property
    def created_tick(self) -> int:
        return self._created_tick

    @property
    def started_tick(self) -> int | None:
        return self._started_tick

    @property
    def finished_tick(self) -> int | None:
        return self._finished_tick

    def start(self, robot_id: int, tick: int) -> None:
        if self._status != TaskStatus.QUEUED:
            raise ValueError(f"Task {self._id} can't be started, it is {self._status}")
        self._status = TaskStatus.IN_PROGRESS
        self._robot_id = robot_id
        self._started_tick = tick

    def complete(self, tick: int) -> None:
        if self.is_finished():
            return
        self._status = TaskStatus.COMPLETED
        self._finished_tick = tick

    def cancel(self, tick: int) -> None:
        if self.is_finished():
            return
        self._status = TaskStatus.CANCELED
        self._finished_tick = tick

    def is_completed(self) -> bool:
        return self._status == TaskStatus.COMPLETED

    def is_canceled(self) -> bool:
        return self._status == TaskStatus.CANCELED

    def is_finished(self) -> bool:
        return self.is_completed() or self.is_canceled()

    def to_dict(self) -> dict:
        return {
            "id": self._id,
            "container": self._container.to_dict(),
            "task_type": self._task_type,
            "status": self._status,
            "robot_id": self._robot_id,
            "created_tick": self._created_tick,
            "started_tick": self._started_tick,
            "finished_tick": self._finished_tick,
        }

    def __repr__(self) -> str:
        return (
            f"Task(id={self._id}, type={self._task_type}, "
            f"container={self._container!r}, status={self._status})"
        )
