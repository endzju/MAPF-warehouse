from utils.enums import TaskType
from warehouse.warehouse_map import Container


class Task:
    def __init__(
        self,
        id: int,
        container: Container,
        source: tuple[int, int],
        destination: tuple[int, int],
        task_type: TaskType,
    ):
        self._id = id
        self._container = container
        self._source = source
        self._destination = destination
        self._completed = False
        self._task_type = task_type

    @property
    def source(self) -> tuple[int, int]:
        return self._source

    @property
    def destination(self) -> tuple[int, int]:
        return self._destination

    @property
    def container(self) -> Container:
        return self._container

    @property
    def task_type(self) -> TaskType:
        return self._task_type

    def complete(self, callback: callable | None) -> None:
        if self._completed:
            return
        self._completed = True
        if callback is not None:
            callback()

    def is_completed(self):
        return self._completed
