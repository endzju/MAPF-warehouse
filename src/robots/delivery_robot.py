from orders.task_manager import Task
from simulation.config_manager import config_manager
from utils.enums import RobotStatus
from warehouse.warehouse import Warehouse
from warehouse.warehouse_map import Container


class DeliveryRobot:
    def __init__(self, id: int, warehouse: Warehouse):
        self._id = id
        self._warehouse = warehouse
        self._pos = None
        self._next_pos = None
        self._status = None
        self._container = None
        self._destination = None
        self._task: Task = None
        self._is_autonomous = False
        self._next_decision_delay = 0.0

    @property
    def pos(self) -> tuple[int, int]:
        return self._pos

    @property
    def status(self) -> RobotStatus:
        return self._status

    @property
    def task(self) -> Task:
        return self._task

    def has_task_container(self):
        return self._task._container == self._container

    def has_container(self):
        return self._container is not None

    def set_destination(self, destination: tuple[int, int]) -> None:
        self._status = RobotStatus.MOVING
        self._destination = destination

    def set_container(self, container: Container):
        self._status = RobotStatus.MOVING
        self._container = container

    def pop_container(self) -> Container:
        container = self._container
        self._container = None
        return container

    def start_leaving(self) -> None:
        self._status = RobotStatus.LEAVING
        self._next_decision_delay = config_manager.leaving_time

    def start_entering(self) -> None:
        self._status = RobotStatus.ENTERING
        self._next_decision_delay = config_manager.entering_time

    def start_picking(self) -> None:
        self._status = RobotStatus.PICKING
        self._next_decision_delay = config_manager.base_shelf_interaction_time
        self._next_decision_delay += (
            self._warehouse.get_storage_cell_capacity()
            * config_manager.per_level_shelf_interaction_time
        )

    def start_dropping(self) -> None:
        self._status = RobotStatus.DROPPING
        self._next_decision_delay = config_manager.base_shelf_interaction_time
        self._next_decision_delay += (
            self._warehouse.get_storage_cell_capacity()
        ) * config_manager.per_level_shelf_interaction_time

    def start_next_move(self, next_pos: tuple[int, int]):
        if self._next_pos is not None:
            raise ValueError("Next move already set")
        self._next_pos = next_pos
        self._next_decision_delay = config_manager.moving_time

    def start_waiting(self) -> None:
        self._status = RobotStatus.WAITING
        self._next_decision_delay = config_manager.waiting_time

    def execute_move(self) -> None:
        if (
            self._next_pos is not None
            and self._status == RobotStatus.MOVING
            or self._status == RobotStatus.WAITING
        ):
            self._pos = self._next_pos

    def get_position(self) -> tuple[int, int]:
        return self._pos

    def is_carrying_container(self) -> bool:
        return self._container is not None

    def is_interacting(self) -> bool:
        return self._next_decision_delay > 0.0001 and (
            self._status == RobotStatus.DROPPING
            or self._status == RobotStatus.PICKING
            or self._status == RobotStatus.ENTERING
            or self._status == RobotStatus.LEAVING
        )

    def is_moving(self):
        return self._next_decision_delay > 0.0001 and (
            self._status == RobotStatus.MOVING or self._status == RobotStatus.WAITING
        )

    def execute_tick(self) -> None:
        self._next_decision_delay = max(0, self._next_decision_delay - 0.1)

    def moved_to_destination(self) -> bool:
        return not self.is_moving() and self._pos == self._destination
