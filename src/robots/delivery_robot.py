from collections import deque

from orders.task import Task
from simulation.config_manager import config_manager
from utils.enums import GoalType, RobotStatus
from warehouse.container import Container

# Same as `stuck_time` used by MultiRobotGridEnv during training.
STUCK_WINDOW = 6


class DeliveryRobot:
    def __init__(self, id: int):
        self._id = id
        self._pos: tuple[int, int] | None = None
        self._next_pos: tuple[int, int] | None = None
        self._status = RobotStatus.INACTIVE
        self._container: Container | None = None
        self._destination: tuple[int, int] | None = None
        self._goal_type: GoalType | None = None
        self._pick_pos: tuple[int, int] | None = None
        self._reserved_drop_pos: tuple[int, int] | None = None
        self._task: Task | None = None
        self._busy_ticks = 0
        self._action_ticks = 0
        self._position_history: deque[tuple[int, int]] = deque(maxlen=STUCK_WINDOW)

    @property
    def id(self) -> int:
        return self._id

    @property
    def pos(self) -> tuple[int, int] | None:
        return self._pos

    @property
    def next_pos(self) -> tuple[int, int] | None:
        return self._next_pos

    @property
    def status(self) -> RobotStatus:
        return self._status

    @property
    def task(self) -> Task | None:
        return self._task

    @property
    def container(self) -> Container | None:
        return self._container

    @property
    def destination(self) -> tuple[int, int] | None:
        return self._destination

    @property
    def goal_type(self) -> GoalType | None:
        return self._goal_type

    @property
    def pick_pos(self) -> tuple[int, int] | None:
        """Last storage cell this robot was sent to pick from."""
        return self._pick_pos

    @property
    def reserved_drop_pos(self) -> tuple[int, int] | None:
        return self._reserved_drop_pos

    @property
    def action_progress(self) -> float:
        """Fraction of the current action that has been completed (0..1)."""
        if self._action_ticks == 0:
            return 1.0
        return 1 - self._busy_ticks / self._action_ticks

    def get_robot_positions(self) -> set[tuple[int, int]]:
        positions = set()
        if self._pos is not None:
            positions.add(self._pos)
        if self._next_pos is not None:
            positions.add(self._next_pos)
        return positions

    def is_active(self) -> bool:
        return self._status != RobotStatus.INACTIVE

    def is_busy(self) -> bool:
        return self._busy_ticks > 0

    def is_interacting(self) -> bool:
        return self.is_busy() and self._status in (
            RobotStatus.DROPPING,
            RobotStatus.PICKING,
            RobotStatus.ENTERING,
            RobotStatus.LEAVING,
        )

    def is_moving(self) -> bool:
        return self.is_busy() and self._status in (
            RobotStatus.MOVING,
            RobotStatus.WAITING,
        )

    def moved_to_destination(self) -> bool:
        return not self.is_busy() and self._pos == self._destination

    def has_container(self) -> bool:
        return self._container is not None

    def has_task_container(self) -> bool:
        return self._container is not None and self._container == self._task.container

    # Lifecycle

    def activate(
        self, pos: tuple[int, int], task: Task, container: Container | None
    ) -> None:
        if self.is_active():
            raise ValueError(f"Robot {self._id} is already active")
        self._pos = pos
        self._task = task
        self._container = container
        self._position_history.clear()
        self.start_entering()

    def deactivate(self) -> None:
        if self._reserved_drop_pos is not None:
            raise ValueError(f"Robot {self._id} still has a reserved drop position")
        self.__init__(self._id)

    # Goals and cargo

    def set_goal(self, destination: tuple[int, int] | None, goal_type: GoalType):
        self._destination = destination
        self._goal_type = goal_type
        if goal_type == GoalType.PICK and destination is not None:
            self._pick_pos = destination

    def reserve_drop_pos(self, pos: tuple[int, int]) -> None:
        self._reserved_drop_pos = pos

    def clear_reserved_drop_pos(self) -> tuple[int, int] | None:
        pos = self._reserved_drop_pos
        self._reserved_drop_pos = None
        return pos

    def set_container(self, container: Container) -> None:
        if self._container is not None:
            raise ValueError(f"Robot {self._id} already carries a container")
        self._container = container

    def pop_container(self) -> Container:
        if self._container is None:
            raise ValueError(f"Robot {self._id} doesn't carry a container")
        container = self._container
        self._container = None
        return container

    # Actions

    def _start_action(self, status: RobotStatus, seconds: float) -> None:
        self._status = status
        self._busy_ticks = config_manager.to_ticks(seconds)
        self._action_ticks = self._busy_ticks

    def start_entering(self) -> None:
        self._start_action(RobotStatus.ENTERING, config_manager.entering_time)

    def start_leaving(self) -> None:
        self._start_action(RobotStatus.LEAVING, config_manager.leaving_time)

    def _shelf_time(self, free_levels: int) -> float:
        return (
            config_manager.base_shelf_interaction_time
            + free_levels * config_manager.per_level_shelf_interaction_time
        )

    def start_picking(self, free_levels: int) -> None:
        self._start_action(RobotStatus.PICKING, self._shelf_time(free_levels))

    def start_dropping(self, free_levels: int) -> None:
        self._start_action(RobotStatus.DROPPING, self._shelf_time(free_levels))

    def start_next_move(self, next_pos: tuple[int, int]) -> None:
        if self._next_pos is not None:
            raise ValueError("Next move already set")
        self._next_pos = next_pos
        self._start_action(RobotStatus.MOVING, config_manager.moving_time)

    def start_waiting(self) -> None:
        self._start_action(RobotStatus.WAITING, config_manager.waiting_time)

    def execute_move(self) -> None:
        if self._next_pos is not None:
            self._pos = self._next_pos
            self._next_pos = None

    def execute_tick(self) -> None:
        self._busy_ticks = max(0, self._busy_ticks - 1)

    # Deadlock detection, mirrors the training environment

    def record_position(self) -> None:
        self._position_history.append(self._pos)

    def clear_position_history(self) -> None:
        self._position_history.clear()

    def is_stuck(self) -> bool:
        if len(self._position_history) < STUCK_WINDOW:
            return False
        return len(set(self._position_history)) <= 2

    def get_display_pos(self, tick_fraction: float = 0.0) -> tuple[float, float] | None:
        """Interpolated position. tick_fraction is how far the next tick is."""
        if self._pos is None:
            return None
        if self._next_pos is None or self._status != RobotStatus.MOVING:
            return float(self._pos[0]), float(self._pos[1])
        progress = self.action_progress
        if self._busy_ticks > 0 and self._action_ticks > 0:
            progress += min(1.0, max(0.0, tick_fraction)) / self._action_ticks
            progress = min(1.0, progress)
        return (
            self._pos[0] + (self._next_pos[0] - self._pos[0]) * progress,
            self._pos[1] + (self._next_pos[1] - self._pos[1]) * progress,
        )

    def to_dict(self, tick_fraction: float = 0.0) -> dict:
        return {
            "id": self._id,
            "status": self._status,
            "pos": self._pos,
            "next_pos": self._next_pos,
            "display_pos": self.get_display_pos(tick_fraction),
            "action_progress": self.action_progress,
            "destination": self._destination,
            "goal_type": self._goal_type,
            "container": self._container.to_dict() if self._container else None,
            "task_id": self._task.id if self._task else None,
            "task_type": self._task.task_type if self._task else None,
        }

    def __repr__(self) -> str:
        return (
            f"DeliveryRobot(id={self._id}, status={self._status}, pos={self._pos}, "
            f"destination={self._destination}, container={self._container!r})"
        )
