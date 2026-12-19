from enum import StrEnum


class TrainTaskType(StrEnum):
    ENTER = "ENTER"
    PICKUP = "PICKUP"
    LEAVE = "LEAVE"
    MOVE = "MOVE"


class TaskType(StrEnum):
    STORE = "STORE"
    RETRIEVE = "RETRIEVE"


class RewardType(StrEnum):
    WAIT = "WAIT"
    GOOD_DIRECTION = "GOOD_DIRECTION"
    BAD_DIRECTION = "BAD_DIRECTION"
    COLLISION = "COLLISION"
    GOAL = "GOAL"


class OrderStatus(StrEnum):
    COMPLETED = "COMPLETED"
    IN_PROGRESS = "IN_PROGRESS"
    QUEUED = "QUEUED"
    CANCELED = "CANCELED"


class TaskStatus(StrEnum):
    QUEUED = "QUEUED"
    IN_PROGRESS = "IN_PROGRESS"
    COMPLETED = "COMPLETED"
    CANCELED = "CANCELED"


class Action(StrEnum):
    UP = "UP"
    RIGHT = "RIGHT"
    DOWN = "DOWN"
    LEFT = "LEFT"
    WAIT = "WAIT"


class DepotType(StrEnum):
    INPUT = "INPUT"
    OUTPUT = "OUTPUT"


class RobotStatus(StrEnum):
    INACTIVE = "INACTIVE"
    MOVING = "MOVING"
    WAITING = "WAITING"
    ENTERING = "ENTERING"
    LEAVING = "LEAVING"
    PICKING = "PICKING"
    DROPPING = "DROPPING"


class GoalType(StrEnum):
    PICK = "PICK"
    DROP = "DROP"
    LEAVE = "LEAVE"


class SimulationStatus(StrEnum):
    STOPPED = "STOPPED"
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    STOPPING = "STOPPING"


class OperationType(StrEnum):
    ENTER = "ENTER"
    LEAVE = "LEAVE"
    BASE_SHELL_INTERACTION = "BASE_SHELL_INTERACTION"
    PER_LEVEL_SHELL_INTERACTION = "PER_LEVEL_SHELL_INTERACTION"
    MOVE = "MOVE"


class PlacementStrategy(StrEnum):
    RANDOM = "RANDOM"
    CLOSEST = "CLOSEST"
    EVENLY = "EVENLY"
