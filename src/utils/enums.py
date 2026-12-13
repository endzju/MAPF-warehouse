from enum import Enum


class TaskType(Enum):
    ENTER = 0
    PICKUP = 1
    LEAVE = 2
    MOVE = 3


class RewardType(Enum):
    WAIT = 0
    GOOD_DIRECTION = 1
    BAD_DIRECTION = 2
    COLLISION = 3
    GOAL = 4
