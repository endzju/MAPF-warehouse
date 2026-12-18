from abc import ABC, abstractmethod

from utils.enums import DepotType
from warehouse.container import Container


class Cell(ABC):
    def __init__(self, pos: tuple[int, int]):
        self._pos = pos

    @abstractmethod
    def is_walkable(self) -> bool:
        pass

    @property
    def pos(self) -> tuple[int, int]:
        return self._pos

    def to_dict(self) -> dict:
        return {"pos": self._pos}


class FloorCell(Cell):
    def __init__(self, pos: tuple[int, int]):
        super().__init__(pos)

    def is_walkable(self) -> bool:
        return True

    @classmethod
    def from_dict(cls, data: dict):
        return cls(tuple(data["pos"]))


class ObstacleCell(Cell):
    def __init__(self, pos: tuple[int, int]):
        super().__init__(pos)

    def is_walkable(self) -> bool:
        return False

    @classmethod
    def from_dict(cls, data: dict):
        return cls(tuple(data["pos"]))


class Depot(Cell):
    def __init__(self, pos: tuple[int, int], depot_type: DepotType):
        super().__init__(pos)
        self._depot_type = depot_type

    def is_walkable(self) -> bool:
        return True

    @property
    def depot_type(self) -> DepotType:
        return self._depot_type

    def to_dict(self) -> dict:
        return super().to_dict() | {"depot_type": self._depot_type.name}

    @classmethod
    def from_dict(cls, data: dict):
        return cls(tuple(data["pos"]), DepotType[data["depot_type"]])


class StorageCell(Cell):
    def __init__(
        self,
        pos: tuple[int, int],
        max_capacity: int,
        containers: list[Container] | None = None,
    ):
        super().__init__(pos)
        self._containers = containers or []
        if len(self._containers) > max_capacity:
            raise ValueError(f"Storage cell {pos} holds more containers than capacity")
        self._max_capacity = max_capacity
        self._capacity = max_capacity - len(self._containers)
        self._reserved = 0

    def is_walkable(self) -> bool:
        return True

    def push_container(self, container: Container) -> None:
        if self._capacity == 0:
            raise ValueError("Storage cell is full")
        self._containers.append(container)
        self._capacity -= 1

    def pop_container(self) -> Container:
        if self._capacity == self._max_capacity:
            raise ValueError("Storage cell is empty")
        self._capacity += 1
        return self._containers.pop()

    def is_empty(self) -> bool:
        return self._capacity == self._max_capacity

    def is_full(self) -> bool:
        return self._capacity == 0

    @property
    def reservable_slots(self) -> int:
        return self._capacity - self._reserved

    def reserve_slot(self) -> None:
        if self.reservable_slots <= 0:
            raise ValueError("Storage cell has no reservable slot")
        self._reserved += 1

    def release_slot(self) -> None:
        if self._reserved <= 0:
            raise ValueError("Storage cell has no reserved slot")
        self._reserved -= 1

    @property
    def reserved_slots(self) -> int:
        return self._reserved

    def depth_of(self, container: Container) -> int | None:
        """Number of containers stacked above the top-most matching container."""
        for depth, c in enumerate(reversed(self._containers)):
            if c == container:
                return depth
        return None

    @property
    def containers(self) -> list[Container]:
        """Containers ordered from the bottom of the stack to the top."""
        return self._containers

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def max_capacity(self) -> int:
        return self._max_capacity

    def to_dict(self) -> dict:
        return super().to_dict() | {
            "max_capacity": self._max_capacity,
            "containers": [c.to_dict() for c in self._containers],
        }

    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            tuple(data["pos"]),
            data["max_capacity"],
            [Container.from_dict(c) for c in data["containers"]],
        )
