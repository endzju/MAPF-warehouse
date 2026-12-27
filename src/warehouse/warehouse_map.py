import json
from pathlib import Path

from utils.enums import DepotType
from warehouse.container import Container
from warehouse.warehouse_cells import Cell, Depot, FloorCell, ObstacleCell, StorageCell


class WarehouseMap:
    def __init__(self, width: int = 0, height: int = 0):
        self._width = width
        self._height = height
        self._map: dict[tuple[int, int], Cell] = {}
        self._obstacle_cells: dict[tuple[int, int], ObstacleCell] = {}
        self._storage_cells: dict[tuple[int, int], StorageCell] = {}
        self._depots: dict[tuple[int, int], Depot] = {}
        self._input_depots: dict[tuple[int, int], Depot] = {}
        self._output_depots: dict[tuple[int, int], Depot] = {}

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    def load(self, path: str | Path):
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        self.__init__(data["width"], data["height"])
        cells: list[Cell] = [
            *(ObstacleCell.from_dict(d) for d in data["obstacles"]),
            *(StorageCell.from_dict(d) for d in data["storage_cells"]),
            *(Depot.from_dict(d) for d in data["depots"]),
        ]
        for cell in cells:
            if not self._pos_inside_warehouse(cell.pos):
                raise ValueError(f"Cell {cell.pos} is outside the warehouse")
            if cell.pos in self._map:
                raise ValueError(f"Cell {cell.pos} is defined more than once")
            self.set_cell(cell.pos, cell)

    def save(self, path: str | Path, *, compact: bool = False):
        data = {
            "width": self._width,
            "height": self._height,
            "obstacles": [c.to_dict() for c in self._obstacle_cells.values()],
            "storage_cells": [c.to_dict() for c in self._storage_cells.values()],
            "depots": [c.to_dict() for c in self._depots.values()],
        }

        path = Path(path)
        temporary = path.with_name(path.name + ".tmp")
        dump_kwargs = {"ensure_ascii": False}
        if compact:
            dump_kwargs["separators"] = (",", ":")
        else:
            dump_kwargs["indent"] = 4
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(data, file, **dump_kwargs)
        temporary.replace(path)

    def _forget_cell(self, pos: tuple[int, int]) -> None:
        self._map.pop(pos, None)
        self._obstacle_cells.pop(pos, None)
        self._storage_cells.pop(pos, None)
        self._depots.pop(pos, None)
        self._input_depots.pop(pos, None)
        self._output_depots.pop(pos, None)

    def set_cell(self, pos: tuple[int, int], cell: Cell):
        if cell.pos != pos:
            raise ValueError(f"Cell position {cell.pos} doesn't match {pos}")
        self._forget_cell(pos)
        if isinstance(cell, FloorCell):
            return
        self._map[pos] = cell
        if isinstance(cell, ObstacleCell):
            self._obstacle_cells[pos] = cell
        elif isinstance(cell, StorageCell):
            self._storage_cells[pos] = cell
        elif isinstance(cell, Depot):
            self._depots[pos] = cell
            if cell.depot_type == DepotType.INPUT:
                self._input_depots[pos] = cell
            elif cell.depot_type == DepotType.OUTPUT:
                self._output_depots[pos] = cell
            else:
                raise ValueError("Invalid depot type")
        else:
            raise ValueError("Invalid cell type")

    def get_cell(self, pos: tuple[int, int]) -> Cell:
        return self._map.get(pos) or FloorCell(pos)

    def add_container(self, pos: tuple[int, int], container: Container):
        if pos not in self._storage_cells:
            raise ValueError("Invalid position for storage cell")
        self._storage_cells[pos].push_container(container)

    def get_storage_cell(self, pos: tuple[int, int]) -> StorageCell:
        if pos not in self._storage_cells:
            raise ValueError(f"Position {pos} is not a storage cell.")
        return self._storage_cells[pos]

    def get_storage_cells(self) -> dict[tuple[int, int], StorageCell]:
        return self._storage_cells

    def get_all_containers_with_positions(
        self,
    ) -> list[tuple[Container, tuple[int, int]]]:
        all_containers = []
        for storage_cell in self._storage_cells.values():
            for c in storage_cell.containers:
                all_containers.append((c, storage_cell.pos))
        return all_containers

    def get_containers_at_position(self, pos: tuple[int, int]) -> list[Container]:
        return self.get_storage_cell(pos).containers

    def _pos_inside_warehouse(self, pos: tuple[int, int]) -> bool:
        return 0 <= pos[0] < self._width and 0 <= pos[1] < self._height

    def is_walkable(self, pos: tuple[int, int]) -> bool:
        return pos not in self._obstacle_cells and self._pos_inside_warehouse(pos)

    def get_input_depot_positions(self) -> set[tuple[int, int]]:
        return set(self._input_depots.keys())

    def get_output_depot_positions(self) -> set[tuple[int, int]]:
        return set(self._output_depots.keys())

    def locate_all_containers(self, container: Container) -> list[tuple[int, int]]:
        return [
            pos
            for pos, storage_cell in self._storage_cells.items()
            if container in storage_cell.containers
        ]

    def get_num_available_free_spaces(self) -> int:
        return sum(cell.capacity for cell in self._storage_cells.values())

    def get_obstacle_positions(self) -> list[tuple[int, int]]:
        return list(self._obstacle_cells.keys())
