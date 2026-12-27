from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from utils.distance import closest_position, manhattan_distance
from utils.enums import GoalType
from warehouse.container import Container
from warehouse.warehouse_map import WarehouseMap

if TYPE_CHECKING:
    from robots.delivery_robot import DeliveryRobot
    from training.neural_networks.model_config import ModelConfig

# Must match MultiRobotGridEnv.radius_from_depot, the models were trained with it.
OUTPUT_DEPOT_ZONE_RADIUS = 2


class Warehouse:
    def __init__(self):
        self._robots: list[DeliveryRobot] = []
        self._pos_to_robot: dict[tuple[int, int], DeliveryRobot] = {}
        self._warehouse_map = WarehouseMap()
        self._num_available_containers: dict[Container, int] = defaultdict(int)
        self._known_containers: dict[int, Container] = {}
        self._available_free_spaces: int = 0
        self._padded_obstacle_grids: dict[int, np.ndarray] = {}
        self._output_depot_zone: set[tuple[int, int]] = set()
        self._map_path: Path | None = None
        self._defer_persist = False
        self._map_dirty = False

    @property
    def width(self) -> int:
        return self._warehouse_map.width

    @property
    def height(self) -> int:
        return self._warehouse_map.height

    @property
    def warehouse_map(self) -> WarehouseMap:
        return self._warehouse_map

    def load_map(self, map_path: str | Path) -> None:
        self.__init__()
        self._map_path = Path(map_path)
        self._warehouse_map.load(self._map_path)
        self._available_free_spaces = (
            self._warehouse_map.get_num_available_free_spaces()
        )
        for c, _ in self._warehouse_map.get_all_containers_with_positions():
            self._num_available_containers[c] += 1
            self._known_containers.setdefault(c.id, c)

        radius = OUTPUT_DEPOT_ZONE_RADIUS
        for depot_x, depot_y in self.get_output_depot_positions():
            for x in range(depot_x - radius, depot_x + radius + 1):
                for y in range(depot_y - radius, depot_y + radius + 1):
                    if 0 <= x < self.width and 0 <= y < self.height:
                        self._output_depot_zone.add((x, y))

    def save_map(self, map_path: str | Path, *, compact: bool = False) -> None:
        self._warehouse_map.save(map_path, compact=compact)

    def set_defer_persist(self, enabled: bool) -> None:
        """When enabled, pick/drop mark the map dirty instead of writing it."""
        self._defer_persist = enabled
        if not enabled:
            self.flush_map()

    def flush_map(self) -> None:
        """Writes a deferred map change, if any."""
        if self._map_dirty:
            self._map_dirty = False
            self._write_map()

    # Robots

    def sync_robots(self, robots: Iterable["DeliveryRobot"]) -> None:
        """Rebuilds the occupancy map from the current and next robot positions."""
        self._robots = list(robots)
        self._pos_to_robot = {}
        for robot in self._robots:
            for pos in robot.get_robot_positions():
                self._pos_to_robot[pos] = robot

    def get_all_robot_positions(self) -> set[tuple[int, int]]:
        return set(self._pos_to_robot.keys())

    def get_robot_at(self, pos: tuple[int, int]) -> "DeliveryRobot | None":
        return self._pos_to_robot.get(pos)

    # Map queries

    def get_input_depot_positions(self) -> set[tuple[int, int]]:
        return self._warehouse_map.get_input_depot_positions()

    def get_empty_input_depot_positions(self) -> set[tuple[int, int]]:
        return {
            pos
            for pos in self._warehouse_map.get_input_depot_positions()
            if pos not in self._pos_to_robot
        }

    def get_output_depot_positions(self) -> set[tuple[int, int]]:
        return self._warehouse_map.get_output_depot_positions()

    def get_output_depot_zone(self) -> set[tuple[int, int]]:
        """Cells around output depots that only robots heading there may enter."""
        return set(self._output_depot_zone)

    def is_in_output_depot_zone(self, pos: tuple[int, int] | None) -> bool:
        return pos in self._output_depot_zone

    def get_closest_exit_position(self, pos: tuple[int, int]) -> tuple[int, int]:
        """Returns closest output depot position."""
        return closest_position(pos, sorted(self.get_output_depot_positions()))

    def get_obstacle_positions(self) -> list[tuple[int, int]]:
        return self._warehouse_map.get_obstacle_positions()

    def is_walkable(self, pos: tuple[int, int]) -> bool:
        """Checks if is inside warehouse and if its not in obstacle"""
        return self._warehouse_map.is_walkable(pos)

    # Storage cells

    def pop_container(self, pos: tuple[int, int]) -> Container:
        container = self._warehouse_map.get_storage_cell(pos).pop_container()
        self._persist_map()
        return container

    def push_container(self, pos: tuple[int, int], container: Container) -> None:
        self._warehouse_map.get_storage_cell(pos).push_container(container)
        self._persist_map()

    def _persist_map(self) -> None:
        """Writes the current containers back to the loaded warehouse file."""
        if self._map_path is None:
            return
        if self._defer_persist:
            self._map_dirty = True
            return
        self._write_map()

    def _write_map(self) -> None:
        if self._map_path is not None:
            self.save_map(self._map_path, compact=True)

    def reserve_slot(self, pos: tuple[int, int]) -> None:
        self._warehouse_map.get_storage_cell(pos).reserve_slot()

    def release_slot(self, pos: tuple[int, int]) -> None:
        self._warehouse_map.get_storage_cell(pos).release_slot()

    def get_storage_cell_positions(self) -> set[tuple[int, int]]:
        return set(self._warehouse_map.get_storage_cells().keys())

    def get_storage_cells_with_available_space(self) -> set[tuple[int, int]]:
        """Storage cells with at least one free slot not reserved by a robot."""
        return {
            pos
            for pos, c in self._warehouse_map.get_storage_cells().items()
            if c.reservable_slots > 0
        }

    def get_storage_cell_max_capacity(self, cell_pos: tuple[int, int]) -> int:
        return self._warehouse_map.get_storage_cell(cell_pos).max_capacity

    def get_storage_cell_container_count(self, cell_pos: tuple[int, int]) -> int:
        return len(self._warehouse_map.get_storage_cell(cell_pos).containers)

    def get_storage_cell_occupancy_ratio(self, cell_pos: tuple[int, int]) -> float:
        return self.get_storage_cell_container_count(
            cell_pos
        ) / self.get_storage_cell_max_capacity(cell_pos)

    def get_storage_cell_capacity(self, cell_pos: tuple[int, int]) -> int:
        """Number of free levels above the top container."""
        return self._warehouse_map.get_storage_cell(cell_pos).capacity

    def get_containers_at_position(self, pos: tuple[int, int]) -> list[Container]:
        return self._warehouse_map.get_containers_at_position(pos)

    def is_container_at_position(
        self, pos: tuple[int, int], container: Container
    ) -> bool:
        storage_cells = self._warehouse_map.get_storage_cells()
        return pos in storage_cells and container in storage_cells[pos].containers

    def locate_container(
        self, container: Container, from_pos: tuple[int, int] | None = None
    ) -> tuple[int, int] | None:
        """Returns the cell where the container is buried the least,
        ties broken by distance from `from_pos`."""
        best_pos, best_key = None, None
        for pos, cell in self._warehouse_map.get_storage_cells().items():
            depth = cell.depth_of(container)
            if depth is None:
                continue
            distance = manhattan_distance(from_pos, pos) if from_pos else 0
            key = (depth, distance, pos)
            if best_key is None or key < best_key:
                best_pos, best_key = pos, key
        return best_pos

    # Containers and reservations

    def get_container(self, container_id: int) -> Container | None:
        """Returns a container type that has been stored in this warehouse."""
        return self._known_containers.get(container_id)

    def get_container_catalog(self) -> list[dict]:
        in_stock = Counter(
            c for c, _ in self._warehouse_map.get_all_containers_with_positions()
        )
        return [
            c.to_dict()
            | {
                "in_stock": in_stock[c],
                "available": self._num_available_containers[c],
            }
            for c in sorted(self._known_containers.values(), key=lambda c: c.id)
        ]

    @property
    def available_free_spaces(self) -> int:
        return self._available_free_spaces

    def is_able_to_store_containers(self, containers: list[Container]) -> bool:
        """This function uses reserved pos/containers"""
        return self._available_free_spaces >= len(containers)

    def is_able_to_retrieve_containers(self, containers: list[Container]) -> bool:
        """This function uses reserved pos/containers"""
        for c, count in Counter(containers).items():
            if count > self._num_available_containers[c]:
                return False
        return True

    def try_reserve(self, free_spaces: int, containers: list[Container]) -> bool:
        if free_spaces > self._available_free_spaces:
            return False
        if not self.is_able_to_retrieve_containers(containers):
            return False
        self._available_free_spaces -= free_spaces
        for c in containers:
            self._num_available_containers[c] -= 1
        return True

    def cancel_reservation(self, free_spaces: int, containers: list[Container]) -> None:
        self._available_free_spaces += free_spaces
        for c in containers:
            self._num_available_containers[c] += 1

    def on_container_stored(self, container: Container) -> None:
        """A stored container becomes available for retrieval."""
        self._num_available_containers[container] += 1
        self._known_containers.setdefault(container.id, container)

    def on_container_removed(self, container: Container) -> None:
        """A retrieved container has left the warehouse, freeing its slot.

        Called when the robot exits, not when it picks the container up:
        until the robot actually leaves, the slot stays reserved so a
        canceled task can put the container back.
        """
        self._available_free_spaces += 1

    # Observations

    def _get_padded_obstacle_grid(self, radius: int) -> np.ndarray:
        if radius not in self._padded_obstacle_grids:
            obstacles = np.zeros((self.width, self.height), dtype=np.uint8)
            obstacle_positions = self.get_obstacle_positions()
            if obstacle_positions:
                obs = np.array(obstacle_positions, dtype=np.intp)
                obstacles[obs[:, 0], obs[:, 1]] = 1
            self._padded_obstacle_grids[radius] = np.pad(
                obstacles, pad_width=radius, mode="constant", constant_values=1
            )
        return self._padded_obstacle_grids[radius]

    def _goal_vector(
        self, robot: "DeliveryRobot", model_config: "ModelConfig"
    ) -> np.ndarray:
        if robot.destination is None:
            raise ValueError("Robot has no destination")

        gx, gy = robot.destination
        rx, ry = robot.pos

        dx = (gx > rx) - (gx < rx)
        dy = (gy > ry) - (gy < ry)

        if model_config.float_goal_vector:
            max_dist = max(model_config.grid_size)
            dx = dx / max_dist
            dy = dy / max_dist

        goal_vector = np.zeros(model_config.goal_vec_size, dtype=np.float32)
        goal_vector[0] = dx
        goal_vector[1] = dy
        return goal_vector

    def _build_robot_grids(self, radius: int) -> np.ndarray:
        """
        Stamp every robot position (channel 0) and every nearby robot goal
        (channel 1) onto padded grids once per step, so each observation window
        is a plain array slice instead of a per-robot set intersection.
        """
        grids = np.zeros(
            (2, self.width + 2 * radius, self.height + 2 * radius), dtype=np.uint8
        )

        if self._pos_to_robot:
            coords = np.array(list(self._pos_to_robot), dtype=np.intp)
            grids[0, coords[:, 0] + radius, coords[:, 1] + radius] = 1

        goals = [
            r.destination
            for r in self._robots
            if r.destination is not None
            and manhattan_distance(r.pos, r.destination) <= radius
        ]
        if goals:
            coords = np.array(goals, dtype=np.intp)
            grids[1, coords[:, 0] + radius, coords[:, 1] + radius] = 1

        return grids

    def get_observation(
        self,
        robot: "DeliveryRobot",
        model_config: "ModelConfig",
        robot_grids: np.ndarray,
    ) -> dict[str, np.ndarray]:
        # chanel 0: obstacle grid
        # chanel 1: other agents
        # chanel 2: other agents' goals
        # chanel 3: own goal (only if view_dims >= 4)
        radius = model_config.view_size // 2
        window = 2 * radius + 1
        view = np.zeros((model_config.view_dims, window, window), dtype=np.uint8)
        additional_input = np.zeros(
            model_config.get_additional_input_size(), dtype=np.float32
        )

        rx, ry = robot.pos
        gx, gy = robot.destination

        view[0] = self._get_padded_obstacle_grid(radius)[
            rx : rx + window, ry : ry + window
        ]
        # A robot already in the zone has to see the cells around it, or it
        # cannot walk back out after its goal changes.
        if (
            robot.goal_type != GoalType.LEAVE
            and not self.is_in_output_depot_zone(robot.pos)
        ):
            for zone_x, zone_y in self._output_depot_zone:
                if (zone_x, zone_y) == robot.destination:
                    continue
                zdx = zone_x - rx
                zdy = zone_y - ry
                if -radius <= zdx <= radius and -radius <= zdy <= radius:
                    view[0, zdx + radius, zdy + radius] = 1

        view[1:3] = robot_grids[:, rx : rx + window, ry : ry + window]
        view[1, radius, radius] = 0

        gdx = gx - rx
        gdy = gy - ry
        if -radius <= gdx <= radius and -radius <= gdy <= radius:
            view[2, gdx + radius, gdy + radius] = 0
            if model_config.view_dims >= 4:
                view[3, gdx + radius, gdy + radius] = 1

        idx = model_config.goal_vec_size
        additional_input[:idx] = self._goal_vector(robot, model_config)

        if model_config.modulo_reward_x:
            additional_input[idx + rx % len(model_config.modulo_reward_x)] = 1
            idx += len(model_config.modulo_reward_x)
        if model_config.modulo_reward_y:
            additional_input[idx + ry % len(model_config.modulo_reward_y)] = 1
            idx += len(model_config.modulo_reward_y)
        if model_config.x_position_float:
            additional_input[idx] = rx / self.width
            idx += 1
        if model_config.y_position_float:
            additional_input[idx] = ry / self.height
            idx += 1

        return {
            "view": view,
            "additional_input": additional_input,
        }

    def get_observations(
        self, robots: list["DeliveryRobot"], model_config: "ModelConfig"
    ) -> dict[int, dict[str, np.ndarray]]:
        """Observations keyed by robot id."""
        robot_grids = self._build_robot_grids(model_config.view_size // 2)
        return {
            r.id: self.get_observation(r, model_config, robot_grids) for r in robots
        }
