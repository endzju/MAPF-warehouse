import numpy as np

from robots.delivery_robot import DeliveryRobot


class Container:
    pass


class Warehouse:
    def get_output_depot_positions(self) -> set[tuple[int, int]]:
        pass

    def pop_container(self, pos: tuple[int, int]) -> Container:
        pass

    def push_container(self, pos: tuple[int, int], container: Container) -> None:
        pass

    def get_storage_cells_with_available_space(self) -> set[tuple[int, int]]:
        pass

    def get_storage_cell_max_capacity(self, cell_pos: tuple[int, int]) -> int:
        pass

    def get_storage_cell_container_count(self, cell_pos: tuple[int, int]) -> int:
        pass

    def get_storage_cell_occupancy_ratio(self, cell_pos: tuple[int, int]) -> float:
        return self.get_storage_cell_container_count(
            cell_pos
        ) / self.get_storage_cell_max_capacity(cell_pos)

    def get_storage_cell_capacity(self, cell_pos: tuple[int, int]) -> int:
        return self.get_storage_cell_max_capacity(
            cell_pos
        ) - self.get_storage_cell_container_count(cell_pos)

    def get_observation(self, robot: DeliveryRobot):
        pass

    def get_observations(
        self, robots: list[DeliveryRobot]
    ) -> dict[DeliveryRobot, dict[str, np.ndarray]]:
        observations = {}
        for r in robots:
            observations[r] = self.get_observation(r)
        return observations

    def is_valid_position(self, pos: tuple[int, int]):
        """Checks if is inside warehouse and if its not in obstacle"""
