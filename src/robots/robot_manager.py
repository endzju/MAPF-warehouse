import random
from collections import deque

import numpy as np

from orders.task_manager import Task
from robots.decision_manager import DecisionManager
from robots.delivery_robot import DeliveryRobot
from simulation.config_manager import config_manager
from utils.distance import closest_position, closest_ratio_position
from utils.enums import Action, PlacementStrategy, RobotStatus, TaskType
from warehouse.warehouse import Warehouse


class RobotManager:
    def __init__(
        self, warehouse: Warehouse, placement_strategy: PlacementStrategy
    ) -> None:
        self._moving_robots: set[DeliveryRobot] = set()
        self._interacting_robots: set[DeliveryRobot] = set()
        self._inactive_robots: deque[DeliveryRobot] = deque()
        self._warehouse: Warehouse = warehouse
        self._placement_strategy: PlacementStrategy = (
            placement_strategy or PlacementStrategy.RANDOM
        )

        self._max_robots: int = config_manager.max_robots
        self._decision_manager: DecisionManager = DecisionManager(self._warehouse)

    def _get_observations(
        self, agents: list[DeliveryRobot]
    ) -> dict[DeliveryRobot, dict[str, np.ndarray]]:
        return self._warehouse.get_observations(agents)

    def _finish_interactions(self):
        """If there are robots interacting, try to finish them
        and set next moving destination.
        """
        for r in self._interacting_robots:
            if r.is_interacting():
                continue
            self._interacting_robots.remove(r)

            if r.status == RobotStatus.LEAVING:
                r.task.complete()
                self._inactive_robots.append(r)

            elif r.status == RobotStatus.ENTERING:
                self._moving_robots.add(r)
                if r.has_container():
                    r.set_destination(r.task.destination)
                else:
                    r.set_destination(r.task.source)

            elif r.status == RobotStatus.PICKING:
                if r._container is not None:
                    raise ValueError("Robot already have a container")
                self._moving_robots.add(r)
                container = self._warehouse.pop_container(r.pos)
                r.set_container(container)
                if r.has_task_container() and r.task.task_type == TaskType.RETRIEVE:
                    exit_pos = self._get_available_exit_position(r.pos)
                    r.set_destination(exit_pos)
                else:
                    drop_pos = self._get_available_drop_position(r.pos)
                    r.set_destination(drop_pos)

            elif r.status == RobotStatus.DROPPING:
                self._moving_robots.add(r)
                container = r.pop_container()
                self._warehouse.push_container(r.pos, container)
                if r.task.container == container and r.task.task_type == TaskType.STORE:
                    exit_pos = self._get_available_exit_position(r.pos)
                    r.set_destination(exit_pos)
                    r.task.complete()
                else:
                    r.set_destination(r.task.source)

    def _get_available_drop_position(self, pos: tuple[int, int]) -> tuple[int, int]:
        """Returns a position where the robot can drop its container.
        No other robot shoud pick from this cell"""
        available_storage_cells = (
            self._warehouse.get_storage_cells_with_available_space()
        )
        active_robots = self._moving_robots | self._interacting_robots

        for r in active_robots:
            if r.task.task_type == TaskType.STORE:
                continue
            if r.task.task_type == TaskType.RETRIEVE and r.has_task_container():
                continue
            available_storage_cells.remove(r.task.source)

        if self._placement_strategy == PlacementStrategy.RANDOM:
            return random.choice(available_storage_cells)
        elif self._placement_strategy == PlacementStrategy.CLOSEST:
            return closest_position(pos, available_storage_cells)
        elif self._placement_strategy == PlacementStrategy.EVENLY:
            return closest_ratio_position(self._warehouse, pos, available_storage_cells)

    def _get_available_exit_position(self, pos: tuple[int, int]) -> tuple[int, int]:
        """Returns output depot position where robot can exit."""
        output_depot_positions = self._warehouse.get_output_depot_positions()
        return closest_position(pos, output_depot_positions)

    def _start_interaction(self, robot: DeliveryRobot) -> None:
        """Handles interaction when robot moved to its current destination"""

        if robot.is_interacting():
            raise ValueError("Robot interacting in moving_robots set")

        self._interacting_robots.add(robot)
        self._moving_robots.remove(robot)

        # Going to leave
        if robot.pos in self._warehouse.get_output_depot_positions():
            if (
                robot.task.task_type == TaskType.STORE
                and not robot.has_container()
                or (
                    robot.task.task_type == TaskType.RETRIEVE
                    and robot.has_task_container()
                )
            ):
                robot.start_leaving()

            else:
                print(robot)
                raise ValueError("Robot can't leave")

        # Going to pick
        elif not robot.has_container():
            robot.start_picking()

        # Going to drop
        elif robot.has_container():
            robot.start_dropping()
        else:
            print(robot)
            raise ValueError("Robot can't interract")

    def _start_interactions(self):
        for r in self._moving_robots:
            if r.moved_to_destination():
                self._start_interaction(r)

    def _get_forbiden_cells(self) -> set[tuple[int, int]]:
        forbiden_cells = set()
        for r in self._interacting_robots:
            forbiden_cells.add(r.pos)
        for r in self._moving_robots:
            forbiden_cells.add(r.pos)
            if r.is_moving():
                if r._next_pos is None:
                    raise ValueError("Robot doesn't have next position")
                forbiden_cells.add(r._next_pos)
        return forbiden_cells

    def _get_next_pos(self, pos: tuple[int, int], action: Action):
        """Position is stored as (x, y)"""
        match action:
            case Action.UP:
                return (pos[0], pos[1] + 1)
            case Action.DOWN:
                return (pos[0], pos[1] - 1)
            case Action.LEFT:
                return (pos[0] - 1, pos[1])
            case Action.RIGHT:
                return (pos[0] + 1, pos[1])

    def _set_next_moves(self):
        """If robot isn't interacting and finished moving then set it's next position"""
        forbiden_cells = self._get_forbiden_cells()
        obs_agents = []
        for r in self._moving_robots:
            if not r.is_moving():
                obs_agents.append(r)
        observations = self._get_observations(obs_agents)
        actions: dict[DeliveryRobot, Action] = self._decision_manager.get_actions(
            observations
        )
        items = list(actions.items())
        random.shuffle(items)
        for r, a in items:
            if a == Action.WAIT:
                r.start_waiting()
                continue
            next_pos = self._get_next_pos(r.pos, a)
            if (
                self._warehouse.is_valid_position(next_pos)
                and next_pos not in forbiden_cells
            ):
                forbiden_cells.add(next_pos)
                r.start_next_move(next_pos)

    def _complete_robot_movements(self):
        for r in self._moving_robots:
            if r.is_moving():
                r.execute_move()

    def _tick_robots(self):
        for r in self._moving_robots | self._interacting_robots:
            r.execute_tick()

    def execute_tick(self) -> None:
        self._finish_interactions()
        self._complete_robot_movements()
        self._set_next_moves()
        self._start_interactions()
        self._tick_robots()

    def try_deploy_robot(self, task: Task) -> bool:
        pass
