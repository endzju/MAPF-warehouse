import random
from collections import deque

from orders.task import Task
from robots.decision_manager import DecisionManager
from robots.delivery_robot import DeliveryRobot
from simulation.config_manager import config_manager
from utils.distance import (
    closest_position,
    closest_ratio_position,
    manhattan_distance,
)
from utils.enums import Action, GoalType, PlacementStrategy, RobotStatus, TaskType
from warehouse.warehouse import Warehouse


class RobotManager:
    """Drives robots through their task:

    STORE:    enter (carrying container) -> drop at storage cell -> leave
    RETRIEVE: enter -> pick at storage cell -> leave (carrying container)
              containers stacked above the target are picked and dropped
              elsewhere first.
    """

    def __init__(
        self,
        warehouse: Warehouse,
        decision_manager: DecisionManager,
        placement_strategy: PlacementStrategy | None = None,
        max_robots: int | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._warehouse: Warehouse = warehouse
        self._decision_manager: DecisionManager = decision_manager
        self._placement_strategy: PlacementStrategy = (
            placement_strategy or config_manager.placement_strategy
        )
        self._rng = rng or random.Random()
        self._tick = 0

        if max_robots is None:
            max_robots = config_manager.max_robots
        self._robots: list[DeliveryRobot] = [
            DeliveryRobot(id=i) for i in range(max_robots)
        ]
        self._inactive_robots: deque[DeliveryRobot] = deque(self._robots)
        self._active_robots: dict[int, DeliveryRobot] = {}
        self._visits: dict[int, int] = {}
        self._robots_to_extract: set[DeliveryRobot] = set()
        self._finished_tasks: list[Task] = []
        # Open travel legs: robot id -> start, goal, and move/wait seconds so far.
        self._travel_legs: dict[int, dict] = {}
        self._ideal_travel_time = 0.0
        self._actual_travel_time = 0.0
        # robot id -> {"target": pos | None, "order": None | "pick" | "drop"}
        self._manual: dict[int, dict] = {}

    @property
    def placement_strategy(self) -> PlacementStrategy:
        return self._placement_strategy

    @placement_strategy.setter
    def placement_strategy(self, strategy: PlacementStrategy) -> None:
        self._placement_strategy = PlacementStrategy(strategy)

    def get_robots(self) -> list[DeliveryRobot]:
        return list(self._robots)

    def get_active_robots(self) -> list[DeliveryRobot]:
        return list(self._active_robots.values())

    def num_inactive_robots(self) -> int:
        return len(self._inactive_robots)

    def get_finished_tasks(self) -> list[Task]:
        return list(self._finished_tasks)

    def travel_efficiency(self) -> float | None:
        """Manhattan travel time divided by time spent moving and waiting.

        Entering, leaving, picking and dropping are left out. None until a
        travel leg has finished.
        """
        if self._actual_travel_time <= 0:
            return None
        return self._ideal_travel_time / self._actual_travel_time

    def reset_travel_efficiency(self) -> None:
        self._travel_legs.clear()
        self._ideal_travel_time = 0.0
        self._actual_travel_time = 0.0

    def _sync_warehouse(self) -> None:
        self._warehouse.sync_robots(self._active_robots.values())

    # Finishing actions

    def _finish_action(self, robot: DeliveryRobot) -> None:
        match robot.status:
            case RobotStatus.MOVING:
                robot.execute_move()
            case RobotStatus.PICKING:
                self._finish_picking(robot)
            case RobotStatus.DROPPING:
                self._finish_dropping(robot)
            case RobotStatus.LEAVING:
                self._finish_leaving(robot)

    def _finish_picking(self, robot: DeliveryRobot) -> None:
        container = self._warehouse.pop_container(robot.pos)
        robot.set_container(container)
        self._resume_after_action(robot)

    def _finish_dropping(self, robot: DeliveryRobot) -> None:
        container = robot.pop_container()
        self._warehouse.push_container(robot.pos, container)
        self._warehouse.release_slot(robot.clear_reserved_drop_pos())
        task = robot.task
        if container == task.container and (
            task.task_type == TaskType.STORE or task.is_canceled()
        ):
            # A store, or a container put back after a canceled task.
            self._warehouse.on_container_stored(container)
            if task.task_type == TaskType.STORE and not task.is_canceled():
                task.complete(self._tick)
        self._resume_after_action(robot)

    def _finish_leaving(self, robot: DeliveryRobot) -> None:
        task = robot.task
        if (
            task.task_type == TaskType.RETRIEVE
            and robot.has_task_container()
            and not task.is_canceled()
        ):
            task.complete(self._tick)
            self._warehouse.on_container_removed(robot.container)
        self._finished_tasks.append(task)
        self._robots_to_extract.discard(robot)
        self._manual.pop(robot.id, None)
        self._close_travel_leg(robot, reached=False)
        self._active_robots.pop(robot.id)
        robot.deactivate()
        self._inactive_robots.append(robot)

    # Planning

    def _must_drop(self, robot: DeliveryRobot) -> bool:
        """Anything the robot carries stays in the warehouse, except the
        container of a retrieve task that is still going ahead."""
        if not robot.has_container():
            return False
        task = robot.task
        if task.is_canceled() or not robot.has_task_container():
            return True
        return task.task_type == TaskType.STORE

    def _plan(self, robot: DeliveryRobot) -> None:
        """Sets the next destination based on the task and carried container."""
        task = robot.task
        retrieving = (
            task.task_type == TaskType.RETRIEVE
            and not robot.has_container()
            and not task.is_finished()
        )

        if self._must_drop(robot):
            self._plan_drop(robot)
        elif retrieving:
            source = self._warehouse.locate_container(task.container, robot.pos)
            robot.set_goal(source, GoalType.PICK)
        else:
            exit_pos = self._choose_exit_position(robot)
            robot.set_goal(exit_pos, GoalType.LEAVE)

    def _choose_exit_position(self, robot: DeliveryRobot) -> tuple[int, int] | None:
        """Picks the output depot with the lowest distance plus current demand."""
        depots = sorted(self._warehouse.get_output_depot_positions())
        if not depots:
            return None
        demand = {depot: 0 for depot in depots}
        for other in self._active_robots.values():
            if other.id == robot.id or other.goal_type != GoalType.LEAVE:
                continue
            if other.destination in demand:
                demand[other.destination] += 1
        return min(
            depots,
            key=lambda depot: (
                manhattan_distance(robot.pos, depot) + demand[depot],
                manhattan_distance(robot.pos, depot),
                depot,
            ),
        )

    def _plan_drop(self, robot: DeliveryRobot) -> None:
        if robot.reserved_drop_pos is None:
            drop_pos = self._get_available_drop_position(robot.pos)
            if drop_pos is not None:
                self._warehouse.reserve_slot(drop_pos)
                robot.reserve_drop_pos(drop_pos)
        robot.set_goal(robot.reserved_drop_pos, GoalType.DROP)

    def _get_available_drop_position(
        self, pos: tuple[int, int]
    ) -> tuple[int, int] | None:
        """Returns a position where the robot can drop its container.
        No other robot shoud pick from this cell"""
        available_storage_cells = (
            self._warehouse.get_storage_cells_with_available_space()
        )
        for r in self._active_robots.values():
            if (
                r.task.task_type == TaskType.RETRIEVE
                and not r.has_task_container()
                and not r.task.is_finished()
            ):
                available_storage_cells.discard(r.pick_pos)

        if not available_storage_cells:
            return None
        candidates = sorted(available_storage_cells)
        match self._placement_strategy:
            case PlacementStrategy.RANDOM:
                return self._rng.choice(candidates)
            case PlacementStrategy.CLOSEST:
                return closest_position(pos, candidates)
            case PlacementStrategy.EVENLY:
                return closest_ratio_position(self._warehouse, pos, candidates)
        raise ValueError(f"Unknown placement strategy: {self._placement_strategy}")

    def _goal_is_stale(self, robot: DeliveryRobot) -> bool:
        if robot.destination is None:
            return True
        return robot.goal_type == GoalType.PICK and not (
            self._warehouse.is_container_at_position(
                robot.destination, robot.task.container
            )
        )

    # Interactions

    def _start_interaction(self, robot: DeliveryRobot) -> None:
        """Handles interaction when robot moved to its current destination"""
        robot.clear_position_history()
        match robot.goal_type:
            case GoalType.LEAVE:
                robot.start_leaving()
            case GoalType.PICK:
                free_levels = self._warehouse.get_storage_cell_capacity(robot.pos)
                robot.start_picking(free_levels)
            case GoalType.DROP:
                free_levels = self._warehouse.get_storage_cell_capacity(robot.pos)
                robot.start_dropping(free_levels)

    # Cancellation

    def extract_robot(self, task: Task) -> None:
        """The robot abandons `task`: it drops any container it carries
        into the warehouse and then leaves. A robot that already started
        leaving finishes the exit and keeps the container."""
        for r in self._active_robots.values():
            if r.task is task:
                self._robots_to_extract.add(r)
                return

    def _try_extract_robot(self, robot: DeliveryRobot) -> bool:
        # Busy includes the whole exit. Leaving is finished by _finish_leaving
        # before this runs, so a robot that already started leaving is never
        # turned around.
        if not robot.is_active() or robot.is_busy():
            return not robot.is_active()
        task = robot.task
        if task.is_finished():
            return True

        if task.task_type == TaskType.RETRIEVE and not robot.has_task_container():
            # The target is still on its shelf. A blocker the robot picked
            # off the top of it is dropped back by _plan.
            self._warehouse.cancel_reservation(0, [task.container])
        # A store keeps its reserved slot: the container will be stored.
        # A picked retrieve keeps the slot its container vacated, so the
        # container can be put back without needing new free space.

        task.cancel(self._tick)
        self._plan(robot)
        return True

    def _try_extract_robots(self) -> None:
        for r in sorted(self._robots_to_extract, key=lambda r: r.id):
            if self._try_extract_robot(r):
                self._robots_to_extract.discard(r)

    # Movement

    @staticmethod
    def _get_next_pos(pos: tuple[int, int], action: Action) -> tuple[int, int]:
        """Position is stored as (x, y), y grows downwards like in training."""
        match action:
            case Action.UP:
                return (pos[0], pos[1] - 1)
            case Action.DOWN:
                return (pos[0], pos[1] + 1)
            case Action.LEFT:
                return (pos[0] - 1, pos[1])
            case Action.RIGHT:
                return (pos[0] + 1, pos[1])
        return pos

    def _can_move(
        self,
        robot: DeliveryRobot,
        next_pos: tuple[int, int],
        forbidden_cells: set[tuple[int, int]],
    ) -> bool:
        if not self._warehouse.is_walkable(next_pos) or next_pos in forbidden_cells:
            return False
        # The exit and the cells next to it stay clear for robots that are
        # leaving. Anyone else may step in only onto the cell they still
        # have to work on. A robot already inside may move through the
        # zone, otherwise a stop that changes its goal traps it there.
        if (
            self._warehouse.is_in_output_depot_zone(next_pos)
            and robot.goal_type != GoalType.LEAVE
            and next_pos != robot.destination
            and not self._warehouse.is_in_output_depot_zone(robot.pos)
        ):
            return False
        return True

    def _set_next_moves(self, robots: list[DeliveryRobot]) -> None:
        """Asks the network for an action for every robot and resolves collisions."""
        if not robots:
            return
        self._sync_warehouse()
        forbidden_cells = self._warehouse.get_all_robot_positions()
        observations = self._warehouse.get_observations(
            robots, self._decision_manager.model_config
        )
        actions = self._decision_manager.get_actions(observations)

        order = list(robots)
        self._rng.shuffle(order)
        for r in order:
            action = actions.get(r.id, Action.WAIT)
            if r.is_stuck():
                action = self._rng.choice(list(Action))
            r.record_position()
            if action == Action.WAIT:
                r.start_waiting()
                self._add_travel_time(r, config_manager.waiting_time)
                continue
            next_pos = self._get_next_pos(r.pos, action)
            if self._can_move(r, next_pos, forbidden_cells):
                forbidden_cells.add(next_pos)
                r.start_next_move(next_pos)
                self._add_travel_time(r, config_manager.moving_time)
            else:
                r.start_waiting()
                self._add_travel_time(r, config_manager.waiting_time)

    # Tick

    def execute_tick(self, tick: int) -> None:
        self._tick = tick
        ready: list[DeliveryRobot] = []
        for r in list(self._active_robots.values()):
            r.execute_tick()
            if r.is_busy():
                continue
            self._finish_action(r)
            if r.is_active():
                ready.append(r)

        self._try_extract_robots()

        deciding: list[DeliveryRobot] = []
        for r in ready:
            if self.is_manual(r.id):
                self._prepare_manual(r, deciding)
                continue
            if self._goal_is_stale(r):
                self._plan(r)
            self._sync_travel_leg(r)
            if r.destination is None:
                r.start_waiting()
                # No goal yet, but the wait is still travel time.
                self._actual_travel_time += config_manager.waiting_time
            elif r.pos == r.destination:
                self._start_interaction(r)
            else:
                deciding.append(r)

        self._set_next_moves(deciding)
        self._sync_warehouse()

    # Travel efficiency: manhattan time / time spent moving and waiting.

    def _sync_travel_leg(self, robot: DeliveryRobot) -> None:
        leg = self._travel_legs.get(robot.id)
        destination = robot.destination
        arrived = destination is not None and robot.pos == destination
        if destination is None or arrived:
            if leg is not None:
                reached = arrived and robot.pos == leg["goal"]
                self._close_travel_leg(robot, reached=reached)
            return
        if leg is None or leg["goal"] != destination:
            if leg is not None:
                self._close_travel_leg(robot, reached=False)
            self._travel_legs[robot.id] = {
                "start": robot.pos,
                "goal": destination,
                "actual": 0.0,
            }

    def _add_travel_time(self, robot: DeliveryRobot, seconds: float) -> None:
        leg = self._travel_legs.get(robot.id)
        if leg is not None:
            leg["actual"] += seconds

    def _close_travel_leg(self, robot: DeliveryRobot, reached: bool) -> None:
        leg = self._travel_legs.pop(robot.id, None)
        if leg is None:
            return
        self._actual_travel_time += leg["actual"]
        if reached:
            distance = manhattan_distance(leg["start"], leg["goal"])
            self._ideal_travel_time += distance * config_manager.moving_time

    def is_manual(self, robot_id: int) -> bool:
        return robot_id in self._manual

    def manual_target(self, robot_id: int) -> tuple[int, int] | None:
        info = self._manual.get(robot_id)
        if info is None:
            return None
        return info["target"]

    def release_manual_control(self) -> None:
        """Drops manual steering so a stop can send every robot out."""
        self._manual.clear()

    def set_manual(self, robot_id: int, enabled: bool) -> bool:
        robot = self._active_robots.get(robot_id)
        if robot is None:
            return False
        if enabled:
            self._manual[robot_id] = {"target": None, "order": None}
            if not robot.is_interacting():
                robot.set_goal(None, GoalType.DROP)
            return True
        self._manual.pop(robot_id, None)
        if not robot.is_interacting():
            self._plan(robot)
        return True

    def set_manual_target(self, robot_id: int, pos: tuple[int, int]) -> bool:
        if robot_id not in self._manual:
            return False
        if not self._warehouse.is_walkable(pos):
            return False
        self._manual[robot_id]["target"] = pos
        self._manual[robot_id]["order"] = None
        return True

    def request_manual_pick(self, robot_id: int) -> bool:
        return self._request_manual_order(robot_id, "pick")

    def request_manual_drop(self, robot_id: int) -> bool:
        return self._request_manual_order(robot_id, "drop")

    def steer_state(self, robot_id: int) -> dict | None:
        robot = self._active_robots.get(robot_id)
        if robot is None:
            return None
        target = self.manual_target(robot_id)
        manual = self.is_manual(robot_id)
        arrived = self._manual_arrived(robot)
        return {
            "id": robot.id,
            "visit": self._visits.get(robot.id, 0),
            "manual": manual,
            "target": list(target) if target else None,
            "arrived": arrived,
            "can_pick": arrived and self._can_manual_pick(robot),
            "can_drop": arrived and self._can_manual_drop(robot),
        }

    def _request_manual_order(self, robot_id: int, order: str) -> bool:
        robot = self._active_robots.get(robot_id)
        if robot is None or not self._manual_arrived(robot):
            return False
        if order == "pick" and not self._can_manual_pick(robot):
            return False
        if order == "drop" and not self._can_manual_drop(robot):
            return False
        self._manual[robot_id]["order"] = order
        return True

    def _manual_arrived(self, robot: DeliveryRobot) -> bool:
        info = self._manual.get(robot.id)
        if info is None or info["target"] is None:
            return False
        return (
            robot.pos == info["target"]
            and not robot.is_interacting()
            and robot.status != RobotStatus.MOVING
        )

    def _can_manual_pick(self, robot: DeliveryRobot) -> bool:
        if robot.has_container() or robot.pos is None:
            return False
        pos = robot.pos
        if pos not in self._warehouse.get_storage_cell_positions():
            return False
        return self._warehouse.get_storage_cell_container_count(pos) > 0

    def _can_manual_drop(self, robot: DeliveryRobot) -> bool:
        if not robot.has_container() or robot.pos is None:
            return False
        pos = robot.pos
        if pos not in self._warehouse.get_storage_cell_positions():
            return False
        if robot.reserved_drop_pos == pos:
            return True
        return pos in self._warehouse.get_storage_cells_with_available_space()

    def _resume_after_action(self, robot: DeliveryRobot) -> None:
        if self.is_manual(robot.id):
            robot.set_goal(self.manual_target(robot.id), GoalType.DROP)
            return
        self._plan(robot)

    def _prepare_manual(
        self, robot: DeliveryRobot, deciding: list[DeliveryRobot]
    ) -> None:
        info = self._manual[robot.id]
        target = info["target"]
        robot.set_goal(target, GoalType.DROP)
        self._sync_travel_leg(robot)
        if robot.is_busy():
            return
        if robot.pos == target and info["order"] == "pick":
            info["order"] = None
            self._begin_manual_pick(robot)
            return
        if robot.pos == target and info["order"] == "drop":
            info["order"] = None
            self._begin_manual_drop(robot)
            return
        if target is None or robot.pos == target:
            robot.start_waiting()
            return
        deciding.append(robot)

    def _begin_manual_pick(self, robot: DeliveryRobot) -> None:
        if not self._can_manual_pick(robot):
            return
        free_levels = self._warehouse.get_storage_cell_capacity(robot.pos)
        robot.start_picking(free_levels)

    def _begin_manual_drop(self, robot: DeliveryRobot) -> None:
        if not self._can_manual_drop(robot):
            return
        pos = robot.pos
        if robot.reserved_drop_pos != pos:
            if robot.reserved_drop_pos is not None:
                self._warehouse.release_slot(robot.clear_reserved_drop_pos())
            self._warehouse.reserve_slot(pos)
            robot.reserve_drop_pos(pos)
        free_levels = self._warehouse.get_storage_cell_capacity(pos)
        robot.start_dropping(free_levels)

    def try_deploy_robot(self, task: Task, tick: int) -> DeliveryRobot | None:
        if not self._inactive_robots:
            return None
        empty_input_positions = self._warehouse.get_empty_input_depot_positions()
        if not empty_input_positions:
            return None
        input_pos = self._rng.choice(sorted(empty_input_positions))

        if task.task_type == TaskType.STORE:
            target = self._get_available_drop_position(input_pos)
        else:
            target = self._warehouse.locate_container(task.container, input_pos)
        if target is None:
            return None

        robot = self._inactive_robots.popleft()
        self._visits[robot.id] = self._visits.get(robot.id, 0) + 1
        if task.task_type == TaskType.STORE:
            robot.activate(input_pos, task, container=task.container)
            self._warehouse.reserve_slot(target)
            robot.reserve_drop_pos(target)
            robot.set_goal(target, GoalType.DROP)
        else:
            robot.activate(input_pos, task, container=None)
            robot.set_goal(target, GoalType.PICK)
        task.start(robot.id, tick)
        self._active_robots[robot.id] = robot
        self._sync_warehouse()
        return robot
