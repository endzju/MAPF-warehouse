import random
import threading
import time

from orders.order_generator import RandomOrderGenerator
from orders.order_manager import IncomingOrder, OrderInfo, OrderManager
from orders.task_manager import TaskManager
from robots.decision_manager import DecisionManager
from robots.robot_manager import RobotManager
from simulation.config_manager import config_manager
from utils.enums import OrderStatus, SimulationStatus, TaskStatus
from warehouse.container import Container
from warehouse.warehouse import Warehouse


class SimulationManager:
    """Entry point for running the simulation (e.g. from a web app).

    Coordinates use (x, y) with y growing downwards, like in training.
    All public methods are thread safe.
    """

    def __init__(
        self,
        seed: int | None = None,
        decision_manager: DecisionManager | None = None,
    ):
        self._lock = threading.RLock()
        self._owns_decision_manager = decision_manager is None
        self._decision_manager = decision_manager or DecisionManager()
        self._reset(seed)

    def _reset(self, seed: int | None) -> None:
        self._seed = seed
        self._rng = random.Random(seed)
        self._tick = 0
        self._status = SimulationStatus.STOPPED
        self._warehouse = Warehouse()
        self._warehouse.load_map(config_manager.warehouse_path)
        self._robot_manager = RobotManager(
            self._warehouse, self._decision_manager, rng=self._rng
        )
        self._task_manager = TaskManager(self._robot_manager)
        self._order_manager = OrderManager(self._warehouse, self._task_manager)
        self._order_generator: RandomOrderGenerator | None = None
        self._stopping = False
        self._layout: dict | None = None

    def reset(self, seed: int | None = None) -> None:
        """Reloads the warehouse map, robots, and configured network.
        MAX_ROBOTS, PLACEMENT_STRATEGY, WAREHOUSE_PATH and network changes
        apply here. An injected decision manager is kept."""
        with self._lock:
            if self._owns_decision_manager:
                self._decision_manager = DecisionManager()
            self._reset(seed)

    @property
    def seed(self) -> int | None:
        return self._seed

    # Properties

    @property
    def status(self) -> SimulationStatus:
        return self._status

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def sim_time(self) -> float:
        return self._tick * config_manager.tick_time

    @property
    def warehouse(self) -> Warehouse:
        return self._warehouse

    @property
    def robot_manager(self) -> RobotManager:
        return self._robot_manager

    @property
    def order_manager(self) -> OrderManager:
        return self._order_manager

    # Control

    def start(self) -> None:
        with self._lock:
            if self._stopping:
                return
            self._status = SimulationStatus.ACTIVE

    def pause(self) -> None:
        with self._lock:
            if self._stopping:
                return
            if self._status == SimulationStatus.ACTIVE:
                self._status = SimulationStatus.PAUSED

    def resume(self) -> None:
        with self._lock:
            if self._stopping:
                return
            if self._status == SimulationStatus.PAUSED:
                self._status = SimulationStatus.ACTIVE

    def end(self) -> None:
        with self._lock:
            self._stopping = False
            self._status = SimulationStatus.STOPPED

    def request_stop(self) -> None:
        """Cancels every open order and extracts every robot.

        Status stays STOPPING until the last robot has left, then STOPPED.
        Start, pause and resume do not interrupt this. New orders are not
        generated while robots are leaving.
        """
        with self._lock:
            if self._status == SimulationStatus.STOPPED or self._stopping:
                return
            self._stopping = True
            self._status = SimulationStatus.STOPPING
            self._robot_manager.release_manual_control()
            for info in self._order_manager.get_all_order_infos():
                if info.order_status in (
                    OrderStatus.QUEUED,
                    OrderStatus.IN_PROGRESS,
                ):
                    self._order_manager.cancel_order(info.order_id, self._tick)
            self._finish_stop_if_idle()

    def execute_tick(self) -> None:
        with self._lock:
            self._robot_manager.execute_tick(self._tick)
            if self._order_generator is not None and not self._stopping:
                for incoming_order in self._order_generator.generate(
                    config_manager.tick_time
                ):
                    self._order_manager.queue_order(incoming_order, self._tick)
            self._order_manager.execute_tick(self._tick)
            self._tick += 1
            self._finish_stop_if_idle()

    def _finish_stop_if_idle(self) -> None:
        if self._stopping and not self._robot_manager.get_active_robots():
            self._stopping = False
            self._status = SimulationStatus.STOPPED

    def step(self, num_ticks: int = 1) -> None:
        """Executes ticks regardless of status (manual stepping)."""
        with self._lock:
            for _ in range(num_ticks):
                self.execute_tick()

    def advance(self, num_ticks: int = 1) -> None:
        """Executes ticks only while the simulation is active, e.g. from a timer."""
        with self._lock:
            for _ in range(num_ticks):
                if self._status not in (
                    SimulationStatus.ACTIVE,
                    SimulationStatus.STOPPING,
                ):
                    return
                self.execute_tick()

    def run(self, max_ticks: int | None = None, realtime: bool = False) -> None:
        """Blocking loop until stopped (or `max_ticks` executed)."""
        self.start()
        executed = 0
        while max_ticks is None or executed < max_ticks:
            if self._status == SimulationStatus.STOPPED:
                break
            if self._status == SimulationStatus.PAUSED:
                time.sleep(config_manager.tick_time)
                continue
            self.advance()
            executed += 1
            if realtime:
                time.sleep(config_manager.tick_time)

    # Orders

    def queue_order(
        self,
        containers_to_store: list[Container],
        containers_to_retrieve: list[Container],
    ) -> int:
        """Returns order id (> 0) or a negative error code, see OrderManager."""
        with self._lock:
            return self._order_manager.queue_order(
                IncomingOrder(containers_to_store, containers_to_retrieve), self._tick
            )

    def set_robot_manual(self, robot_id: int, enabled: bool) -> bool:
        with self._lock:
            return self._robot_manager.set_manual(robot_id, enabled)

    def set_robot_target(self, robot_id: int, pos: tuple[int, int]) -> bool:
        with self._lock:
            return self._robot_manager.set_manual_target(robot_id, pos)

    def manual_pick(self, robot_id: int) -> bool:
        with self._lock:
            return self._robot_manager.request_manual_pick(robot_id)

    def manual_drop(self, robot_id: int) -> bool:
        with self._lock:
            return self._robot_manager.request_manual_drop(robot_id)

    def robot_steer(self, robot_id: int | None) -> dict | None:
        if robot_id is None:
            return None
        with self._lock:
            return self._robot_manager.steer_state(robot_id)

    def cancel_order(self, order_id: int) -> bool:
        with self._lock:
            return self._order_manager.cancel_order(order_id, self._tick)

    def get_order_info(self, order_id: int) -> OrderInfo | None:
        with self._lock:
            return self._order_manager.get_order_info(order_id)

    def set_order_generation(
        self,
        enabled: bool,
        orders_per_minute: float = 30.0,
        max_containers_per_order: int = 3,
        store_probability: float = 0.5,
    ) -> None:
        with self._lock:
            if not enabled:
                self._order_generator = None
                return
            self._order_generator = RandomOrderGenerator(
                self._warehouse,
                self._rng,
                orders_per_minute=orders_per_minute,
                max_containers_per_order=max_containers_per_order,
                store_probability=store_probability,
            )

    # Snapshots for visualization

    def get_layout(self) -> dict:
        """Static part of the warehouse, changes only on reset."""
        with self._lock:
            if self._layout is not None:
                return self._layout
            wh = self._warehouse
            storage_cells = wh.warehouse_map.get_storage_cells()
            self._layout = {
                "width": wh.width,
                "height": wh.height,
                "obstacles": sorted(wh.get_obstacle_positions()),
                "input_depots": sorted(wh.get_input_depot_positions()),
                "output_depots": sorted(wh.get_output_depot_positions()),
                "output_depot_zone": sorted(wh.get_output_depot_zone()),
                "storage_cells": [
                    {"pos": pos, "max_capacity": cell.max_capacity}
                    for pos, cell in sorted(storage_cells.items())
                ],
                "max_robots": len(self._robot_manager.get_robots()),
                "tick_time": config_manager.tick_time,
                "model": self._decision_manager.model_name,
            }
            return self._layout

    def _get_metrics(self) -> dict:
        tasks = self._task_manager.get_all_tasks()
        completed = [t for t in tasks if t.status == TaskStatus.COMPLETED]
        durations = [
            (t.finished_tick - t.created_tick) * config_manager.tick_time
            for t in completed
        ]
        order_infos = self._order_manager.get_all_order_infos()
        order_counts = {s: 0 for s in OrderStatus}
        for info in order_infos:
            order_counts[info.order_status] += 1
        minutes = self.sim_time / 60
        return {
            "tasks_completed": len(completed),
            "tasks_in_progress": sum(t.status == TaskStatus.IN_PROGRESS for t in tasks),
            "tasks_queued": sum(t.status == TaskStatus.QUEUED for t in tasks),
            "tasks_canceled": sum(t.status == TaskStatus.CANCELED for t in tasks),
            "avg_task_time": sum(durations) / len(durations) if durations else None,
            "tasks_per_minute": len(completed) / minutes if minutes > 0 else 0.0,
            "efficiency": self._robot_manager.travel_efficiency(),
            "orders": order_counts,
            "active_robots": len(self._robot_manager.get_active_robots()),
            "free_spaces": self._warehouse.available_free_spaces,
        }

    def get_state(
        self,
        include_storage: bool = True,
        tick_fraction: float = 0.0,
        include_orders: bool = True,
        storage_counts: bool = False,
    ) -> dict:
        """Dynamic part of the simulation, call after every tick batch.

        `storage_counts` keeps only how many containers each cell holds.
        """
        with self._lock:
            robots = self._robot_manager.get_active_robots()
            state = {
                "tick": self._tick,
                "time": self.sim_time,
                "status": self._status,
                "robots": [
                    r.to_dict(tick_fraction)
                    | {
                        "manual": self._robot_manager.is_manual(r.id),
                        "manual_target": (
                            list(target)
                            if (target := self._robot_manager.manual_target(r.id))
                            else None
                        ),
                    }
                    for r in robots
                ],
                "metrics": self._get_metrics(),
            }
            if include_orders:
                state["orders"] = [
                    info.to_dict()
                    for info in self._order_manager.get_all_order_infos()
                ]
            if include_storage:
                cells = sorted(
                    self._warehouse.warehouse_map.get_storage_cells().items()
                )
                if storage_counts:
                    state["storage_cells"] = [
                        {"pos": pos, "count": len(cell.containers)}
                        for pos, cell in cells
                    ]
                else:
                    state["storage_cells"] = [
                        {
                            "pos": pos,
                            "containers": [c.to_dict() for c in cell.containers],
                            "reserved_slots": cell.reserved_slots,
                        }
                        for pos, cell in cells
                    ]
            return state

    def get_container_catalog(self) -> list[dict]:
        with self._lock:
            return self._warehouse.get_container_catalog()
