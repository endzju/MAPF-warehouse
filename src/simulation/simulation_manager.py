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

    def reset(self, seed: int | None = None) -> None:
        """Reloads the warehouse map and clears robots and orders.
        MAX_ROBOTS, PLACEMENT_STRATEGY and WAREHOUSE_PATH changes apply here."""
        with self._lock:
            self._reset(seed)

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
            self._status = SimulationStatus.ACTIVE

    def pause(self) -> None:
        with self._lock:
            if self._status == SimulationStatus.ACTIVE:
                self._status = SimulationStatus.PAUSED

    def resume(self) -> None:
        with self._lock:
            if self._status == SimulationStatus.PAUSED:
                self._status = SimulationStatus.ACTIVE

    def end(self) -> None:
        with self._lock:
            self._status = SimulationStatus.STOPPED

    def execute_tick(self) -> None:
        with self._lock:
            self._robot_manager.execute_tick(self._tick)
            if self._order_generator is not None:
                for incoming_order in self._order_generator.generate(
                    config_manager.tick_time
                ):
                    self._order_manager.queue_order(incoming_order, self._tick)
            self._order_manager.execute_tick(self._tick)
            self._tick += 1

    def step(self, num_ticks: int = 1) -> None:
        """Executes ticks regardless of status (manual stepping)."""
        with self._lock:
            for _ in range(num_ticks):
                self.execute_tick()

    def advance(self, num_ticks: int = 1) -> None:
        """Executes ticks only while the simulation is active, e.g. from a timer."""
        with self._lock:
            for _ in range(num_ticks):
                if self._status != SimulationStatus.ACTIVE:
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
            wh = self._warehouse
            storage_cells = wh.warehouse_map.get_storage_cells()
            return {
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
            "orders": order_counts,
            "active_robots": len(self._robot_manager.get_active_robots()),
            "free_spaces": self._warehouse.available_free_spaces,
        }

    def get_state(self, include_storage: bool = True) -> dict:
        """Dynamic part of the simulation, call after every tick batch."""
        with self._lock:
            robots = self._robot_manager.get_active_robots()
            order_infos = self._order_manager.get_all_order_infos()
            state = {
                "tick": self._tick,
                "time": self.sim_time,
                "status": self._status,
                "robots": [r.to_dict() for r in robots],
                "orders": [i.to_dict() for i in order_infos],
                "metrics": self._get_metrics(),
            }
            if include_storage:
                state["storage_cells"] = [
                    {
                        "pos": pos,
                        "containers": [c.to_dict() for c in cell.containers],
                        "reserved_slots": cell.reserved_slots,
                    }
                    for pos, cell in sorted(
                        self._warehouse.warehouse_map.get_storage_cells().items()
                    )
                ]
            return state

    def get_container_catalog(self) -> list[dict]:
        with self._lock:
            return self._warehouse.get_container_catalog()
