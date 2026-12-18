from collections import deque

from orders.task import Task
from orders.task_manager import TaskManager
from utils.enums import OrderStatus, TaskType
from warehouse.container import Container
from warehouse.warehouse import Warehouse


class Order:
    def __init__(self, id: int, tasks: list[Task], created_tick: int = 0):
        self._id = id
        self._tasks = tasks
        self._created_tick = created_tick
        self._finished_tick: int | None = None

    @property
    def id(self) -> int:
        return self._id

    @property
    def tasks(self) -> list[Task]:
        return self._tasks

    @property
    def created_tick(self) -> int:
        return self._created_tick

    @property
    def finished_tick(self) -> int | None:
        return self._finished_tick

    def finish(self, tick: int) -> None:
        self._finished_tick = tick

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Order) and self.id == other.id

    def __hash__(self) -> int:
        return hash(self._id)


class IncomingOrder:
    def __init__(
        self,
        containers_to_store: list[Container],
        containers_to_retrieve: list[Container],
    ):
        self._containers_to_store = containers_to_store
        self._containers_to_retrieve = containers_to_retrieve

    @property
    def containers_to_store(self) -> list[Container]:
        return self._containers_to_store

    @property
    def containers_to_retrieve(self) -> list[Container]:
        return self._containers_to_retrieve


class OrderInfo:
    def __init__(
        self,
        order_id: int,
        order_status: OrderStatus,
        num_completed: int,
        num_total: int,
        created_tick: int,
        finished_tick: int | None,
    ):
        self._order_id = order_id
        self._order_status = order_status
        self._num_completed = num_completed
        self._num_total = num_total
        self._created_tick = created_tick
        self._finished_tick = finished_tick

    @property
    def order_id(self) -> int:
        return self._order_id

    @property
    def order_status(self) -> OrderStatus:
        return self._order_status

    @property
    def num_completed(self) -> int:
        return self._num_completed

    @property
    def num_total(self) -> int:
        return self._num_total

    @property
    def created_tick(self) -> int:
        return self._created_tick

    @property
    def finished_tick(self) -> int | None:
        return self._finished_tick

    def to_dict(self) -> dict:
        return {
            "order_id": self._order_id,
            "order_status": self._order_status,
            "num_completed": self._num_completed,
            "num_total": self._num_total,
            "created_tick": self._created_tick,
            "finished_tick": self._finished_tick,
        }


class OrderManager:
    """Orders reserve warehouse space and containers when they are queued,
    so a queued order is guaranteed to be executable once activated."""

    ERROR_EMPTY_ORDER = -1
    ERROR_NO_SPACE = -5
    ERROR_MISSING_CONTAINERS = -10

    def __init__(self, warehouse: Warehouse, task_manager: TaskManager):
        self._warehouse = warehouse
        self._task_manager = task_manager
        self._queued_orders: deque[Order] = deque()
        self._active_orders: dict[int, Order] = {}
        self._completed_orders: dict[int, Order] = {}
        self._canceled_orders: dict[int, Order] = {}
        self._all_orders: dict[int, Order] = {}
        self._next_id = 1

    def _get_next_id(self) -> int:
        self._next_id += 1
        return self._next_id - 1

    def _create_tasks(self, incoming_order: IncomingOrder, tick: int) -> list[Task]:
        tasks = []
        for c in incoming_order.containers_to_retrieve:
            tasks.append(self._task_manager.create_task(c, TaskType.RETRIEVE, tick))
        for c in incoming_order.containers_to_store:
            tasks.append(self._task_manager.create_task(c, TaskType.STORE, tick))
        return tasks

    def _incoming_order_validation(self, incoming_order: IncomingOrder) -> int:
        """
        0       - valid order
        -1      - order has no containers
        -5      - not enough space to store
        -10     - requested containers not present in warehouse
        """
        if not incoming_order.containers_to_store and not (
            incoming_order.containers_to_retrieve
        ):
            return self.ERROR_EMPTY_ORDER
        can_store = self._warehouse.is_able_to_store_containers(
            incoming_order.containers_to_store
        )
        if not can_store:
            return self.ERROR_NO_SPACE
        can_retrieve = self._warehouse.is_able_to_retrieve_containers(
            incoming_order.containers_to_retrieve
        )
        if not can_retrieve:
            return self.ERROR_MISSING_CONTAINERS
        return 0

    def queue_order(self, incoming_order: IncomingOrder, tick: int = 0) -> int:
        """
        id > 0  - valid order, returning order id
        -1      - order has no containers
        -5      - not enough space to store
        -10     - requested containers not present in warehouse
        """
        err_num = self._incoming_order_validation(incoming_order)
        if err_num != 0:
            return err_num
        reserved = self._warehouse.try_reserve(
            len(incoming_order.containers_to_store),
            incoming_order.containers_to_retrieve,
        )
        if not reserved:
            raise RuntimeError("Reservation failed for a validated order")
        tasks = self._create_tasks(incoming_order, tick)
        order = Order(id=self._get_next_id(), tasks=tasks, created_tick=tick)
        self._queued_orders.append(order)
        self._all_orders[order.id] = order
        return order.id

    def _get_order_status(self, order_id: int) -> OrderStatus:
        if order_id in self._active_orders:
            return OrderStatus.IN_PROGRESS
        if order_id in self._completed_orders:
            return OrderStatus.COMPLETED
        if order_id in self._canceled_orders:
            return OrderStatus.CANCELED
        return OrderStatus.QUEUED

    def get_order_info(self, order_id: int) -> OrderInfo | None:
        if order_id not in self._all_orders:
            return None
        order = self._all_orders[order_id]
        return OrderInfo(
            order_id=order.id,
            order_status=self._get_order_status(order.id),
            num_completed=sum(t.is_completed() for t in order.tasks),
            num_total=len(order.tasks),
            created_tick=order.created_tick,
            finished_tick=order.finished_tick,
        )

    def _release_task_reservation(self, task: Task) -> None:
        if task.task_type == TaskType.STORE:
            self._warehouse.cancel_reservation(1, [])
        else:
            self._warehouse.cancel_reservation(0, [task.container])

    def cancel_order(self, order_id: int, tick: int = 0) -> bool:
        """
        False -> order not found or already finished
        True -> success

        A robot still moving drops whatever it carries into the warehouse
        and leaves. A robot that already started leaving finishes the exit.
        """
        if order_id not in self._all_orders:
            return False
        order = self._all_orders[order_id]
        if order_id in self._active_orders:
            self._active_orders.pop(order_id)
            for t in order.tasks:
                if self._task_manager.cancel_task(t.id, tick):
                    self._release_task_reservation(t)
        elif order in self._queued_orders:
            self._queued_orders.remove(order)
            for t in order.tasks:
                t.cancel(tick)
                self._release_task_reservation(t)
        else:
            return False
        order.finish(tick)
        self._canceled_orders[order_id] = order
        return True

    def get_all_orders(self) -> list[Order]:
        return list(self._all_orders.values())

    def get_all_order_infos(self) -> list[OrderInfo]:
        return [self.get_order_info(order_id) for order_id in self._all_orders]

    def _check_completed_orders(self, tick: int) -> None:
        completed = [
            order
            for order in self._active_orders.values()
            if all(t.is_completed() for t in order.tasks)
        ]
        for order in completed:
            self._active_orders.pop(order.id)
            order.finish(tick)
            self._completed_orders[order.id] = order

    def _try_activate_order(self) -> None:
        if self._task_manager.has_task_queued() or not self._queued_orders:
            return
        order = self._queued_orders.popleft()
        self._active_orders[order.id] = order
        for t in order.tasks:
            self._task_manager.queue_task(t)

    def execute_tick(self, tick: int) -> None:
        # Check if any tasks are completed and move them to the completed orders list.
        self._check_completed_orders(tick)
        # Add new orders to active orders if there is space in the task manager.
        self._try_activate_order()
        # Deploy robots for queued tasks.
        self._task_manager.execute_tick(tick)
