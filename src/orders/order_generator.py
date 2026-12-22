import random

from orders.order_manager import IncomingOrder
from warehouse.container import Container
from warehouse.warehouse import Warehouse


class RandomOrderGenerator:
    """Produces random store / retrieve orders at a given average rate."""

    def __init__(
        self,
        warehouse: Warehouse,
        rng: random.Random,
        orders_per_minute: float = 30.0,
        max_containers_per_order: int = 3,
        store_probability: float = 0.5,
    ):
        self._warehouse = warehouse
        self._rng = rng
        self.orders_per_minute = orders_per_minute
        self.max_containers_per_order = max_containers_per_order
        self.store_probability = store_probability
        self._next_container_id = self._first_free_id()

    def _random_containers(self, available_only: bool) -> list[Container]:
        catalog = self._warehouse.get_container_catalog()
        if available_only:
            catalog = [c for c in catalog if c["available"] > 0]
        if not catalog:
            return []
        count = self._rng.randint(1, self.max_containers_per_order)
        picked = self._rng.sample(catalog, min(count, len(catalog)))
        return [self._warehouse.get_container(c["id"]) for c in picked]

    def _store_containers(self) -> list[Container]:
        """Containers to bring in. An empty warehouse gets new containers."""
        if self._warehouse.available_free_spaces <= 0:
            return []
        catalog = self._warehouse.get_container_catalog()
        if catalog:
            return self._random_containers(available_only=False)
        return self._new_containers()

    def _new_containers(self) -> list[Container]:
        free = self._warehouse.available_free_spaces
        count = self._rng.randint(1, min(self.max_containers_per_order, free))
        containers = []
        for _ in range(count):
            container_id = self._next_container_id
            self._next_container_id += 1
            containers.append(Container(container_id, f"SKU-{container_id:02d}"))
        return containers

    def _first_free_id(self) -> int:
        catalog = self._warehouse.get_container_catalog()
        if not catalog:
            return 1
        return max(item["id"] for item in catalog) + 1

    def _random_order(self) -> IncomingOrder | None:
        if self._rng.random() < self.store_probability:
            containers = self._store_containers()
            if containers:
                return IncomingOrder(containers, [])
            return None
        containers = self._random_containers(available_only=True)
        if containers:
            return IncomingOrder([], containers)
        containers = self._store_containers()
        if containers:
            return IncomingOrder(containers, [])
        return None

    def generate(self, tick_time: float) -> list[IncomingOrder]:
        """Call once per tick, returns orders created during this tick."""
        probability = self.orders_per_minute * tick_time / 60
        orders = []
        while probability > 0:
            if self._rng.random() < probability:
                order = self._random_order()
                if order is not None:
                    orders.append(order)
            probability -= 1
        return orders
