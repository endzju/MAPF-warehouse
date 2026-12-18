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

    def _random_containers(self, available_only: bool) -> list[Container]:
        catalog = self._warehouse.get_container_catalog()
        if available_only:
            catalog = [c for c in catalog if c["available"] > 0]
        if not catalog:
            return []
        count = self._rng.randint(1, self.max_containers_per_order)
        picked = self._rng.sample(catalog, min(count, len(catalog)))
        return [self._warehouse.get_container(c["id"]) for c in picked]

    def generate(self, tick_time: float) -> list[IncomingOrder]:
        """Call once per tick, returns orders created during this tick."""
        probability = self.orders_per_minute * tick_time / 60
        orders = []
        while probability > 0:
            if self._rng.random() < probability:
                if self._rng.random() < self.store_probability:
                    containers = self._random_containers(available_only=False)
                    orders.append(IncomingOrder(containers, []))
                else:
                    containers = self._random_containers(available_only=True)
                    orders.append(IncomingOrder([], containers))
            probability -= 1
        return [o for o in orders if o.containers_to_store or o.containers_to_retrieve]
