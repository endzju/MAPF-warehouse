from pathlib import Path

from orders.order_manager import OrderManager
from robots.robot_manager import RobotManager
from simulation.config_manager import config_manager
from utils.enums import SimulationStatus
from warehouse.warehouse import Warehouse


class SimulationManager:
    def __init__(self):
        self._reset()

    def execute_tick(self):
        self._order_manager.execute_tick()
        self._robot_manager.execite_tick()

    def start(self):
        pass

    def end(self):
        pass

    def pause(self):
        pass

    def resume(self):
        pass

    def _reset(self):
        wh_str_path = config_manager.get("WAREHOUSE_PATH")
        wh_path = Path(wh_str_path)
        self._warehouse = Warehouse.load(wh_path)
        self._status = SimulationStatus.STOPPED
        self._order_manager = OrderManager(self.warehouse)
        self._robot_manager = RobotManager(self.warehouse)

    def run(self):
        while True:
            if self._status == SimulationStatus.ACTIVE:
                self._execute_tick()
            elif self._status == SimulationStatus.PAUSED:
                pass
            elif self._status == SimulationStatus.STOPPED:
                break
            else:
                raise Exception("Invalid simulation status")
