import threading
import time

from simulation.config_manager import config_manager
from simulation.simulation_manager import SimulationManager
from utils.enums import SimulationStatus

# One shared simulation for the process. Created on first use so the other
# pages do not load the neural network.
_simulation: SimulationManager | None = None

_clock_lock = threading.Lock()
_last_wall: float | None = None
_owed = 0.0


def get_simulation() -> SimulationManager:
    global _simulation
    if _simulation is None:
        _simulation = SimulationManager(seed=0)
        # Gives the map something to move when Start is pressed.
        _simulation.set_order_generation(True, orders_per_minute=30)
    return _simulation


def current_status() -> SimulationStatus:
    """Stopped when the simulation has not been created yet."""
    if _simulation is None:
        return SimulationStatus.STOPPED
    return _simulation.status


def reload_after_config() -> None:
    """Rebuilds the live simulation from the saved config.

    Does nothing until the simulation page has created the simulation.
    """
    if _simulation is None:
        return
    if _simulation.status != SimulationStatus.STOPPED:
        raise RuntimeError(
            "Configuration can change only while the simulation is stopped."
        )
    _simulation.reset(seed=_simulation.seed)
    _simulation.set_order_generation(True, orders_per_minute=30)
    reset_realtime_clock()


def reset_realtime_clock() -> None:
    """Starts measuring wall time from now. Call on Start and Resume."""
    global _last_wall, _owed
    with _clock_lock:
        _last_wall = time.monotonic()
        _owed = 0.0


def advance_realtime() -> None:
    """Runs every tick that elapsed wall time says is due."""
    global _last_wall, _owed
    simulation = get_simulation()
    tick_time = config_manager.tick_time
    with _clock_lock:
        if simulation.status not in (
            SimulationStatus.ACTIVE,
            SimulationStatus.STOPPING,
        ):
            _last_wall = None
            _owed = 0.0
            return
        now = time.monotonic()
        if _last_wall is None:
            _last_wall = now
            return
        _owed += now - _last_wall
        _last_wall = now
        ticks = int(_owed / tick_time)
        _owed -= ticks * tick_time
        if ticks:
            simulation.advance(ticks)


def tick_fraction() -> float:
    """How far the clock is toward the next tick, from 0 to 1."""
    tick_time = config_manager.tick_time
    if tick_time <= 0:
        return 0.0
    simulation = get_simulation()
    with _clock_lock:
        if simulation.status not in (
            SimulationStatus.ACTIVE,
            SimulationStatus.STOPPING,
        ):
            return 0.0
        return min(1.0, max(0.0, _owed / tick_time))
