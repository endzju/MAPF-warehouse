import json
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from statistics import mean

from filelock import FileLock
from torch import nn
from tqdm import tqdm

from training.agents.action_agent import ActionAgent
from training.core.MultiRobotGridEnv import MultiRobotGridEnv
from training.neural_networks.model_config import ModelConfig


def run_simulation(
    model: nn.Module,
    env: MultiRobotGridEnv,
    render=False,
):
    observations, _ = env.reset()
    if render:
        env.render()
    terminated = False
    truncated = False
    dqn_agent = ActionAgent(model, epsilon=0, epsilon_min=0, decay=0)
    while not (terminated or truncated):
        # 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT, 4=WAIT
        positions = {agent.id: agent.pos for agent in env.agents}
        goals = {
            agent.id: agent.goal_pos
            for agent in env.agents
            if agent.goal_pos is not None
        }
        actions = dqn_agent.get_actions(
            observations, device="cpu", positions=positions, goals=goals
        )
        observations, _, terminated, truncated, _ = env.step(actions)

    return env.avg_manhattan_distance, env.avg_delivery_time


def safe_write_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = Path(__file__).parent.parent / "data" / "eval" / "~global.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(lock_path, timeout=30)

    with lock:
        try:
            with open(path, "r", encoding="utf-8") as f:
                old_data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            old_data = {}
        old_data.update(data)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(old_data, f, indent=4)


def evaluate(
    num_simulations: int,
    env: MultiRobotGridEnv,
    model: nn.Module,
) -> dict:
    """
    Evaluates model, measure delivery time of random order placements.
    """
    manhattan_delivery_times = []
    delivery_times = []
    model.eval()

    for _ in range(num_simulations):
        avg_manhattan_delivery_time, avg_delivery_time = run_simulation(
            model=model,
            env=env,
            render=False,
        )
        manhattan_delivery_times.append(avg_manhattan_delivery_time)
        delivery_times.append(avg_delivery_time)

    avg_delivery_time = mean(delivery_times) if delivery_times else 0.0
    manhattan_sum = sum(manhattan_delivery_times)
    movement_efficiency = (
        sum(delivery_times) / manhattan_sum if manhattan_sum else 0.0
    )
    # A hopeless policy can finish every episode with no completed delivery.
    robot_throughput_per_100ticks = (
        100 / avg_delivery_time * env.max_robots if avg_delivery_time else 0.0
    )
    eval_results = {
        "manhattan_delivery_times": manhattan_delivery_times,
        "avg_manhattan_delivery_time": (
            mean(manhattan_delivery_times) if manhattan_delivery_times else 0.0
        ),
        "delivery_times": delivery_times,
        "avg_delivery_time": avg_delivery_time,
        "movement_efficiency": movement_efficiency,
        "robot_throughput_per_100ticks": robot_throughput_per_100ticks,
        "view_size": env.agent_view_size,
    }
    return eval_results


def _eval_worker(args: tuple) -> ModelConfig:
    config, env_params, num_simulations, data_path = args
    model = config.load_model()
    env = MultiRobotGridEnv(**env_params, stuck_time=6)
    eval_results = evaluate(
        num_simulations=num_simulations,
        env=env,
        model=model,
    )
    data = {env_params["max_robots"]: eval_results}
    safe_write_json(data, data_path)
    return config


def evaluation_data_path(model_config: ModelConfig) -> Path:
    return (
        Path(__file__).parent.parent
        / "data"
        / "eval"
        / model_config.get_model_dir_name()
        / f"{model_config.get_params_string()}.json"
    )


def missing_robot_counts(model_config: ModelConfig, eval_robot_list: list[int]) -> list[int]:
    data_path = evaluation_data_path(model_config)
    if not data_path.exists():
        return list(eval_robot_list)
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    done = {int(key) for key in data}
    return [count for count in eval_robot_list if count not in done]


def terminate_evaluation_pool(executor: ProcessPoolExecutor) -> None:
    """Stops evaluation worker processes so a cancelled run frees the CPUs."""
    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=2)
        if process.is_alive() and hasattr(process, "kill"):
            process.kill()
            process.join(timeout=1)


def run_evaluation(
    model_configs: list[ModelConfig],
    eval_robot_list: list[int],
    num_simulations: int,
    num_processes: int,
    on_progress=None,
    should_stop=None,
) -> None:
    tasks = []
    for model_config in model_configs:
        data_path = evaluation_data_path(model_config)
        missing_num_robots = missing_robot_counts(model_config, eval_robot_list)
        env_params = model_config.get_env_params()
        env_params["step_limit"] = 5000
        for num_robots in missing_num_robots:
            task_env_params = env_params.copy()
            task_env_params["max_robots"] = num_robots
            task_env_params["num_tasks"] = num_robots * 5
            tasks.append((model_config, task_env_params, num_simulations, data_path))
    eval_configs = []
    total = len(tasks)
    if on_progress is not None:
        on_progress(0, total)
    if total == 0:
        return

    executor = ProcessPoolExecutor(max_workers=num_processes)
    futures = []
    stopped = False
    try:
        futures = [executor.submit(_eval_worker, task) for task in tasks]
        pending = set(futures)
        with tqdm(total=total, desc="Evaluating models") as progress:
            while pending:
                if should_stop is not None and should_stop():
                    stopped = True
                    break
                done, pending = wait(
                    pending, timeout=0.2, return_when=FIRST_COMPLETED
                )
                for future in done:
                    try:
                        completed_config = future.result()
                    except Exception:
                        if should_stop is not None and should_stop():
                            stopped = True
                            break
                        raise
                    eval_configs.append(completed_config)
                    progress.update(1)
                    if on_progress is not None:
                        on_progress(len(eval_configs), total)
                if stopped:
                    break
    finally:
        if stopped or (should_stop is not None and should_stop()):
            for future in futures:
                future.cancel()
            terminate_evaluation_pool(executor)
            executor.shutdown(wait=False, cancel_futures=True)
        else:
            executor.shutdown(wait=True)


if __name__ == "__main__":
    pass
