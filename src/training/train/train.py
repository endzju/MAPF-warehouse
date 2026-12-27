import copy
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from training.agents.action_agent import ActionAgent
from training.core.MultiRobotGridEnv import MultiRobotGridEnv
from training.neural_networks.architectures.cnn import CNN
from training.neural_networks.architectures.gat import GAT
from training.neural_networks.architectures.mlp import MLP
from training.neural_networks.model_config import ModelConfig
from training.train.device_memory import release_cuda_memory
from training.train.plots import plot_avg_delivery_times
from training.train.replay_buffers import (
    EfficientReplayBuffer,
    GATReplayBuffer,
    ReplayBuffer,
)


def get_window_avg(sequence, window_size):
    window_avg = []
    for i in range(len(sequence) // window_size):
        task_window = sequence[i * window_size : (i + 1) * window_size]
        window_avg.append(sum(task_window) / len(task_window))
    return window_avg


def _agent_positions(env: MultiRobotGridEnv) -> dict[int, tuple[int, int]]:
    return {agent.id: agent.pos for agent in env.agents}


def _agent_goals(env: MultiRobotGridEnv) -> dict[int, tuple[int, int]]:
    return {
        agent.id: agent.goal_pos for agent in env.agents if agent.goal_pos is not None
    }


def _empty_gat_state(num_agents, view_shape, additional_input_size):
    return {
        "views": np.zeros((num_agents, *view_shape), dtype=np.float32),
        "additional_inputs": np.zeros(
            (num_agents, additional_input_size), dtype=np.float32
        ),
        "positions": np.zeros((num_agents, 2), dtype=np.float32),
        "goals": np.zeros((num_agents, 2), dtype=np.float32),
        "active": np.zeros(num_agents, dtype=np.bool_),
    }


def _fill_gat_agent(state, agent_id, obs, position, goal):
    state["views"][agent_id] = obs["view"]
    state["additional_inputs"][agent_id] = obs["additional_input"]
    if position is not None:
        state["positions"][agent_id] = position
    if goal is not None:
        state["goals"][agent_id] = goal
    state["active"][agent_id] = True


def build_gat_transition(
    obs,
    actions,
    rewards,
    next_obs,
    terminated,
    additional_info,
    current_positions,
    next_positions,
    current_goals,
    next_goals,
    dummy_obs,
    num_agents,
    view_shape,
    additional_input_size,
):
    """Pack one joint multi-agent step into GATReplayBuffer.push arguments.

    Agent ids stay on a fixed axis so current and next graphs remain aligned.
    Inactive slots keep zeros and active=False.
    """
    state = _empty_gat_state(num_agents, view_shape, additional_input_size)
    next_state = _empty_gat_state(num_agents, view_shape, additional_input_size)
    joint_actions = np.zeros(num_agents, dtype=np.int64)
    joint_rewards = np.zeros(num_agents, dtype=np.float32)
    joint_dones = np.zeros(num_agents, dtype=np.float32)

    blocked_agents = additional_info["blocked_agents"]
    tasks_done = additional_info["tasks_done"]

    for agent_id, agent_obs in obs.items():
        if agent_id >= num_agents:
            raise NotImplementedError
        if agent_id in blocked_agents:
            continue

        if agent_id not in rewards:
            # Collected back into the depot at the start of the step, so the
            # chosen action was never executed. Close this trajectory. The same
            # id may already have been redeployed and appear in next_obs.
            next_agent_obs = dummy_obs
            done = True
            next_active = False
            reward = 0.0
        elif agent_id in tasks_done:
            next_agent_obs = dummy_obs
            done = True
            next_active = False
            reward = rewards[agent_id]
        elif agent_id in next_obs:
            next_agent_obs = next_obs[agent_id]
            done = terminated
            next_active = True
            reward = rewards[agent_id]
        else:
            continue

        _fill_gat_agent(
            state,
            agent_id,
            agent_obs,
            current_positions.get(agent_id),
            current_goals.get(agent_id),
        )
        joint_actions[agent_id] = actions[agent_id]
        joint_rewards[agent_id] = reward
        joint_dones[agent_id] = float(done)

        if next_active:
            _fill_gat_agent(
                next_state,
                agent_id,
                next_agent_obs,
                next_positions.get(agent_id),
                next_goals.get(agent_id),
            )
        else:
            next_state["views"][agent_id] = next_agent_obs["view"]
            next_state["additional_inputs"][agent_id] = next_agent_obs[
                "additional_input"
            ]
            if agent_id in next_positions:
                next_state["positions"][agent_id] = next_positions[agent_id]
            if agent_id in next_goals:
                next_state["goals"][agent_id] = next_goals[agent_id]

    # Keep the next-step graph complete, including agents that were inactive now.
    for agent_id, agent_obs in next_obs.items():
        if agent_id >= num_agents or next_state["active"][agent_id]:
            continue
        _fill_gat_agent(
            next_state,
            agent_id,
            agent_obs,
            next_positions.get(agent_id),
            next_goals.get(agent_id),
        )

    return state, joint_actions, joint_rewards, next_state, joint_dones


def optimize_model(
    memory: ReplayBuffer,
    batch_size: int,
    policy_net: nn.Module,
    target_net: nn.Module,
    optimizer,
    gamma,
    scaler,
):
    device = next(policy_net.parameters()).device
    tensors = memory.get_tensors(device, batch_size)
    (
        actions,
        rewards,
        dones,
        model_inputs,
        next_model_inputs,
    ) = tensors

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        current_q_values = policy_net(*model_inputs)

        if current_q_values.dim() == 3:
            # GAT Q-values are [B, A, n_actions]; train only currently active agents.
            active = model_inputs[-1]
            chosen_q_values = current_q_values.gather(2, actions).squeeze(-1)
            with torch.no_grad():
                max_next_q_values = target_net(*next_model_inputs).max(dim=2).values
                expected_q_values = rewards + (
                    gamma * max_next_q_values * (1.0 - dones)
                )
            if not active.any():
                return 0.0
            loss = F.mse_loss(chosen_q_values[active], expected_q_values[active])
        else:
            chosen_q_values = current_q_values.gather(1, actions)
            with torch.no_grad():
                max_next_q_values = target_net(*next_model_inputs).max(dim=1).values
                expected_q_values = rewards + (
                    gamma * max_next_q_values * (1.0 - dones)
                )
                expected_q_values = expected_q_values.unsqueeze(1)
            loss = F.mse_loss(chosen_q_values, expected_q_values)

    optimizer.zero_grad(set_to_none=True)

    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
        optimizer.step()

    return loss.item()


def train(
    model_config: ModelConfig,
    env: MultiRobotGridEnv,
    # Train params:
    num_episodes: int,
    device: torch.device,
    epsilon: float,
    epsilon_min: float,
    epsilon_decay: float,
    epsilon_episodes: int,
    best_model_window: int,
    # Config params:
    batch_size: int,
    num_batches: int,
    buffer_length: int,
    target_update_interval: int,
    gamma: float,
    # Other params:
    verbose: int = 1,
    plot: bool = True,
    lr=1e-4,
    should_stop: Callable[[], bool] | None = None,
    on_episode: Callable[[int, int], None] | None = None,
) -> tuple[list[nn.Module], list[float], list[float]]:
    """
    Train a model.

    Returns:
        list[nn.Module]: List of trained models.
        list[float]: List of completed tasks per episode.
        list[float]: List of steps per episode.

    """

    nn_path = Path(__file__).parent.parent / "neural_networks"
    plot_path = nn_path / "plots" / model_config.get_model_dir_name()
    plot_path.mkdir(exist_ok=True, parents=True)

    model = None
    policy_net = None
    target_net = None
    optimizer = None
    scaler = None
    memory: ReplayBuffer | None = None
    agent_brain = None
    best_model = None
    try:
        model = model_config.build_model()
        policy_net = model.to(device)
        target_net = copy.deepcopy(model).to(device)
        policy_net.train()
        target_net.eval()

        optimizer = torch.optim.Adam(policy_net.parameters(), lr=lr)
        scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
        if model_config.model_class in [MLP, CNN]:
            memory = EfficientReplayBuffer(
                capacity=buffer_length,
                view_shape=model_config.get_view_input_shape(),
                additional_input_shape=(model_config.get_additional_input_size(),),
            )
        elif model_config.model_class in [GAT]:
            memory = GATReplayBuffer(
                capacity=buffer_length,
                num_agents=model_config.num_robots,
                view_shape=model_config.get_view_input_shape(),
                additional_input_shape=(model_config.get_additional_input_size(),),
            )
        else:
            raise NotImplementedError

        agent_brain = ActionAgent(
            model=policy_net,
            epsilon=epsilon,
            epsilon_min=epsilon_min,
            decay=epsilon_decay,
        )

        completed_tasks = [0] * num_episodes
        avg_delivery_times = [0] * num_episodes
        avg_manhattan_times = [0] * num_episodes

        best_completed_tasks = -1
        best_ratio = -1

        tic = time.time()
        completed_episodes = 0
        stopped = False
        for episode in range(num_episodes):
            if should_stop is not None and should_stop():
                stopped = True
                break
            if episode > epsilon_episodes:
                agent_brain.epsilon = 0
            obs, _ = env.reset()
            done = False
            if verbose > 0:
                print(
                    f"-Episode: {episode}, epsilon: {agent_brain.epsilon:.5f}", end=""
                )
            simulation_tic = time.time()
            action_time = 0
            env_step_time = 0
            memory_push_time = 0
            policy_net.to("cpu")
            while not done:
                if should_stop is not None and should_stop():
                    stopped = True
                    break
                action_tic = time.time()
                # Snapshot positions before acting so GAT edges match the current graph.
                current_positions = _agent_positions(env)
                current_goals = _agent_goals(env)
                actions = agent_brain.get_actions(
                    obs_dict=obs,
                    device="cpu",
                    positions=current_positions,
                    goals=current_goals,
                )
                action_time += time.time() - action_tic
                step_tic = time.time()
                next_obs, rewards, terminated, truncated, additional_info = env.step(
                    actions
                )
                env_step_time += time.time() - step_tic
                done = terminated or truncated
                if done:
                    if verbose > 0:
                        print(
                            f", tasks completed: {env.get_num_tasks_completed()}/{len(env.tasks)}",
                            end="",
                        )
                    tasks_completed = env.get_num_tasks_completed()
                    completed_tasks[episode] = tasks_completed
                    avg_delivery_times[episode] = (
                        tasks_completed * env.avg_delivery_time
                        + (len(env.tasks) - tasks_completed) * env.step_limit
                    ) / len(env.tasks)
                    avg_manhattan_times[episode] = env.avg_manhattan_distance

                memory_push_tic = time.time()
                if isinstance(memory, GATReplayBuffer):
                    if obs:
                        memory.push(
                            *build_gat_transition(
                                obs=obs,
                                actions=actions,
                                rewards=rewards,
                                next_obs=next_obs,
                                terminated=terminated,
                                additional_info=additional_info,
                                current_positions=current_positions,
                                next_positions=_agent_positions(env),
                                current_goals=current_goals,
                                next_goals=_agent_goals(env),
                                dummy_obs=env._get_obs(dummy=True),
                                num_agents=model_config.num_robots,
                                view_shape=model_config.get_view_input_shape(),
                                additional_input_size=model_config.get_additional_input_size(),
                            )
                        )
                else:
                    for agent_id in obs:
                        if agent_id in additional_info["blocked_agents"]:
                            continue
                        if agent_id not in rewards:
                            # Same depot recycle case as GAT packing.
                            memory.push(
                                obs[agent_id],
                                actions[agent_id],
                                0.0,
                                env._get_obs(dummy=True),
                                True,
                            )
                        elif agent_id in additional_info["tasks_done"]:
                            memory.push(
                                obs[agent_id],
                                actions[agent_id],
                                rewards[agent_id],
                                env._get_obs(dummy=True),
                                True,
                            )
                        elif agent_id in next_obs:
                            memory.push(
                                obs[agent_id],
                                actions[agent_id],
                                rewards[agent_id],
                                next_obs[agent_id],
                                terminated,
                            )
                memory_push_time += time.time() - memory_push_tic
                obs = next_obs
            if stopped:
                break
            if verbose > 0:
                print(f", simulation: {time.time() - simulation_tic:.2f}s", end="")
            if verbose > 1:
                print(f"(action: {action_time:.2f}s", end="")
                print(f", env step: {env_step_time:.2f}s", end="")
                print(f", memory push: {memory_push_time:.2f}s)", end="")

            # Score the window and snapshot the policy that just played it,
            # before this episode's gradient updates.
            if (episode + 1) % best_model_window == 0:
                start = episode - best_model_window + 1
                stop = episode + 1
                sum_delivery_time = sum(avg_delivery_times[start:stop])
                sum_manhattan_distance = sum(avg_manhattan_times[start:stop])
                avg_window_completed_tasks = (
                    sum(completed_tasks[start:stop]) / best_model_window
                )
                ratio = sum_manhattan_distance / (sum_delivery_time + 0.0001)
                if (
                    avg_window_completed_tasks > best_completed_tasks
                    or avg_window_completed_tasks == best_completed_tasks
                    and ratio > best_ratio
                ):
                    best_model = copy.deepcopy(policy_net).cpu()
                    best_completed_tasks = avg_window_completed_tasks
                    best_ratio = ratio

            optimize_tic = time.time()
            sample_time = 0
            policy_net.to(device)
            for _ in range(num_batches if len(memory) else 0):
                if should_stop is not None and should_stop():
                    stopped = True
                    break
                sample_tic = time.time()
                # batch = memory.sample(batch_size)
                sample_time += time.time() - sample_tic
                optimize_model(
                    memory,
                    batch_size,
                    policy_net,
                    target_net,
                    optimizer,
                    gamma,
                    scaler,
                )
            if stopped:
                completed_episodes = episode + 1
                if on_episode is not None:
                    on_episode(completed_episodes, num_episodes)
                break
            if verbose > 0:
                print(f", optimize: {time.time() - optimize_tic:.2f}s", end="")
                print(f", episode time: {time.time() - tic:.2f}s-", end="\r")
            tic = time.time()
            agent_brain.update_epsilon()

            # Every {target_update_interval} episodes update Target Network and add model to history
            if (episode + 1) % target_update_interval == 0:
                target_net.load_state_dict(policy_net.state_dict())
            completed_episodes = episode + 1
            if on_episode is not None:
                on_episode(completed_episodes, num_episodes)
            break
        if verbose > 0:
            print(f", optimize: {time.time() - optimize_tic:.2f}s", end="")
            print(f", episode time: {time.time() - tic:.2f}s-", end="\n")
        tic = time.time()
        agent_brain.update_epsilon()
        print()

        if best_model is None and completed_episodes:
            best_model = copy.deepcopy(policy_net).cpu()

        avg_completed_tasks = get_window_avg(completed_tasks, best_model_window)
        window_avg_delivery_times = get_window_avg(
            avg_delivery_times, best_model_window
        )
        window_avg_manhattan_times = get_window_avg(
            avg_manhattan_times, best_model_window
        )

        if plot:
            plot_avg_delivery_times(
                avg_delivery_times=window_avg_delivery_times,
                avg_manhattan_times=window_avg_manhattan_times,
                path=plot_path,
                checkpoint_name=model_config.get_params_string(),
                window_size=best_model_window,
            )

        return (
            best_model,
            avg_completed_tasks,
            window_avg_delivery_times,
            window_avg_manhattan_times,
        )
    finally:
        policy_net = None
        target_net = None
        optimizer = None
        scaler = None
        memory = None
        agent_brain = None
        model = None
        release_cuda_memory()


def _train_worker(args: tuple) -> ModelConfig:
    config, force_train = args
    should_train = force_train or not config.get_model_path().exists()
    if not should_train:
        return config

    env = MultiRobotGridEnv(**config.get_env_params(), stuck_time=6)
    train_results = train(
        env=env,
        model_config=config,
        **config.get_train_params(),
    )
    best_trained_model, _, _, _ = train_results
    if best_trained_model is None:
        return config
    model_path = config.get_model_path()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_trained_model.state_dict(), model_path)
    return config


def run_training(
    model_configs: list[ModelConfig],
    force_train: bool,
    num_processes: int,
) -> list[tuple[list[nn.Module], list[int], list[int]]]:
    """
    Runs models training.
    """
    tasks = []
    for config in model_configs:
        if config.get_model_path().exists() and not force_train:
            continue
        tasks.append((config, force_train))
    trained_configs = []

    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        futures = [executor.submit(_train_worker, task) for task in tasks]
        for future in tqdm(
            as_completed(futures), total=len(tasks), desc="Training models"
        ):
            completed_config = future.result()
            trained_configs.append(completed_config)


if __name__ == "__main__":
    pass
