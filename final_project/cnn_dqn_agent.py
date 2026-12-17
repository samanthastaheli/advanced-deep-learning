"""Train a CNN-based Deep Q-Network (DQN) on the FarmEnv Gymnasium task.

Put this file beside farm_env.py, then run:
    python cnn_dqn_agent.py --days 500

Requires: numpy, gymnasium, and pytorch.
"""
from __future__ import annotations

import argparse
import random
from datetime import datetime
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from farm_env import FarmEnv


@dataclass
class Transition:
    grid: np.ndarray
    vec: np.ndarray
    action: int
    reward: float
    next_grid: np.ndarray
    next_vec: np.ndarray
    done: bool
    action_mask: np.ndarray
    next_action_mask: np.ndarray


class ReplayBuffer:
    """A bounded buffer of transitions sampled uniformly for DQN updates."""

    def __init__(self, capacity: int, seed: int):
        self.data: deque[Transition] = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def add(self, transition: Transition) -> None:
        self.data.append(transition)

    def sample(self, batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
        indices = self.rng.choice(len(self.data), size=batch_size, replace=False)
        batch = [self.data[int(i)] for i in indices]
        return {
            "grid": torch.as_tensor(np.stack([t.grid for t in batch]), device=device),
            "vec": torch.as_tensor(np.stack([t.vec for t in batch]), device=device),
            "action": torch.as_tensor([t.action for t in batch], dtype=torch.long, device=device),
            "reward": torch.as_tensor([t.reward for t in batch], dtype=torch.float32, device=device),
            "next_grid": torch.as_tensor(np.stack([t.next_grid for t in batch]), device=device),
            "next_vec": torch.as_tensor(np.stack([t.next_vec for t in batch]), device=device),
            "done": torch.as_tensor([t.done for t in batch], dtype=torch.float32, device=device),
            "next_action_mask": torch.as_tensor(np.stack([t.next_action_mask for t in batch]), dtype=torch.bool, device=device),
        }

    def __len__(self) -> int:
        return len(self.data)


class CNNQNetwork(nn.Module):
    def __init__(self, grid_shape, vec_size, n_actions):
        super().__init__()
        channels, height, width = grid_shape

        self.conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        conv_size = 32 * height * width
        self.shared = nn.Sequential(
            nn.Linear(conv_size + vec_size, 256),
            nn.ReLU(),
        )
        self.value = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
        self.advantage = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, grid, vec):
        spatial = self.conv(grid).flatten(start_dim=1)
        features = self.shared(torch.cat((spatial, vec), dim=1))

        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)


class CNNDQNAgent:
    """CNN-DQN learner with online/target networks and a replay buffer."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        n_actions: int,
        *,
        seed: int = 0,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        replay_capacity: int = 20_000,
        batch_size: int = 64,
        learning_starts: int = 1_000,
        target_update_steps: int = 500,
        device: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.gamma = gamma
        self.batch_size = batch_size
        self.learning_starts = learning_starts
        self.target_update_steps = target_update_steps
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)
        self.steps = 0

        grid_shape = tuple(observation_space["grid"].shape)
        vec_size = int(observation_space["vec"].shape[0])
        torch.manual_seed(seed)
        self.online = CNNQNetwork(grid_shape, vec_size, n_actions).to(self.device)
        self.target = CNNQNetwork(grid_shape, vec_size, n_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.replay = ReplayBuffer(replay_capacity, seed)

    def act(self, observation: dict[str, np.ndarray], epsilon: float = 0.0,
            action_mask: np.ndarray | None = None) -> int:
        mask = np.ones(self.n_actions, dtype=bool) if action_mask is None else np.asarray(action_mask, dtype=bool)
        valid_actions = np.flatnonzero(mask)
        if len(valid_actions) == 0:
            raise ValueError("action_mask must allow at least one action")
        if self.rng.random() < epsilon:
            return int(self.rng.choice(valid_actions))
        grid = torch.as_tensor(observation["grid"], dtype=torch.float32, device=self.device).unsqueeze(0)
        vec = torch.as_tensor(observation["vec"], dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.online(grid, vec).squeeze(0)
            q_values[~torch.as_tensor(mask, dtype=torch.bool, device=self.device)] = -torch.inf
            return int(q_values.argmax().item())

    def remember(
        self,
        observation: dict[str, np.ndarray],
        action: int,
        reward: float,
        next_observation: dict[str, np.ndarray],
        done: bool,
        action_mask: np.ndarray | None = None,
        next_action_mask: np.ndarray | None = None,
    ) -> None:
        self.replay.add(
            Transition(
                grid=np.asarray(observation["grid"], dtype=np.float32).copy(),
                vec=np.asarray(observation["vec"], dtype=np.float32).copy(),
                action=int(action),
                reward=float(reward),
                next_grid=np.asarray(next_observation["grid"], dtype=np.float32).copy(),
                next_vec=np.asarray(next_observation["vec"], dtype=np.float32).copy(),
                done=bool(done),
                action_mask=(np.ones(self.n_actions, dtype=bool) if action_mask is None else np.asarray(action_mask, dtype=bool).copy()),
                next_action_mask=(np.ones(self.n_actions, dtype=bool) if next_action_mask is None else np.asarray(next_action_mask, dtype=bool).copy()),
            )
        )

    def learn(self) -> float | None:
        """
        Waits at least 1000 stored transitions before sampling a batch of 64 samples.
        """
        self.steps += 1
        if len(self.replay) < max(self.learning_starts, self.batch_size):
            return None

        batch = self.replay.sample(self.batch_size, self.device)
        q_values = self.online(batch["grid"], batch["vec"])
        chosen_q = q_values.gather(1, batch["action"].unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # double Q-learning: online network chooses the best legal next action, target network evaluates that action.
            # Online network chooses the best legal next action.
            next_online_q = self.online(batch["next_grid"], batch["next_vec"])
            next_online_q = next_online_q.masked_fill(
                ~batch["next_action_mask"], -torch.inf
            )
            next_actions = next_online_q.argmax(dim=1, keepdim=True)

            # Target network evaluates that action.
            next_target_q = self.target(batch["next_grid"], batch["next_vec"])
            next_q = next_target_q.gather(1, next_actions).squeeze(1)

            target_q = batch["reward"] + self.gamma * (1.0 - batch["done"]) * next_q

            # without double Q-learning: target network chooses and evaluates the best legal next action.
            # next_q_values = self.target(batch["next_grid"], batch["next_vec"])
            # next_q_values = next_q_values.masked_fill(
            #     ~batch["next_action_mask"], -torch.inf
            # )
            # next_q = next_q_values.max(dim=1).values

            # target_q = (
            #     batch["reward"]
            #     + self.gamma * (1.0 - batch["done"]) * next_q
            # )

        loss = F.smooth_l1_loss(chosen_q, target_q)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()

        if self.steps % self.target_update_steps == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "model_state_dict": self.online.state_dict(),
                "n_actions": self.n_actions,
                "steps": self.steps,
                "architecture": "cnn",
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        torch.serialization.add_safe_globals([np._core.multiarray.scalar])
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.online.load_state_dict(checkpoint["model_state_dict"])
        self.target.load_state_dict(self.online.state_dict())
        self.steps = int(checkpoint.get("steps", 0))


def epsilon_by_step(step: int, start: float, end: float, decay_steps: int) -> float:
    """Linear exploration schedule from start to end."""
    fraction = min(step / max(decay_steps, 1), 1.0)
    return start + fraction * (end - start)


def train(
    env: gym.Env,
    agent: CNNDQNAgent,
    days: int,
    *,
    seed: int,
    log_file: TextIO | None = None,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_steps: int = 30_000,
    max_steps_per_day: int = 2_000,
) -> list[float]:
    day_returns: list[float] = []
    global_step = 0
    for day in range(days):
        # #  add curriculum learning: gradually increase the difficulty of the environment over time
        # progress = day / max(days - 1, 1)

        # if progress < 1 / 3:
        #     env.obstacle_prob = 0.0   # first third: no obstacles
        # elif progress < 2 / 3:
        #     env.obstacle_prob = 0.05  # second third: fewer obstacles
        # else:
        #     env.obstacle_prob = 0.10  # final third: full difficulty

        observation, info = env.reset(seed=seed + day)
        observation, info = env.reset(seed=seed + day)
        day_return = 0.0
        final_gold = info.get("gold", float("nan"))

        for step_index in range(max_steps_per_day):
            epsilon = epsilon_by_step(global_step, epsilon_start, epsilon_end, epsilon_decay_steps)
            action_mask = info["action_mask"]
            action = agent.act(observation, epsilon, action_mask)
            next_observation, reward, terminated, truncated, next_info = env.step(action)
            # Treat the defensive step cap as an day boundary too.
            done = terminated or truncated or step_index == max_steps_per_day - 1
            agent.remember(observation, action, reward, next_observation, done,
                           action_mask, next_info["action_mask"])
            loss = agent.learn()
            observation = next_observation
            info = next_info
            day_return += float(reward)
            global_step += 1
            final_gold = info.get("gold", final_gold)

            if done:
                break
        else:
            # Guard against a policy that never ends the day or season.
            print(f"Day {day + 1}: reached {max_steps_per_day} steps; ending day.")

        day_returns.append(day_return)
        recent = np.mean(day_returns[-20:])
        loss_text = "n/a" if loss is None else f"{loss:.4f}"
        message = (
            f"Day {day + 1:4d}/{days} | "
            f"return {day_return:7.3f} | gold {final_gold:6.1f} | "
            f"epsilon {epsilon:.3f} | recent mean {recent:7.3f} | loss {loss_text} | "
            f"invalid {info['invalid_actions']} | harvests {info['harvests']}"
        )
        print(message)
        if log_file is not None:
            print(message, file=log_file, flush=True)
    return day_returns


def evaluate(
    env: gym.Env,
    agent: CNNDQNAgent,
    days: int = 20,
    seed: int = 10_000,
    max_steps_per_day: int = 2_000,
    log_file: TextIO | None = None,
) -> tuple[float, float]:
    golds: list[float] = []
    returns: list[float] = []
    for day in range(days):
        observation, info = env.reset(seed=seed + day)
        day_return = 0.0
        for _ in range(max_steps_per_day):
            action = agent.act(observation, epsilon=0.0, action_mask=info["action_mask"])
            observation, reward, terminated, truncated, info = env.step(action)
            day_return += float(reward)
            if terminated or truncated:
                break
        golds.append(float(info["gold"]))
        returns.append(day_return)
    messages = [
        f"Evaluation over {days} days: final gold {np.mean(golds):.1f} ± {np.std(golds):.1f}",
        f"Evaluation mean day return: {np.mean(returns):.3f} ± {np.std(returns):.3f}",
    ]
    for message in messages:
        print(message)
        if log_file is not None:
            print(message, file=log_file, flush=True)
    return float(np.mean(golds)), float(np.mean(returns))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=500, help="Number of training seasons/episodes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-days", type=int, default=20)
    parser.add_argument("--save", type=Path, default=Path("models/dqn_cnn_farm.pt"))
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Text file for this run's training and evaluation results",
    )
    parser.add_argument("--device", type=str, default=None, help="For example: cpu or cuda")
    args = parser.parse_args()

    if args.log is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            args.log = Path("logs") / f"cnn_dqn_training_log_{timestamp}.txt"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = FarmEnv()
    agent = CNNDQNAgent(env.observation_space, env.action_space.n, seed=args.seed, device=args.device)
    with args.log.open("w", encoding="utf-8") as log_file:
        print("Farm CNN-DQN training results", file=log_file)
        print(f"Training episodes: {args.days}", file=log_file)
        print(f"Evaluation episodes: {args.eval_days}", file=log_file)
        print(f"Seed: {args.seed}", file=log_file)
        print(f"Device: {agent.device}", file=log_file)
        print("", file=log_file)
        train(env, agent, args.days, seed=args.seed, log_file=log_file)
        evaluate(
            env,
            agent,
            days=args.eval_days,
            seed=args.seed + 100_000,
            log_file=log_file,
        )
        agent.save(args.save)
        message = f"Saved DQN checkpoint to {args.save}"
        print(message)
        print(message, file=log_file, flush=True)
    print(f"Results log written to {args.log}")
    env.close()


if __name__ == "__main__":
    main()
