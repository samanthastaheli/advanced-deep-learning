"""Train an MLP-based Deep Q-Network (DQN) on the FarmEnv Gymnasium task.

Put this file beside farm_env.py, then run:
    python dqn_agent.py --episodes 500

Requires: numpy, gymnasium, and pytorch.
"""
from __future__ import annotations

import argparse
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
        }

    def __len__(self) -> int:
        return len(self.data)


class MLPQNetwork(nn.Module):
    """An MLP that maps the flattened farm grid and state vector to action values."""

    def __init__(self, grid_shape: tuple[int, ...], vec_size: int, n_actions: int):
        super().__init__()
        input_size = int(np.prod(grid_shape)) + vec_size
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, grid: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.cat((grid.flatten(start_dim=1), vec), dim=1))


class DQNAgent:
    """DQN learner with an online network, target network, and replay buffer."""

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
        self.online = MLPQNetwork(grid_shape, vec_size, n_actions).to(self.device)
        self.target = MLPQNetwork(grid_shape, vec_size, n_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.replay = ReplayBuffer(replay_capacity, seed)

    def act(self, observation: dict[str, np.ndarray], epsilon: float = 0.0) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        grid = torch.as_tensor(observation["grid"], dtype=torch.float32, device=self.device).unsqueeze(0)
        vec = torch.as_tensor(observation["vec"], dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return int(self.online(grid, vec).argmax(dim=1).item())

    def remember(
        self,
        observation: dict[str, np.ndarray],
        action: int,
        reward: float,
        next_observation: dict[str, np.ndarray],
        done: bool,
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
            )
        )

    def learn(self) -> float | None:
        self.steps += 1
        if len(self.replay) < max(self.learning_starts, self.batch_size):
            return None

        batch = self.replay.sample(self.batch_size, self.device)
        q_values = self.online(batch["grid"], batch["vec"])
        chosen_q = q_values.gather(1, batch["action"].unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target(batch["next_grid"], batch["next_vec"]).max(dim=1).values
            target_q = batch["reward"] + self.gamma * (1.0 - batch["done"]) * next_q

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
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.online.load_state_dict(checkpoint["model_state_dict"])
        self.target.load_state_dict(self.online.state_dict())
        self.steps = int(checkpoint.get("steps", 0))


def epsilon_by_step(step: int, start: float, end: float, decay_steps: int) -> float:
    """Linear exploration schedule from start to end."""
    fraction = min(step / max(decay_steps, 1), 1.0)
    return start + fraction * (end - start)


def train(
    env: gym.Env,
    agent: DQNAgent,
    episodes: int,
    *,
    seed: int,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_steps: int = 30_000,
    max_steps_per_episode: int = 2_000,
) -> list[float]:
    episode_returns: list[float] = []
    global_step = 0
    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        episode_return = 0.0
        final_gold = info.get("gold", float("nan"))

        for step_index in range(max_steps_per_episode):
            epsilon = epsilon_by_step(global_step, epsilon_start, epsilon_end, epsilon_decay_steps)
            action = agent.act(observation, epsilon)
            next_observation, reward, terminated, truncated, info = env.step(action)
            # Treat the defensive step cap as an episode boundary too.
            done = terminated or truncated or step_index == max_steps_per_episode - 1
            agent.remember(observation, action, reward, next_observation, done)
            loss = agent.learn()
            observation = next_observation
            episode_return += float(reward)
            global_step += 1
            final_gold = info.get("gold", final_gold)

            if done:
                break
        else:
            # Guard against a policy that never ends the day or season.
            print(f"Episode {episode + 1}: reached {max_steps_per_episode} steps; ending episode.")

        episode_returns.append(episode_return)
        recent = np.mean(episode_returns[-20:])
        loss_text = "n/a" if loss is None else f"{loss:.4f}"
        print(
            f"Episode {episode + 1:4d}/{episodes} | "
            f"return {episode_return:7.3f} | gold {final_gold:6.1f} | "
            f"epsilon {epsilon:.3f} | recent mean {recent:7.3f} | loss {loss_text}"
        )
    return episode_returns


def evaluate(
    env: gym.Env,
    agent: DQNAgent,
    episodes: int = 20,
    seed: int = 10_000,
    max_steps_per_episode: int = 2_000,
) -> tuple[float, float]:
    golds: list[float] = []
    returns: list[float] = []
    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        episode_return = 0.0
        for _ in range(max_steps_per_episode):
            action = agent.act(observation, epsilon=0.0)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            if terminated or truncated:
                break
        golds.append(float(info["gold"]))
        returns.append(episode_return)
    print(f"Evaluation over {episodes} episodes: final gold {np.mean(golds):.1f} ± {np.std(golds):.1f}")
    print(f"Evaluation mean episode return: {np.mean(returns):.3f} ± {np.std(returns):.3f}")
    return float(np.mean(golds)), float(np.mean(returns))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--save", type=Path, default=Path("dqn_mlp_farm.pt"))
    parser.add_argument("--device", type=str, default=None, help="For example: cpu or cuda")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = FarmEnv()
    agent = DQNAgent(env.observation_space, env.action_space.n, seed=args.seed, device=args.device)
    train(env, agent, args.episodes, seed=args.seed)
    evaluate(env, agent, episodes=args.eval_episodes, seed=args.seed + 100_000)
    agent.save(args.save)
    print(f"Saved DQN checkpoint to {args.save}")
    env.close()


if __name__ == "__main__":
    main()
