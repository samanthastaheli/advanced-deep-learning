"""Train an MLP-based PPO agent on the FarmEnv Gymnasium task.

Put this file beside farm_env.py, then run:
    python mlp_ppo_agent.py --days 500

Requires numpy, gymnasium, and pytorch.
"""
from __future__ import annotations

import argparse
from importlib.resources import path
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TextIO

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from farm_env import FarmEnv


@dataclass
class Step:
    grid: np.ndarray
    vec: np.ndarray
    action: int
    old_log_prob: float
    reward: float
    value: float
    next_value: float
    done: bool
    action_mask: np.ndarray


class ActorCriticMLP(nn.Module):
    """MLP actor-critic that estimates action probabilities and state value."""

    def __init__(self, grid_shape: tuple[int, ...], vec_size: int, n_actions: int):
        super().__init__()
        input_size = int(np.prod(grid_shape)) + vec_size
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
        )
        self.actor = nn.Linear(256, n_actions)
        self.critic = nn.Linear(256, 1)

    def forward(self, grid: torch.Tensor, vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = torch.cat((grid.flatten(start_dim=1), vec), dim=1)
        shared = self.shared(features)
        return self.actor(shared), self.critic(shared).squeeze(-1)


class MLPPPOAgent:
    """Clipped PPO with generalized advantage estimation."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        n_actions: int,
        *,
        seed: int = 0,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coefficient: float = 0.5,
        entropy_coefficient: float = 0.01,
        update_epochs: int = 4,
        batch_size: int = 64,
        device: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coefficient = value_coefficient
        self.entropy_coefficient = entropy_coefficient
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        self.n_actions = n_actions
        self.steps = 0

        grid_shape = tuple(observation_space["grid"].shape)
        vec_size = int(observation_space["vec"].shape[0])
        torch.manual_seed(seed)
        self.policy = ActorCriticMLP(grid_shape, vec_size, n_actions).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=learning_rate)

    def act(
        self, observation: dict[str, np.ndarray], *, deterministic: bool = False,
        action_mask: np.ndarray | None = None,
    ) -> tuple[int, float, float]:
        grid, vec = self._observation_tensors(observation)
        with torch.no_grad():
            logits, value = self.policy(grid, vec)
            if action_mask is not None:
                mask = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)
                logits = logits.masked_fill(~mask, -1e9)
            distribution = Categorical(logits=logits)
            action = logits.argmax(dim=1) if deterministic else distribution.sample()
            log_prob = distribution.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def estimate_value(self, observation: dict[str, np.ndarray]) -> float:
        grid, vec = self._observation_tensors(observation)
        with torch.no_grad():
            _, value = self.policy(grid, vec)
        return float(value.item())

    def _observation_tensors(
        self, observation: dict[str, np.ndarray]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grid = torch.as_tensor(observation["grid"], dtype=torch.float32, device=self.device).unsqueeze(0)
        vec = torch.as_tensor(observation["vec"], dtype=torch.float32, device=self.device).unsqueeze(0)
        return grid, vec

    def update(self, rollout: list[Step]) -> dict[str, float]:
        """Update the policy and value function from one on-policy season."""
        self.steps += len(rollout)
        grids = torch.as_tensor(np.stack([s.grid for s in rollout]), dtype=torch.float32, device=self.device)
        vecs = torch.as_tensor(np.stack([s.vec for s in rollout]), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor([s.action for s in rollout], dtype=torch.long, device=self.device)
        old_log_probs = torch.as_tensor([s.old_log_prob for s in rollout], dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor([s.reward for s in rollout], dtype=torch.float32, device=self.device)
        values = torch.as_tensor([s.value for s in rollout], dtype=torch.float32, device=self.device)
        next_values = torch.as_tensor([s.next_value for s in rollout], dtype=torch.float32, device=self.device)
        dones = torch.as_tensor([s.done for s in rollout], dtype=torch.float32, device=self.device)
        action_masks = torch.as_tensor(np.stack([s.action_mask for s in rollout]), dtype=torch.bool, device=self.device)
        
        deltas = rewards + self.gamma * next_values * (1.0 - dones) - values
        advantages = torch.zeros_like(deltas)
        gae = torch.zeros((), dtype=torch.float32, device=self.device)
        for index in reversed(range(len(rollout))):
            gae = deltas[index] + self.gamma * self.gae_lambda * (1.0 - dones[index]) * gae
            advantages[index] = gae
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)

        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        update_count = 0
        for _ in range(self.update_epochs):
            indices = torch.randperm(len(rollout), device=self.device)
            for start in range(0, len(rollout), self.batch_size):
                batch_indices = indices[start : start + self.batch_size]
                logits, predicted_values = self.policy(grids[batch_indices], vecs[batch_indices])
                logits = logits.masked_fill(~action_masks[batch_indices], -1e9)
                distribution = Categorical(logits=logits)
                new_log_probs = distribution.log_prob(actions[batch_indices])
                entropy = distribution.entropy().mean()
                ratio = torch.exp(new_log_probs - old_log_probs[batch_indices])

                batch_advantages = advantages[batch_indices]
                unclipped = ratio * batch_advantages
                clipped = torch.clamp(
                    ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
                ) * batch_advantages
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = F.mse_loss(predicted_values, returns[batch_indices])
                loss = (
                    policy_loss
                    + self.value_coefficient * value_loss
                    - self.entropy_coefficient * entropy
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()

                totals["policy_loss"] += float(policy_loss.item())
                totals["value_loss"] += float(value_loss.item())
                totals["entropy"] += float(entropy.item())
                update_count += 1

        return {name: value / max(update_count, 1) for name, value in totals.items()}

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "model_state_dict": self.policy.state_dict(),
                "n_actions": self.n_actions,
                "steps": self.steps,
                "architecture": "mlp",
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        torch.serialization.add_safe_globals([np._core.multiarray.scalar])
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint["model_state_dict"])
        self.steps = int(checkpoint.get("steps", 0))


def train(
    env: gym.Env,
    agent: MLPPPOAgent,
    episodes: int,
    *,
    seed: int,
    log_file: TextIO | None = None,
    max_steps_per_episode: int = 2_000,
) -> list[float]:
    episode_returns: list[float] = []
    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        episode_return = 0.0
        final_gold = float(info.get("gold", float("nan")))
        rollout: list[Step] = []

        action_list = []
        for step_index in range(max_steps_per_episode):
            action_mask = info["action_mask"]
            action, log_prob, value = agent.act(observation, action_mask=action_mask)
            action_list.append(action)
            next_observation, reward, terminated, truncated, next_info = env.step(action)
            done = terminated or truncated or step_index == max_steps_per_episode - 1
            next_value = 0.0 if done else agent.estimate_value(next_observation)
            rollout.append(
                Step(
                    grid=np.asarray(observation["grid"], dtype=np.float32).copy(),
                    vec=np.asarray(observation["vec"], dtype=np.float32).copy(),
                    action=action,
                    old_log_prob=log_prob,
                    reward=float(reward),
                    value=value,
                    next_value=next_value,
                    done=bool(done),
                    action_mask=np.asarray(action_mask, dtype=bool).copy(),
                )
            )
            observation = next_observation
            info = next_info
            episode_return += float(reward)
            final_gold = float(info.get("gold", final_gold))
            if done:
                break

        # calculate sums for actions
        # print(action_list)
        action_counts = {}
        move_counts = action_list.count(0)
        move_counts += action_list.count(1)
        move_counts += action_list.count(2)
        move_counts += action_list.count(3)
        action_counts["move"] = move_counts
        action_counts["till"] = action_list.count(4)
        action_counts["plant_radish"] = action_list.count(5)
        action_counts["plant_pumpkin"] = action_list.count(6)
        action_counts["water"] = action_list.count(7)
        action_counts["harvest"] = action_list.count(8)
        action_counts["sleep"] = action_list.count(9)
            
        metrics = agent.update(rollout)
        episode_returns.append(episode_return)
        recent_mean = float(np.mean(episode_returns[-20:]))
        message = (
            f"Episode {episode + 1:4d}/{episodes} | return {episode_return:7.3f} | "
            f"gold {final_gold:6.1f} | recent mean {recent_mean:7.3f} | "
            f"policy loss {metrics['policy_loss']:.4f} | "
            f"value loss {metrics['value_loss']:.4f} | entropy {metrics['entropy']:.4f} | "
            f"invalid {info['invalid_actions']} | plantings {info['plantings']} | harvests {info['harvests']} | "
            f"Actions: {action_counts}"
        )
        print(message)
        if log_file is not None:
            print(message, file=log_file, flush=True)
    return episode_returns


def evaluate(
    env: gym.Env,
    agent: MLPPPOAgent,
    episodes: int = 20,
    seed: int = 10_000,
    max_steps_per_episode: int = 2_000,
    log_file: TextIO | None = None,
) -> tuple[float, float]:
    golds: list[float] = []
    returns: list[float] = []
    for episode in range(episodes):
        observation, info = env.reset(seed=seed + episode)
        episode_return = 0.0
        for _ in range(max_steps_per_episode):
            action, _, _ = agent.act(observation, deterministic=True, action_mask=info["action_mask"])
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            if terminated or truncated:
                break
        golds.append(float(info["gold"]))
        returns.append(episode_return)

    messages = [
        f"Evaluation over {episodes} episodes: final gold {np.mean(golds):.1f} ± {np.std(golds):.1f}",
        f"Evaluation mean episode return: {np.mean(returns):.3f} ± {np.std(returns):.3f}",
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
    parser.add_argument("--eval-days", type=int, default=20, help="Number of evaluation seasons")
    parser.add_argument("--save", type=Path, default=Path("models/mlp_ppo_farm.pt"))
    parser.add_argument("--log", type=Path, default=None, help="Optional path for the run log")
    parser.add_argument("--device", type=str, default=None, help="For example: cpu or cuda")
    args = parser.parse_args()

    if args.log is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.log = Path("logs") / f"mlp_ppo_training_log_{timestamp}.txt"
    args.log.parent.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = FarmEnv()
    agent = MLPPPOAgent(env.observation_space, env.action_space.n, seed=args.seed, device=args.device)

    with args.log.open("w", encoding="utf-8") as log_file:
        print("Farm MLP-PPO training results", file=log_file)
        print(f"Training episodes: {args.days}", file=log_file)
        print(f"Evaluation episodes: {args.eval_days}", file=log_file)
        print(f"Seed: {args.seed}", file=log_file)
        print(f"Device: {agent.device}\n", file=log_file)
        train(env, agent, args.days, seed=args.seed, log_file=log_file)
        evaluate(
            env,
            agent,
            episodes=args.eval_days,
            seed=args.seed + 100_000,
            log_file=log_file,
        )
        agent.save(args.save)
        message = f"Saved MLP-PPO checkpoint to {args.save}"
        print(message)
        print(message, file=log_file, flush=True)

    print(f"Results log written to {args.log}")
    env.close()


if __name__ == "__main__":
    main()
