"""Watch a trained farming agent play FarmEnv in a small Pygame window.

Put this file beside farm_env.py and the agent modules, then run for example:
    python farm_gui.py --agent mlp-ppo --checkpoint models/mlp_ppo_farm.pt

Install the GUI dependency with:
    pip install pygame
"""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import sys
import time
from typing import Any

try:
    import pygame
except ImportError as exc:  # Give a useful message instead of a long traceback.
    raise SystemExit("Pygame is required. Install it with: pip install pygame") from exc

from farm_env import CROPS, FarmEnv

AGENTS = {
    "mlp-dqn": ("mlp_dqn_agent", "DQNAgent"),
    "cnn-dqn": ("cnn_dqn_agent", "CNNDQNAgent"),
    "mlp-ppo": ("mlp_ppo_agent", "MLPPPOAgent"),
    "cnn-ppo": ("cnn_ppo_agent", "CNNPPOAgent"),
}

WINDOW_WIDTH, WINDOW_HEIGHT = 1120, 760
COLORS = {
    "background": (28, 36, 40),
    "panel": (39, 49, 53),
    "text": (238, 239, 226),
    "muted": (176, 187, 183),
    "grass": (100, 153, 91),
    "tilled": (125, 83, 53),
    "blocked": (91, 99, 101),
    "grid": (48, 76, 49),
    "player": (67, 148, 230),
    "water": (92, 191, 231),
    "radish": (202, 75, 105),
    "pumpkin": (239, 147, 58),
    "button": (66, 91, 86),
    "button_hover": (87, 119, 110),
    "good": (126, 211, 130),
    "bad": (244, 125, 112),
}


class FarmViewer:
    def __init__(self, env: FarmEnv, agent: Any, agent_name: str, seed: int):
        pygame.init()
        pygame.display.set_caption(f"Farm Agent Viewer — {agent_name}")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("segoeui", 20)
        self.small_font = pygame.font.SysFont("segoeui", 15)
        self.title_font = pygame.font.SysFont("segoeui", 28, bold=True)
        self.env = env
        self.agent = agent
        self.agent_name = agent_name
        self.seed = seed
        self.obs, self.info = self.env.reset(seed=self.seed)
        self.running = True
        self.playing = False
        self.episode_done = False
        self.action_delay_ms = 450
        self.last_step_ms = 0
        self.last_action = "—"
        self.last_reward = 0.0
        self.invalid_predictions = 0
        self.board_x = 28
        self.board_y = 112
        self.cell_size = min(60, 500 // self.env.size)
        self.board_pixels = self.cell_size * self.env.size
        self.panel_x = self.board_x + self.board_pixels + 32
        self.buttons: dict[str, pygame.Rect] = {}
        self._make_buttons()

    def _make_buttons(self) -> None:
        labels = [("play", "Play"), ("step", "Step"), ("restart", "Restart"),
                  ("slower", "Slower"), ("faster", "Faster")]
        x, y = 28, 682
        widths = {"play": 100, "step": 85, "restart": 112, "slower": 105, "faster": 105}
        for key, _ in labels:
            self.buttons[key] = pygame.Rect(x, y, widths[key], 42)
            x += widths[key] + 12

    def _action_name(self, action: int) -> str:
        moves = ["Move up", "Move down", "Move left", "Move right"]
        if 0 <= action < 4:
            return moves[action]
        if action == self.env.A_TILL:
            return "Till soil"
        if self.env.A_PLANT <= action < self.env.A_WATER:
            crop_name = CROPS[action - self.env.A_PLANT][0]
            return f"Plant {crop_name}"
        if action == self.env.A_WATER:
            return "Water crop"
        if action == self.env.A_HARVEST:
            return "Harvest crop"
        if action == self.env.A_SLEEP:
            return "Sleep"
        return f"Action {action}"

    def _agent_action(self) -> int:
        if self.agent_name.endswith("dqn"):
            return int(self.agent.act(self.obs, epsilon=0.0, action_mask=self.info["action_mask"]))
        action, _log_prob, _value = self.agent.act(
            self.obs, deterministic=True, action_mask=self.info["action_mask"]
        )
        return int(action)

    def step_agent(self) -> None:
        if self.episode_done:
            return
        predicted_action = self._agent_action()
        action = predicted_action
        action_mask = self.info["action_mask"]
        if not 0 <= predicted_action < len(action_mask) or not action_mask[predicted_action]:
            # Keep a stale or mismatched policy from advancing the environment
            # with an illegal action, while making the mismatch visible.
            self.invalid_predictions += 1
            action = self.env.A_SLEEP
            self.last_action = (
                f"Invalid prediction {self._action_name(predicted_action)}; slept"
            )
        else:
            self.last_action = self._action_name(action)
        self.obs, reward, terminated, truncated, self.info = self.env.step(action)
        self.last_reward = float(reward)
        self.episode_done = bool(terminated or truncated)
        if self.episode_done:
            self.playing = False

    def restart(self) -> None:
        self.obs, self.info = self.env.reset(seed=self.seed)
        self.episode_done = False
        self.playing = False
        self.last_action = "—"
        self.last_reward = 0.0
        self.invalid_predictions = 0

    def _draw_text(self, text: str, x: int, y: int, color=COLORS["text"], font=None) -> None:
        font = font or self.font
        self.screen.blit(font.render(text, True, color), (x, y))

    def _draw_board(self) -> None:
        for row in range(self.env.size):
            for col in range(self.env.size):
                x = self.board_x + col * self.cell_size
                y = self.board_y + row * self.cell_size
                rect = pygame.Rect(x, y, self.cell_size, self.cell_size)
                if self.env.blocked[row, col]:
                    pygame.draw.rect(self.screen, COLORS["blocked"], rect)
                    pygame.draw.circle(self.screen, (127, 135, 136), rect.center, self.cell_size // 4)
                else:
                    ground = COLORS["tilled"] if self.env.tilled[row, col] else COLORS["grass"]
                    pygame.draw.rect(self.screen, ground, rect)
                    crop_id = int(self.env.crop[row, col])
                    if crop_id >= 0:
                        crop_color = COLORS["radish"] if crop_id == 0 else COLORS["pumpkin"]
                        center = (x + self.cell_size // 2, y + self.cell_size // 2)
                        radius = max(7, self.cell_size // 5)
                        pygame.draw.circle(self.screen, crop_color, center, radius)
                        # Show crop maturity as a small bar at the bottom of its tile.
                        needed = max(int(CROPS[crop_id][1]), 1)
                        growth = min(int(self.env.growth[row, col]), needed)
                        bar = pygame.Rect(x + 6, y + self.cell_size - 10, self.cell_size - 12, 5)
                        pygame.draw.rect(self.screen, (40, 45, 39), bar)
                        fill = pygame.Rect(bar.x, bar.y, int(bar.width * growth / needed), bar.height)
                        pygame.draw.rect(self.screen, COLORS["good"], fill)
                    if self.env.watered[row, col]:
                        pygame.draw.circle(self.screen, COLORS["water"], (x + self.cell_size - 9, y + 9), 4)
                pygame.draw.rect(self.screen, COLORS["grid"], rect, 2)

        row, col = self.env.pos
        px = self.board_x + col * self.cell_size + self.cell_size // 2
        py = self.board_y + row * self.cell_size + self.cell_size // 2
        pygame.draw.circle(self.screen, COLORS["player"], (px, py), max(8, self.cell_size // 4))
        pygame.draw.circle(self.screen, COLORS["text"], (px, py), max(8, self.cell_size // 4), 2)

    def _draw_panel(self) -> None:
        panel = pygame.Rect(self.panel_x, 78, WINDOW_WIDTH - self.panel_x - 24, 550)
        pygame.draw.rect(self.screen, COLORS["panel"], panel, border_radius=12)
        x, y = self.panel_x + 22, 98
        self._draw_text(self.agent_name, x, y, font=self.title_font)
        y += 48
        status = "SEASON OVER" if self.episode_done else ("PLAYING" if self.playing else "PAUSED")
        self._draw_text(status, x, y, COLORS["good"] if self.episode_done else COLORS["muted"])
        y += 38
        day = int(self.info.get("day", self.env.day))
        energy = int(self.env.energy)
        stats = [
            ("Day", f"{day} / {self.env.max_days}"),
            ("Energy", f"{energy} / {self.env.energy_per_day}"),
            ("Gold", f"{self.info.get('gold', self.env.gold)}"),
            ("Profit", f"{self.info.get('profit', self.env.gold - 100):+}"),
            ("Plantings", str(self.info.get("plantings", 0))),
            ("Harvests", str(self.info.get("harvests", 0))),
            ("Invalid actions", str(self.info.get("invalid_actions", 0))),
            ("Invalid agent predictions", str(self.invalid_predictions)),
            ("Rain tonight", "Yes" if self.env.rain_tonight else "No"),
        ]
        for label, value in stats:
            self._draw_text(f"{label}:  {value}", x, y)
            y += 30
        y += 8
        self._draw_text("Last action", x, y, COLORS["muted"], self.small_font)
        y += 23
        self._draw_text(self.last_action, x, y)
        y += 30
        reward_color = COLORS["good"] if self.last_reward >= 0 else COLORS["bad"]
        self._draw_text(f"Last reward: {self.last_reward:+.3f}", x, y, reward_color)
        y += 42
        self._draw_text(f"Action speed: {1000 / self.action_delay_ms:.1f} actions/sec", x, y, COLORS["muted"], self.small_font)
        y += 28
        self._draw_text("Crop key", x, y, COLORS["muted"], self.small_font)
        y += 22
        self._draw_text("Pink = radish    Orange = pumpkin", x, y, COLORS["text"], self.small_font)
        y += 21
        self._draw_text("Crop bar fills as it grows; blue dot means watered.", x, y, COLORS["muted"], self.small_font)

    def _draw_buttons(self) -> None:
        labels = {
            "play": "Pause" if self.playing else "Play",
            "step": "Step",
            "restart": "Restart",
            "slower": "Slower",
            "faster": "Faster",
        }
        mouse = pygame.mouse.get_pos()
        for key, rect in self.buttons.items():
            color = COLORS["button_hover"] if rect.collidepoint(mouse) else COLORS["button"]
            pygame.draw.rect(self.screen, color, rect, border_radius=8)
            image = self.font.render(labels[key], True, COLORS["text"])
            self.screen.blit(image, image.get_rect(center=rect.center))

    def draw(self) -> None:
        self.screen.fill(COLORS["background"])
        self._draw_text("Farm Agent Viewer", 28, 28, font=self.title_font)
        self._draw_text("One environment step per agent action", 30, 65, COLORS["muted"], self.small_font)
        self._draw_board()
        self._draw_panel()
        self._draw_buttons()
        pygame.display.flip()

    def handle_click(self, pos: tuple[int, int]) -> None:
        if self.buttons["play"].collidepoint(pos) and not self.episode_done:
            self.playing = not self.playing
        elif self.buttons["step"].collidepoint(pos):
            self.step_agent()
        elif self.buttons["restart"].collidepoint(pos):
            self.restart()
        elif self.buttons["slower"].collidepoint(pos):
            self.action_delay_ms = min(2000, self.action_delay_ms + 100)
        elif self.buttons["faster"].collidepoint(pos):
            self.action_delay_ms = max(50, self.action_delay_ms - 100)

    def run(self) -> None:
        try:
            while self.running:
                now = pygame.time.get_ticks()
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self.handle_click(event.pos)
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_SPACE and not self.episode_done:
                            self.playing = not self.playing
                        elif event.key == pygame.K_n:
                            self.step_agent()
                        elif event.key == pygame.K_r:
                            self.restart()
                        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                            self.action_delay_ms = max(50, self.action_delay_ms - 100)
                        elif event.key == pygame.K_MINUS:
                            self.action_delay_ms = min(2000, self.action_delay_ms + 100)

                if self.playing and now - self.last_step_ms >= self.action_delay_ms:
                    self.step_agent()
                    self.last_step_ms = now
                self.draw()
                self.clock.tick(60)
        finally:
            self.env.close()
            pygame.quit()


def load_agent(env: FarmEnv, agent_key: str, checkpoint: Path, seed: int, device: str):
    module_name, class_name = AGENTS[agent_key]
    module = import_module(module_name)
    agent_class = getattr(module, class_name)
    agent = agent_class(env.observation_space, env.action_space.n, seed=seed, device=device)
    agent.load(checkpoint)
    return agent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=AGENTS, required=True, help="Agent architecture to load")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Saved .pt model checkpoint")
    parser.add_argument("--seed", type=int, default=0, help="Environment seed (Restart reuses it)")
    parser.add_argument("--device", default="cpu", help="Usually cpu; can be cuda if available")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint file not found: {args.checkpoint}")

    env = FarmEnv()
    try:
        agent = load_agent(env, args.agent, args.checkpoint, args.seed, args.device)
    except Exception:
        env.close()
        raise

    viewer = FarmViewer(env, agent, args.agent, args.seed)
    viewer.run()


if __name__ == "__main__":
    main()
