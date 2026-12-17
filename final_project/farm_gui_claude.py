"""Watch trained agents play the FarmEnv simulator, in pygame.

Put this file beside farm_env.py and the four *_agent.py files, then run:

    python farm_gui_claude.py

It loads the checkpoints your training scripts saved (models/dqn_mlp_farm.pt,
models/dqn_cnn_farm.pt, models/mlp_ppo_farm.pt, models/cnn_ppo_farm.pt) and plays
them side by side on the SAME seasons (same map, same rain), next to a random
baseline.  Click any panel (or press 1-5) for a close-up with the agent's
Q-values / action probabilities.  Press Esc to go back.

Useful options:
    python farm_gui_claude.py --seed 100000            # first evaluation season seed
    python farm_gui_claude.py --agents cnn_dqn,cnn_ppo # only some agents
    python farm_gui_claude.py --models-dir path/to/models
    python farm_gui_claude.py --cnn-ppo some/other_checkpoint.pt

Requires: numpy, gymnasium, torch, pygame.
"""
from __future__ import annotations

import argparse
import importlib
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from farm_env import CROPS, FarmEnv  # noqa: E402


def make_env() -> FarmEnv:
    """Build one environment.  Must match the settings the agents were trained with."""
    return FarmEnv()


# --------------------------------------------------------------------------- palette
BG = (24, 28, 34)
PANEL = (34, 40, 49)
PANEL_HI = (46, 54, 66)
CHART_BG = (28, 33, 41)
TEXT = (232, 234, 237)
MUTED = (150, 158, 170)
FAINT = (92, 100, 112)
GOOD = (120, 210, 120)
WARN = (255, 170, 60)
BAD = (240, 100, 100)
GOLD = (255, 214, 64)

GRASS_A = (124, 176, 98)
GRASS_B = (116, 168, 91)
SOIL = (139, 94, 60)
SOIL_WET = (92, 62, 40)
GRID_LINE = (60, 78, 52)

RANDOM_COLOR = (157, 157, 157)

RAIN_FX = 1.4   # seconds of rain animation after a rainy night
DAY_FX = 0.6    # seconds of "night falls" fade when a new day starts
MAX_STEPS = 2000

SPEEDS = [1, 2, 4, 8, 15, 30, 60, 120, 240, 480]  # environment steps per second


# --------------------------------------------------------------------------- agents
@dataclass(frozen=True)
class AgentSpec:
    key: str
    label: str
    module: str
    cls: str
    ckpt: str
    kind: str  # "dqn" or "ppo"
    color: tuple


# SPECS = [
#     AgentSpec("mlp_dqn", "MLP DQN", "mlp_dqn_agent", "DQNAgent", "dqn_mlp_farm.pt", "dqn", (76, 140, 220)),
#     AgentSpec("cnn_dqn", "CNN DQN", "cnn_dqn_agent", "CNNDQNAgent", "dqn_cnn_farm.pt", "dqn", (64, 190, 180)),
#     AgentSpec("mlp_ppo", "MLP PPO", "mlp_ppo_agent", "MLPPPOAgent", "mlp_ppo_farm.pt", "ppo", (245, 140, 40)),
#     AgentSpec("cnn_ppo", "CNN PPO", "cnn_ppo_agent", "CNNPPOAgent", "cnn_ppo_farm.pt", "ppo", (180, 120, 200)),
# ]

SPECS = [
    AgentSpec("mlp_dqn", "MLP DQN", "mlp_dqn_agent", "DQNAgent", "dqn_mlp_2.pt", "dqn", (76, 140, 220)),
    AgentSpec("cnn_dqn", "CNN DQN", "cnn_dqn_agent", "CNNDQNAgent", "dqn_cnn_2.pt", "dqn", (64, 190, 180)),
    AgentSpec("mlp_ppo", "MLP PPO", "mlp_ppo_agent", "MLPPPOAgent", "ppo_mlp_3.pt", "ppo", (245, 140, 40)),
    AgentSpec("cnn_ppo", "CNN PPO", "cnn_ppo_agent", "CNNPPOAgent", "ppo_cnn_2.pt", "ppo", (180, 120, 200)),
]


def _tensors(agent, obs):
    grid = torch.as_tensor(obs["grid"], dtype=torch.float32, device=agent.device).unsqueeze(0)
    vec = torch.as_tensor(obs["vec"], dtype=torch.float32, device=agent.device).unsqueeze(0)
    return grid, vec


class DQNPolicy:
    """Wraps a trained DQN agent: acts greedily (epsilon 0) with the action mask."""

    kind = "dqn"
    score_title = "Q-values"
    value_label = "best Q"

    def __init__(self, agent):
        self.agent = agent

    def reset(self, seed):
        pass

    def mode_text(self):
        return ""

    def act(self, obs, info):
        return self.agent.act(obs, epsilon=0.1, action_mask=info["action_mask"])

    def inspect(self, obs, info):
        grid, vec = _tensors(self.agent, obs)
        with torch.no_grad():
            q = self.agent.online(grid, vec).squeeze(0).cpu().numpy()
        mask = np.asarray(info["action_mask"], dtype=bool)
        return q, float(np.max(np.where(mask, q, -np.inf)))


class PPOPolicy:
    """Wraps a trained PPO agent.  Like your evaluate(), it acts greedily by default."""

    kind = "ppo"
    score_title = "Policy probabilities"
    value_label = "V(s)"

    def __init__(self, agent, deterministic=True):
        self.agent = agent
        self.deterministic = deterministic

    def reset(self, seed):
        pass

    def mode_text(self):
        return "greedy" if self.deterministic else "sampling"

    def act(self, obs, info):
        grid, vec = _tensors(self.agent, obs)
        mask = torch.as_tensor(
            info["action_mask"], dtype=torch.bool, device=self.agent.device
        ).unsqueeze(0)

        with torch.no_grad():
            logits, _ = self.agent.policy(grid, vec)
            logits = logits.masked_fill(~mask, -1e9)
            if self.deterministic:
                action = logits.argmax(dim=1)
            else:
                action = torch.distributions.Categorical(logits=logits).sample()

        return int(action.item())

    def inspect(self, obs, info):
        grid, vec = _tensors(self.agent, obs)
        with torch.no_grad():
            logits, value = self.agent.policy(grid, vec)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        return probs, float(value.item())


class RandomPolicy:
    """Baseline: a uniformly random *valid* action."""

    kind = "random"
    score_title = "Valid-action distribution"
    value_label = ""

    def __init__(self):
        self.rng = np.random.default_rng(0)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)

    def mode_text(self):
        return ""

    def act(self, obs, info):
        valid = np.flatnonzero(np.asarray(info["action_mask"], dtype=bool))
        return int(self.rng.choice(valid))

    def inspect(self, obs, info):
        mask = np.asarray(info["action_mask"], dtype=bool).astype(np.float64)
        return mask / mask.sum(), None


def find_checkpoint(spec: AgentSpec, args) -> Path | None:
    override = getattr(args, spec.key)
    if override:
        path = Path(override)
        return path if path.exists() else None
    for base in (Path(args.models_dir), HERE / args.models_dir):
        path = base / spec.ckpt
        if path.exists():
            return path
    return None


def build_runner(key: str, args) -> "Runner | None":
    env = make_env()
    if key == "random":
        return Runner("Random", "random", RANDOM_COLOR, RandomPolicy(), env, "baseline")

    spec = next((s for s in SPECS if s.key == key), None)
    if spec is None:
        print(f"[farm_gui] unknown agent '{key}' (choose from: {', '.join(s.key for s in SPECS)}, random)")
        return None
    try:
        module = importlib.import_module(spec.module)
        agent = getattr(module, spec.cls)(
            env.observation_space, env.action_space.n, seed=0, device=args.device
        )
    except Exception as exc:  # missing file, import error, wrong shapes...
        print(f"[farm_gui] could not create {spec.label}: {exc}")
        return None

    status = "untrained"
    path = find_checkpoint(spec, args)
    if path is None:
        print(f"[farm_gui] {spec.label}: no checkpoint found ({spec.ckpt}); showing an UNTRAINED network")
    else:
        try:
            agent.load(path)
            status = "trained"
            print(f"[farm_gui] {spec.label}: loaded {path}")
        except Exception as exc:
            print(f"[farm_gui] {spec.label}: failed to load {path}: {exc}; showing an UNTRAINED network")

    net = agent.online if hasattr(agent, "online") else agent.policy
    net.eval()
    policy = DQNPolicy(agent) if spec.kind == "dqn" else PPOPolicy(agent, deterministic=not args.sample_ppo)
    return Runner(spec.label, spec.key, spec.color, policy, env, status)


def action_names(env) -> list[str]:
    names = ["up", "down", "left", "right", "till"]
    names += [f"plant {c[0]}" for c in CROPS]
    names += ["water", "harvest", "sleep"]
    assert len(names) == env.action_space.n
    return names


# --------------------------------------------------------------------------- one agent playing one season
class Runner:
    """One agent + one environment + everything the GUI wants to remember about them."""

    def __init__(self, name, key, color, policy, env, status):
        self.name, self.key, self.color = name, key, color
        self.policy, self.env, self.status = policy, env, status
        self.action_names = action_names(env)
        self.reset(0)

    # -- lifecycle
    def reset(self, seed: int) -> None:
        self.seed = seed
        self.obs, self.info = self.env.reset(seed=seed)
        self.policy.reset(seed)
        self.done = False
        self.final_gold: float | None = None
        self.steps = 0
        self.total_return = 0.0
        self.last_action: int | None = None
        self.last_valid = True
        self.last_delta = 0
        self.dec_obs, self.dec_info = self.obs, self.info
        self._scores = None
        self.log: deque = deque(maxlen=40)
        self.trace = [(0.0, float(self.env.gold))]
        self.popups: list[dict] = []
        self.rain_fx = 0.0
        self.day_fx = 0.0
        self.draw_r, self.draw_c = float(self.env.pos[0]), float(self.env.pos[1])
        self.moving = False

    def step(self) -> None:
        if self.done:
            return
        env = self.env
        obs, info = self.obs, self.info
        self.dec_obs, self.dec_info = obs, info  # the state the decision was made in
        self._scores = None

        action = int(self.policy.act(obs, info))
        day0, gold0, inv0 = env.day, env.gold, info["invalid_actions"]
        rain0, pos0 = bool(env.rain_tonight), (int(env.pos[0]), int(env.pos[1]))

        obs, reward, terminated, truncated, info = env.step(action)
        self.obs, self.info = obs, info
        self.steps += 1
        self.total_return += float(reward)

        invalid = info["invalid_actions"] > inv0
        delta = env.gold - gold0
        self.last_action, self.last_valid, self.last_delta = action, not invalid, delta
        self.log.appendleft((day0 + 1, self.action_names[action], not invalid, delta))
        self._add_popup(action, invalid, delta, pos0)

        if env.day > day0:
            self.day_fx = DAY_FX
            if rain0:
                self.rain_fx = RAIN_FX
        if delta != 0:
            t = self._clock()
            self.trace.append((t, float(gold0)))
            self.trace.append((t, float(env.gold)))

        if terminated or truncated or self.steps >= MAX_STEPS:
            self.done = True
            self.final_gold = float(env.gold)

    # -- helpers for drawing
    def _clock(self) -> float:
        env = self.env
        if env.day >= env.max_days:
            return float(env.max_days)
        return env.day + (env.energy_per_day - max(env.energy, 0)) / env.energy_per_day

    def points(self):
        return self.trace + [(self._clock(), float(self.env.gold))]

    def scores(self):
        """(per-action scores, state value) for the state the last action was chosen in."""
        if self._scores is None:
            self._scores = self.policy.inspect(self.dec_obs, self.dec_info)
        return self._scores

    def score_text(self) -> str:
        if self.last_action is None or self.policy.kind == "random":
            return ""
        scores, _ = self.scores()
        value = float(scores[self.last_action])
        return f"Q {value:+.2f}" if self.policy.kind == "dqn" else f"p {value * 100:.0f}%"

    def badge(self):
        mode = self.policy.mode_text()
        if self.status == "trained":
            return ("trained" + (f" · {mode}" if mode else ""), GOOD)
        if self.status == "untrained":
            return ("UNTRAINED" + (f" · {mode}" if mode else ""), WARN)
        return ("baseline", MUTED)

    def _add_popup(self, action, invalid, delta, pos) -> None:
        names = self.action_names
        env = self.env
        if invalid:
            text, color = "x " + (names[action] if action >= 4 else "blocked"), BAD
        elif action < 4:
            return
        elif action == env.A_TILL:
            text, color = "till", (236, 206, 160)
        elif env.A_PLANT <= action < env.A_WATER:
            text, color = f"{names[action]} {delta:+d}", (204, 236, 164)
        elif action == env.A_WATER:
            text, color = "water", (140, 200, 255)
        elif action == env.A_HARVEST:
            text, color = f"+{delta}", GOLD
        else:
            text, color = "zzz", (176, 186, 255)
        self.popups.append({"text": text, "color": color, "r": pos[0], "c": pos[1], "age": 0.0, "life": 0.95})
        del self.popups[:-4]

    def update_fx(self, dt: float, speed: float, paused: bool) -> None:
        env = self.env
        a = 1.0 - math.exp(-(14.0 if speed < 30 else 40.0) * dt)
        tr, tc = float(env.pos[0]), float(env.pos[1])
        self.moving = abs(tr - self.draw_r) + abs(tc - self.draw_c) > 0.05
        self.draw_r += (tr - self.draw_r) * a
        self.draw_c += (tc - self.draw_c) * a
        if not paused:
            for p in self.popups:
                p["age"] += dt
            self.popups = [p for p in self.popups if p["age"] < p["life"]]
            self.rain_fx = max(0.0, self.rain_fx - dt)
            self.day_fx = max(0.0, self.day_fx - dt)


# --------------------------------------------------------------------------- drawing
def lerp_color(a, b, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def darker(c, k=0.6):
    return tuple(int(v * k) for v in c)


class UI:
    """All pygame drawing lives here; it never changes the simulation."""

    def __init__(self):
        self._fonts: dict = {}
        self._text_cache: dict = {}
        self._alpha: dict = {}

    # -- text
    def font(self, size, bold=False):
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = pygame.font.SysFont(
                "segoeui,arial,helvetica,dejavusans,liberationsans", size, bold=bold
            )
        return self._fonts[key]

    def render(self, s, size, color, bold=False):
        key = (s, size, color, bold)
        img = self._text_cache.get(key)
        if img is None:
            if len(self._text_cache) > 4000:
                self._text_cache.clear()
            img = self.font(size, bold).render(s, True, color)
            self._text_cache[key] = img
        return img

    def fit(self, s, size, bold, maxw):
        if self.render(s, size, TEXT, bold).get_width() <= maxw:
            return s
        while len(s) > 1 and self.render(s + "...", size, TEXT, bold).get_width() > maxw:
            s = s[:-1]
        return s + "..."

    def text(self, surf, s, pos, size=15, color=TEXT, bold=False, anchor="topleft",
             outline=None, alpha=None, maxw=None):
        if maxw is not None:
            s = self.fit(s, size, bold, maxw)
        img = self.render(s, size, color, bold)
        rect = img.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
        if outline is not None:
            shade = self.render(s, size, outline, bold)
            if alpha is not None:
                shade.set_alpha(alpha)
            for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                surf.blit(shade, rect.move(dx, dy))
            if alpha is not None:
                shade.set_alpha(255)
        if alpha is not None:
            img.set_alpha(alpha)
        surf.blit(img, rect)
        if alpha is not None:
            img.set_alpha(255)
        return rect

    # -- small shapes
    def overlay(self, surf, rect, rgba):
        s = self._alpha.get(rect.size)
        if s is None:
            s = pygame.Surface(rect.size, pygame.SRCALPHA)
            self._alpha[rect.size] = s
        s.fill(rgba)
        surf.blit(s, rect.topleft)

    def shadow(self, surf, cx, cy, w, h):
        w, h = max(2, int(w)), max(2, int(h))
        key = ("shadow", w, h)
        s = self._alpha.get(key)
        if s is None:
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.ellipse(s, (0, 0, 0, 70), s.get_rect())
            self._alpha[key] = s
        surf.blit(s, (int(cx - w / 2), int(cy - h / 2)))

    @staticmethod
    def ell(surf, color, cx, cy, w, h, width=0):
        rect = pygame.Rect(int(cx - w / 2), int(cy - h / 2), max(2, int(w)), max(2, int(h)))
        pygame.draw.ellipse(surf, color, rect, width)

    @staticmethod
    def disc(surf, color, cx, cy, r, width=0):
        pygame.draw.circle(surf, color, (int(cx), int(cy)), max(1, int(r)), width)

    # -- the farm
    def farm(self, surf, rect, r: Runner, t: float) -> pygame.Rect:
        env = r.env
        n = env.size
        ts = max(8, min(rect.w, rect.h) // n)
        side = ts * n
        board = pygame.Rect(0, 0, side, side)
        board.center = rect.center
        pygame.draw.rect(surf, (18, 24, 20), board.inflate(10, 10), border_radius=8)

        old_clip = surf.get_clip()
        surf.set_clip(board)
        for x in range(n):
            for y in range(n):
                self._tile(surf, pygame.Rect(board.x + y * ts, board.y + x * ts, ts, ts), env, x, y, t)

        self._farmer(surf, board.x + (r.draw_c + 0.5) * ts, board.y + (r.draw_r + 0.5) * ts,
                     ts, r.color, t, r.moving)

        if r.rain_fx > 0:
            k = min(1.0, r.rain_fx / RAIN_FX * 1.5)
            self.overlay(surf, board, (40, 70, 130, int(60 * k)))
            for i in range(46):
                sx = (i * 97.0 + 13) % side
                sy = (i * 53.0 + t * side * 1.7 + i * 11) % side
                pygame.draw.line(surf, (190, 215, 255), (int(board.x + sx), int(board.y + sy)),
                                 (int(board.x + sx - ts * 0.12), int(board.y + sy + ts * 0.42)), 1)
        if r.day_fx > 0:
            self.overlay(surf, board, (8, 10, 40, int(130 * r.day_fx / DAY_FX)))

        # action popups go on top of the weather so they stay readable; newer ones sit lower
        newest = len(r.popups) - 1
        for i, p in enumerate(r.popups):
            k = p["age"] / p["life"]
            fade = 255 if k < 0.5 else int(255 * (1 - (k - 0.5) / 0.5))
            px = board.x + (p["c"] + 0.5) * ts
            py = board.y + (p["r"] + 0.55) * ts - k * ts * 0.4 - (newest - i) * ts * 0.32
            self.text(surf, p["text"], (px, py), size=max(11, min(20, int(ts * 0.34))), color=p["color"],
                      bold=True, anchor="midbottom", outline=(0, 0, 0), alpha=fade)
        surf.set_clip(old_clip)
        return board

    def _tile(self, surf, tile, env, x, y, t):
        ts = tile.w
        if env.tilled[x, y]:
            wet = bool(env.watered[x, y])
            pygame.draw.rect(surf, SOIL_WET if wet else SOIL, tile)
            furrow = (66, 44, 28) if wet else (116, 76, 48)
            for i in (1, 2, 3):
                yy = tile.y + ts * i // 4
                pygame.draw.line(surf, furrow, (tile.x + 2, yy), (tile.right - 3, yy), max(1, ts // 18))
            if wet and ts >= 20:
                for fx, fy in ((0.25, 0.30), (0.70, 0.22), (0.45, 0.80), (0.82, 0.68)):
                    self.disc(surf, (110, 170, 235), tile.x + fx * ts, tile.y + fy * ts, max(1, ts // 18))
        else:
            pygame.draw.rect(surf, GRASS_A if (x + y) % 2 == 0 else GRASS_B, tile)
        if env.blocked[x, y]:
            self._rock(surf, tile)
        kind = int(env.crop[x, y])
        if kind >= 0:
            need = CROPS[kind][1]
            self._crop(surf, tile, kind, min(int(env.growth[x, y]) / need, 1.0), t)
        pygame.draw.rect(surf, GRID_LINE, tile, 1)

    def _rock(self, surf, tile):
        ts = tile.w
        cx, cy = tile.centerx, tile.centery + ts * 0.05
        self.ell(surf, (92, 96, 100), cx + ts * 0.03, cy + ts * 0.06, ts * 0.74, ts * 0.52)
        self.ell(surf, (150, 154, 158), cx, cy, ts * 0.72, ts * 0.52)
        self.ell(surf, (186, 190, 194), cx - ts * 0.12, cy - ts * 0.1, ts * 0.26, ts * 0.16)

    def _crop(self, surf, tile, kind, f, t):
        ts = tile.w
        cx, base_y = tile.centerx, tile.y + ts * 0.62
        s = 0.35 + 0.65 * f
        leaf, leaf2 = ((88, 186, 84), (62, 150, 62)) if kind == 0 else ((62, 150, 92), (40, 118, 70))
        lh, lw = ts * 0.42 * s, ts * 0.16 * s

        if kind == 0 and f > 0.3:  # radish root shows through the soil as it grows
            root = lerp_color((232, 222, 212), (222, 64, 110), f)
            self.disc(surf, root, cx, base_y + ts * 0.03, ts * 0.16 * min(1.0, (f - 0.2) / 0.8))
        if kind == 1:  # pumpkin fruit, drawn behind the leaves' tips
            fruit = lerp_color((150, 190, 70), (242, 140, 40), f)
            fr = ts * (0.05 + 0.24 * f)
            self.disc(surf, fruit, cx, base_y + ts * 0.05, fr)
            if f > 0.5:
                self.ell(surf, darker(fruit, 0.78), cx, base_y + ts * 0.05, fr * 1.0, fr * 2.0, 1)
                self.ell(surf, darker(fruit, 0.78), cx, base_y + ts * 0.05, fr * 1.7, fr * 2.0, 1)
            if f > 0.4:
                pygame.draw.rect(surf, (96, 120, 50),
                                 (int(cx - ts * 0.02), int(base_y + ts * 0.05 - fr - ts * 0.06),
                                  max(2, int(ts * 0.05)), max(2, int(ts * 0.07))))

        self.ell(surf, leaf2, cx - ts * 0.13 * s, base_y - lh * 0.15, lw * 1.9, lh * 0.7)
        self.ell(surf, leaf2, cx + ts * 0.13 * s, base_y - lh * 0.15, lw * 1.9, lh * 0.7)
        self.ell(surf, leaf, cx, base_y - lh * 0.45, lw * 1.5, lh * 1.1)

        if f >= 1.0:  # ready to harvest: pulsing ring
            self.disc(surf, (255, 224, 102), tile.centerx, tile.centery,
                      ts * 0.44 + math.sin(t * 6) * ts * 0.025, max(1, ts // 16))
        elif ts >= 24:  # growth progress
            bar = pygame.Rect(tile.x + 4, tile.bottom - 6, ts - 8, 3)
            pygame.draw.rect(surf, (40, 30, 22), bar)
            pygame.draw.rect(surf, (178, 235, 120), (bar.x, bar.y, int(bar.w * f), bar.h))

    def _farmer(self, surf, cx, cy, ts, color, t, moving):
        cy += math.sin(t * 14) * ts * 0.035 if moving else 0.0
        self.shadow(surf, cx, cy + ts * 0.31, ts * 0.46, ts * 0.12)
        body = pygame.Rect(0, 0, int(ts * 0.34), int(ts * 0.30))
        body.center = (int(cx), int(cy + ts * 0.13))
        pygame.draw.rect(surf, color, body, border_radius=max(2, int(ts * 0.08)))
        pygame.draw.rect(surf, darker(color), body, 1, border_radius=max(2, int(ts * 0.08)))
        self.disc(surf, (246, 210, 172), cx, cy - ts * 0.09, ts * 0.13)
        self.ell(surf, (224, 186, 92), cx, cy - ts * 0.19, ts * 0.52, ts * 0.13)
        self.ell(surf, (238, 204, 112), cx, cy - ts * 0.25, ts * 0.27, ts * 0.17)
        if ts >= 22:
            self.disc(surf, (40, 40, 40), cx - ts * 0.045, cy - ts * 0.09, max(1, ts * 0.018))
            self.disc(surf, (40, 40, 40), cx + ts * 0.045, cy - ts * 0.09, max(1, ts * 0.018))

    # -- HUD strip: day, energy, gold, tonight's forecast
    def hud(self, surf, rect, r: Runner):
        env = r.env
        cy = rect.centery
        x = rect.x
        day = min(env.day + 1, env.max_days)
        x = self.text(surf, f"Day {day}/{env.max_days}", (x, cy), 15, TEXT, True, "midleft").right + 14

        frac = max(0.0, min(1.0, env.energy / env.energy_per_day))
        bar = pygame.Rect(x, cy - 5, int(max(60, min(130, rect.w * 0.27))), 10)
        pygame.draw.rect(surf, (58, 64, 74), bar, border_radius=5)
        fill_color = GOOD if frac > 0.5 else (WARN if frac > 0.25 else BAD)
        pygame.draw.rect(surf, fill_color, (bar.x, bar.y, int(bar.w * frac), bar.h), border_radius=5)
        x = self.text(surf, f"{max(env.energy, 0)}", (bar.right + 6, cy), 13, MUTED, False, "midleft").right + 14

        self.disc(surf, GOLD, x + 7, cy, 7)
        self.disc(surf, (190, 140, 20), x + 7, cy, 7, 1)
        self.text(surf, f"{env.gold}", (x + 19, cy), 15, GOLD, True, "midleft")

        ix = rect.right - 46
        if env.rain_tonight:
            self._cloud(surf, ix, cy)
            self.text(surf, "rain", (rect.right, cy), 13, (150, 195, 255), False, "midright")
        else:
            self._sun(surf, ix, cy)
            self.text(surf, "dry", (rect.right, cy), 13, MUTED, False, "midright")

    def _sun(self, surf, cx, cy):
        for i in range(8):
            a = i * math.pi / 4
            pygame.draw.line(surf, (255, 200, 60), (int(cx + math.cos(a) * 8), int(cy + math.sin(a) * 8)),
                             (int(cx + math.cos(a) * 11), int(cy + math.sin(a) * 11)), 2)
        self.disc(surf, (255, 205, 70), cx, cy, 6)

    def _cloud(self, surf, cx, cy):
        col = (172, 182, 198)
        self.disc(surf, col, cx - 5, cy - 1, 5)
        self.disc(surf, col, cx + 3, cy - 3, 6)
        self.disc(surf, col, cx + 8, cy, 4)
        pygame.draw.rect(surf, col, (int(cx - 8), int(cy), 18, 4))
        for dx in (-5, 1, 7):
            pygame.draw.line(surf, (110, 170, 255), (int(cx + dx), int(cy + 7)), (int(cx + dx - 2), int(cy + 11)), 2)

    # -- chart
    def chart(self, surf, rect, series, xmax, title=None):
        pygame.draw.rect(surf, CHART_BG, rect, border_radius=8)
        top = 24 if title else 10
        plot = pygame.Rect(rect.x + 42, rect.y + top, rect.w - 42 - 12, rect.h - top - 22)
        if title:
            self.text(surf, title, (rect.x + 10, rect.y + 5), 13, MUTED, True)
        if plot.w < 40 or plot.h < 30:
            return
        top_value = max([100.0] + [p[1] for s in series for p in s["pts"]])
        step = next((s for s in (25, 50, 100, 200, 250, 500, 1000, 2500, 5000) if math.ceil(top_value / s) <= 5), 10000)
        divisions = max(2, math.ceil(top_value / step))
        ymax = divisions * step

        def to_px(xv, yv):
            return (plot.x + xv / xmax * plot.w, plot.bottom - yv / ymax * plot.h)

        for i in range(divisions + 1):
            v = i * step
            py = int(to_px(0, v)[1])
            pygame.draw.line(surf, (50, 58, 70), (plot.x, py), (plot.right, py), 1)
            self.text(surf, f"{int(v)}", (plot.x - 6, py), 11, FAINT, False, "midright")
        for d in range(0, int(xmax) + 1, max(1, int(xmax) // 4)):
            px = int(to_px(d, 0)[0])
            self.text(surf, f"{d}", (px, plot.bottom + 4), 11, FAINT, False, "midtop")

        old = surf.get_clip()
        surf.set_clip(plot.inflate(6, 6))
        for s in series:
            pts = [to_px(x, y) for x, y in s["pts"]]
            if len(pts) >= 2:
                pygame.draw.lines(surf, s["color"], False, pts, s.get("w", 2))
            if pts:
                self.disc(surf, s["color"], pts[-1][0], pts[-1][1], 3 if s.get("w", 2) < 3 else 4)
        surf.set_clip(old)

    # -- one panel of the compare view
    def panel(self, surf, rect, r: Runner, t: float, selected: bool, hover: bool):
        pygame.draw.rect(surf, PANEL_HI if hover else PANEL, rect, border_radius=10)
        if selected:
            pygame.draw.rect(surf, r.color, rect, 2, border_radius=10)
        inner = rect.inflate(-20, -20)

        title = pygame.Rect(inner.x, inner.y, inner.w, 24)
        self.disc(surf, r.color, title.x + 7, title.centery, 7)
        name_r = self.text(surf, r.name, (title.x + 20, title.centery), 17, TEXT, True, "midleft")
        step_r = self.text(surf, f"step {r.steps}", (title.right, title.centery), 13, MUTED, False, "midright")
        badge, bcolor = r.badge()
        self.text(surf, badge, (step_r.left - 12, title.centery), 12, bcolor, True, "midright",
                  maxw=max(40, step_r.left - 12 - name_r.right - 8))

        hud = pygame.Rect(inner.x, title.bottom + 4, inner.w, 24)
        self.hud(surf, hud, r)

        foot_h = 40
        top = hud.bottom + 6
        area = pygame.Rect(inner.x, top, inner.w, max(40, inner.bottom - foot_h - top))
        board = self.farm(surf, area, r, t)
        if r.done:
            self.done_overlay(surf, board, r)

        foot = pygame.Rect(inner.x, inner.bottom - foot_h + 6, inner.w, foot_h - 6)
        if r.last_action is None:
            line1, c1 = "ready", MUTED
        else:
            name = r.action_names[r.last_action]
            extra = f"  {r.last_delta:+d}g" if r.last_delta else ""
            line1 = ("x " if not r.last_valid else "") + name + extra
            c1 = BAD if not r.last_valid else TEXT
        self.text(surf, line1, (foot.x, foot.y), 14, c1, True, maxw=foot.w * 0.65)
        sc = r.score_text()
        if sc:
            self.text(surf, sc, (foot.right, foot.y), 13, MUTED, False, "topright")
        info = r.info
        self.text(surf, f"harvests {info['harvests']}   plantings {info['plantings']}   "
                        f"invalid {info['invalid_actions']}", (foot.x, foot.y + 19), 13, MUTED, maxw=foot.w)

    def done_overlay(self, surf, board, r: Runner):
        self.overlay(surf, board, (10, 14, 18, 175))
        cx, cy = board.center
        big = max(18, min(40, board.w // 9))
        self.text(surf, "Season complete", (cx, cy - big * 0.95), 15, MUTED, False, "center")
        self.text(surf, f"{int(r.final_gold)} gold", (cx, cy), big, GOLD, True, "center")
        self.text(surf, f"profit {int(r.final_gold) - 100:+d}", (cx, cy + big * 0.85), 14, TEXT, False, "center")

    def section(self, surf, x, y, w, title, sub=None):
        self.text(surf, title, (x, y), 14, TEXT, True)
        if sub:
            self.text(surf, sub, (x + w, y + 1), 12, FAINT, False, "topright", maxw=w * 0.6)
        pygame.draw.line(surf, (58, 66, 80), (x, y + 21), (x + w, y + 21), 1)
        return y + 28

    # -- bars of action scores (Q-values or probabilities) for the solo view
    def policy_bars(self, surf, rect, r: Runner) -> int:
        """Draws into rect (x, y, w, available_h); returns the y just below what was drawn."""
        names = r.action_names
        n = len(names)
        scores, value = r.scores()
        mask = np.asarray(r.dec_info["action_mask"], dtype=bool)
        chosen = r.last_action if r.steps > 0 else None

        y = self.section(surf, rect.x, rect.y, rect.w, r.policy.score_title, "state before the last action")
        rh = max(16, min(24, (rect.bottom - y - 40) // n))
        label_w, val_w = 112, 52
        bx0 = rect.x + label_w + 8
        bw = max(30, rect.w - label_w - val_w - 16)

        vals = np.asarray(scores, dtype=np.float64)
        lo, hi = min(0.0, float(vals.min())), max(0.0, float(vals.max()))
        if hi - lo < 1e-9:
            hi = lo + 1e-9
        zero_x = bx0 + (0 - lo) / (hi - lo) * bw
        is_prob = r.policy.kind != "dqn"

        for i in range(n):
            row = pygame.Rect(rect.x - 4, y + i * rh, rect.w + 8, rh)
            if i == chosen:
                pygame.draw.rect(surf, PANEL_HI, row, border_radius=5)
                pygame.draw.rect(surf, r.color, row, 1, border_radius=5)
            valid = bool(mask[i])
            label_color = TEXT if valid else FAINT
            prefix = "> " if i == chosen else ""
            self.text(surf, prefix + names[i], (rect.x + label_w, row.centery), 13, label_color,
                      i == chosen, "midright", maxw=label_w)
            v = float(vals[i])
            vx = bx0 + (v - lo) / (hi - lo) * bw
            color = r.color if valid else (128, 84, 84)
            bar = pygame.Rect(int(min(zero_x, vx)), row.y + 4, max(1, int(abs(vx - zero_x))), rh - 8)
            pygame.draw.rect(surf, color, bar, border_radius=3)
            txt = f"{v * 100:.0f}%" if is_prob else f"{v:+.2f}"
            self.text(surf, txt, (rect.right, row.centery), 12, MUTED if valid else FAINT, False, "midright")
        if not is_prob or lo < 0:
            pygame.draw.line(surf, FAINT, (int(zero_x), y), (int(zero_x), y + n * rh), 1)
        y += n * rh + 4

        notes = []
        if value is not None:
            notes.append(f"{r.policy.value_label} = {value:+.2f}")
        if r.policy.kind == "ppo":
            notes.append(f"{float(vals[~mask].sum()) * 100:.0f}% probability on invalid actions")
        elif r.policy.kind == "dqn":
            notes.append("dim red = invalid now (masked)")
        if notes:
            self.text(surf, "   |   ".join(notes), (rect.x, y), 12, MUTED, maxw=rect.w)
            y += 18
        return y


# --------------------------------------------------------------------------- the app
HINTS = [
    "Space pause   Right step   Up/Down speed   F end of day   N next season   R restart   A auto-next   "
    "T PPO sampling   Tab view   1-5 / [ ] agent   P screenshot   Esc back/quit",
    "Space pause  Right step  Up/Down speed  F day  N next  R redo  A auto  T PPO mode  Tab view  P photo  Esc quit",
    "Space pause | Up/Down speed | Tab view | Esc quit",
]


class App:
    def __init__(self, args, runners: list[Runner]):
        self.args = args
        self.runners = runners
        self.ui = UI()
        self.history: dict[str, list[float]] = {r.key: [] for r in runners}
        self.paused = args.paused
        self.speed_idx = min(range(len(SPEEDS)), key=lambda i: abs(SPEEDS[i] - args.speed))
        self.auto_next = not args.no_auto_next
        self.view = "compare"
        self.selected = 0
        self.accum = 0.0
        self.t = 0.0
        self.running = True
        self.panel_rects: list = []
        self.tab_rects: list = []
        self.toast = ("", 0.0)
        self.season = 0
        self.season_done = False
        self.done_since = 0.0
        self.pending_screenshot_season: int | None = None
        self.start_season(0)

    @property
    def speed(self) -> int:
        return SPEEDS[self.speed_idx]

    # -- simulation control
    def start_season(self, index: int) -> None:
        self.season = index
        self.season_done = False
        self.accum = 0.0
        for r in self.runners:
            r.reset(self.args.seed + index)

    def check_complete(self) -> bool:
        if self.season_done:
            return True
        if all(r.done for r in self.runners):
            self.season_done = True
            self.done_since = self.t
            self.pending_screenshot_season = self.season + 1
            for r in self.runners:
                self.history[r.key].append(r.final_gold)
            return True
        return False

    def advance(self, n: int, budget: float = 0.035) -> None:
        """Run up to n steps for every agent, but never block the window for long."""
        deadline = time.perf_counter() + budget
        for _ in range(n):
            for r in self.runners:
                r.step()
            if self.check_complete() or time.perf_counter() > deadline:
                break

    def fast_forward_day(self) -> None:
        for r in self.runners:
            d0, guard = r.env.day, 0
            while not r.done and r.env.day == d0 and guard < MAX_STEPS:
                r.step()
                guard += 1
        self.check_complete()

    def update(self, dt: float) -> None:
        self.t += dt
        if not self.paused and not self.season_done:
            self.accum += self.speed * dt
            n = int(self.accum)
            self.accum -= n
            if n > 0:
                self.advance(n)
            self.accum = min(self.accum, 1.0)
        if (self.season_done and self.pending_screenshot_season is None
                and self.auto_next and not self.paused
                and self.t - self.done_since >= self.args.end_pause):
            self.start_season(self.season + 1)
        for r in self.runners:
            r.update_fx(dt, self.speed, self.paused)

    def say(self, text: str) -> None:
        self.toast = (text, self.t + 2.2)

    # -- input
    def select(self, index: int, solo: bool = True) -> None:
        self.selected = index % len(self.runners)
        if solo:
            self.view = "solo"

    def handle(self, event) -> None:
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.MOUSEWHEEL:
            self.speed_idx = max(0, min(len(SPEEDS) - 1, self.speed_idx + (1 if event.y > 0 else -1)))
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                rects = self.panel_rects if self.view == "compare" else self.tab_rects
                for i, rect in rects:
                    if rect.collidepoint(event.pos):
                        self.select(i)
                        break
            elif event.button == 3 and self.view == "solo":
                self.view = "compare"
        elif event.type == pygame.KEYDOWN:
            self.handle_key(event.key)

    def handle_key(self, key) -> None:
        if key in (pygame.K_ESCAPE,):
            if self.view == "solo":
                self.view = "compare"
            else:
                self.running = False
        elif key == pygame.K_q:
            self.running = False
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key in (pygame.K_RIGHT, pygame.K_PERIOD):
            if not self.season_done:
                self.advance(1)
        elif key in (pygame.K_UP, pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.speed_idx = min(len(SPEEDS) - 1, self.speed_idx + 1)
        elif key in (pygame.K_DOWN, pygame.K_MINUS, pygame.K_KP_MINUS):
            self.speed_idx = max(0, self.speed_idx - 1)
        elif key == pygame.K_f:
            self.fast_forward_day()
        elif key == pygame.K_n:
            self.start_season(self.season + 1)
        elif key == pygame.K_r:
            self.start_season(self.season)
        elif key == pygame.K_a:
            self.auto_next = not self.auto_next
            self.say("auto-advance to the next season: " + ("on" if self.auto_next else "off"))
        elif key == pygame.K_t:
            ppo = [r.policy for r in self.runners if r.policy.kind == "ppo"]
            if ppo:
                mode = not ppo[0].deterministic
                for p in ppo:
                    p.deterministic = mode
                self.say("PPO: greedy actions (like your evaluate())" if mode
                         else "PPO: sampling actions (like training)")
        elif key == pygame.K_TAB:
            self.view = "solo" if self.view == "compare" else "compare"
        elif key == pygame.K_LEFTBRACKET:
            self.select(self.selected - 1, solo=self.view == "solo")
        elif key == pygame.K_RIGHTBRACKET:
            self.select(self.selected + 1, solo=self.view == "solo")
        elif key == pygame.K_p:
            self.screenshot()
        elif pygame.K_1 <= key <= pygame.K_9:
            idx = key - pygame.K_1
            if idx < len(self.runners):
                self.select(idx)

    def screenshot(self, season_number: int | None = None, *, automatic: bool = False) -> Path:
        folder = Path("screenshots")
        folder.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if season_number is None:
            filename = f"farm_{timestamp}.png"
        else:
            filename = f"farm_season_{season_number:03d}_results_{timestamp}.png"
        path = folder / filename
        previous_view = self.view
        if automatic:
            # Season screenshots should show the final comparison and leaderboard,
            # even if the user was viewing one agent in solo mode.
            self.view = "compare"
            self.draw()
            pygame.display.flip()
        pygame.image.save(pygame.display.get_surface(), str(path))
        self.view = previous_view
        if automatic:
            print(f"[farm_gui] saved season results screenshot: {path.resolve()}")
        else:
            self.say(f"saved {path}")
        return path

    # -- drawing
    def draw(self) -> None:
        screen = pygame.display.get_surface()
        W, H = screen.get_size()
        screen.fill(BG)
        top_h, bottom_h = 44, 28
        self.draw_top(screen, pygame.Rect(0, 0, W, top_h))
        body = pygame.Rect(0, top_h, W, H - top_h - bottom_h)
        if self.view == "compare":
            self.draw_compare(screen, body)
        else:
            self.draw_solo(screen, body)
        self.draw_hints(screen, pygame.Rect(0, H - bottom_h, W, bottom_h))
        text, until = self.toast
        if text and self.t < until:
            img = self.ui.render(text, 15, TEXT, True)
            box = img.get_rect(midbottom=(W // 2, H - bottom_h - 10)).inflate(28, 14)
            pygame.draw.rect(screen, (60, 68, 82), box, border_radius=10)
            screen.blit(img, img.get_rect(center=box.center))

    def draw_top(self, screen, rect) -> None:
        ui = self.ui
        pygame.draw.rect(screen, (30, 35, 43), rect)
        ui.text(screen, "FARM AGENTS", (16, rect.centery), 19, GOLD, True, "midleft")
        finished = sum(r.done for r in self.runners)
        info = f"Season {self.season + 1}    seed {self.args.seed + self.season}    {finished}/{len(self.runners)} finished"
        x = ui.text(screen, info, (200, rect.centery), 15, TEXT, False, "midleft").right + 24
        if self.season_done:
            if self.auto_next and not self.paused:
                left = max(0.0, self.args.end_pause - (self.t - self.done_since))
                msg = f"Season complete - next in {left:.1f}s (N to skip)"
            else:
                msg = "Season complete - press N for the next one"
            ui.text(screen, msg, (x, rect.centery), 15, GOLD, True, "midleft")
        state = "PAUSED" if self.paused else f"{self.speed} steps/s"
        ui.text(screen, state, (rect.right - 16, rect.centery - 8), 15, WARN if self.paused else TEXT, True, "midright")
        ui.text(screen, "auto-next " + ("on" if self.auto_next else "off"), (rect.right - 16, rect.centery + 11),
                12, MUTED, False, "midright")

    def draw_hints(self, screen, rect) -> None:
        ui = self.ui
        pygame.draw.rect(screen, (30, 35, 43), rect)
        for hint in HINTS:
            if ui.render(hint, 13, MUTED).get_width() <= rect.w - 24 or hint is HINTS[-1]:
                ui.text(screen, hint, (12, rect.centery), 13, MUTED, False, "midleft")
                break

    # compare view: every agent in its own panel + leaderboard
    def draw_compare(self, screen, body) -> None:
        cells = len(self.runners) + 1
        cols = cells if cells <= 3 else (2 if cells == 4 else 3)
        rows = math.ceil(cells / cols)
        gap = 10
        cw = (body.w - gap * (cols + 1)) // cols
        ch = (body.h - gap * (rows + 1)) // rows
        mouse = pygame.mouse.get_pos()
        self.panel_rects = []
        for i in range(cells):
            rr, cc = divmod(i, cols)
            rect = pygame.Rect(body.x + gap + cc * (cw + gap), body.y + gap + rr * (ch + gap), cw, ch)
            if i < len(self.runners):
                self.ui.panel(screen, rect, self.runners[i], self.t, i == self.selected, rect.collidepoint(mouse))
                self.panel_rects.append((i, rect))
            else:
                self.draw_leaderboard(screen, rect)

    def draw_leaderboard(self, screen, rect) -> None:
        ui = self.ui
        pygame.draw.rect(screen, PANEL, rect, border_radius=10)
        inner = rect.inflate(-24, -20)
        ui.text(screen, "Leaderboard", (inner.x, inner.y), 17, TEXT, True)
        ui.text(screen, f"mean final gold over {len(self.history[self.runners[0].key])} finished season(s)",
                (inner.right, inner.y + 3), 12, FAINT, False, "topright", maxw=inner.w * 0.6)
        y = inner.y + 30
        row_h = 36 if inner.h > 300 else 30
        top_gold = max([150] + [r.env.gold for r in self.runners])
        for r in self.runners:
            hist = self.history[r.key]
            ui.disc(screen, r.color, inner.x + 6, y + 8, 6)
            ui.text(screen, r.name, (inner.x + 18, y), 14, TEXT, True)
            avg = f"avg {np.mean(hist):.0f} ± {np.std(hist):.0f}  (n={len(hist)})" if hist else "avg -"
            ui.text(screen, avg, (inner.right, y + 1), 12, MUTED, False, "topright")
            bar_bg = pygame.Rect(inner.x + 18, y + 19, inner.w - 18, 8)
            pygame.draw.rect(screen, (56, 62, 72), bar_bg, border_radius=4)
            w = int(bar_bg.w * max(0, r.env.gold) / top_gold)
            if w > 0:
                pygame.draw.rect(screen, r.color, (bar_bg.x, bar_bg.y, w, bar_bg.h), border_radius=4)
            y += row_h
        chart = pygame.Rect(inner.x, y + 4, inner.w, inner.bottom - y - 4)
        if chart.h >= 110:
            series = [{"color": r.color, "pts": r.points(), "w": 2} for r in self.runners]
            ui.chart(screen, chart, series, self.runners[0].env.max_days, "Gold by day, this season")

    # solo view: one agent, big
    def draw_solo(self, screen, body) -> None:
        ui = self.ui
        r = self.runners[self.selected]

        tab_h = 34
        x = body.x + 12
        self.tab_rects = []
        for i, rr in enumerate(self.runners):
            label = f"{i + 1}  {rr.name}"
            w = ui.render(label, 15, TEXT, True).get_width() + 30
            tab = pygame.Rect(x, body.y + 6, w, tab_h - 6)
            sel = i == self.selected
            pygame.draw.rect(screen, rr.color if sel else PANEL, tab, border_radius=8)
            ui.text(screen, label, tab.center, 15, (20, 24, 28) if sel else TEXT, True, "center")
            if not sel:
                ui.disc(screen, rr.color, tab.x + 9, tab.centery, 3)
            self.tab_rects.append((i, tab))
            x += w + 8
        badge, bcolor = r.badge()
        ui.text(screen, badge, (body.right - 14, body.y + 6 + (tab_h - 6) // 2), 13, bcolor, True, "midright")

        content = pygame.Rect(body.x + 12, body.y + tab_h + 10, body.w - 24, body.h - tab_h - 18)
        hud_h = 30
        side = max(120, min(content.h - hud_h, int(content.w * 0.5)))
        self.ui.hud(screen, pygame.Rect(content.x, content.y, side, hud_h), r)
        board = ui.farm(screen, pygame.Rect(content.x, content.y + hud_h, side, side), r, self.t)
        if r.done:
            ui.done_overlay(screen, board, r)

        right = pygame.Rect(content.x + side + 22, content.y, content.right - content.x - side - 22, content.h)
        if right.w < 220:
            return
        two_col = right.w >= 640
        if two_col:
            cw = (right.w - 22) // 2
            col1 = pygame.Rect(right.x, right.y, cw, right.h)
            col2 = pygame.Rect(right.x + cw + 22, right.y, cw, right.h)
        else:
            col1 = col2 = right

        y = ui.policy_bars(screen, pygame.Rect(col1.x, col1.y, col1.w, col1.h), r) + 6
        y = self.draw_stats(screen, pygame.Rect(col1.x, y, col1.w, col1.bottom - y), r)

        y2 = col2.y if two_col else y + 6
        chart_h = max(120, int((col2.bottom - y2) * (0.5 if two_col else 0.9)))
        chart_h = min(chart_h, col2.bottom - y2)
        if chart_h >= 110:
            series = []
            for rr in self.runners:
                mine = rr is r
                color = rr.color if mine else lerp_color(rr.color, CHART_BG, 0.62)
                series.append({"color": color, "pts": rr.points(), "w": 3 if mine else 1, "mine": mine})
            series.sort(key=lambda s: s["mine"])  # draw the selected agent last, on top
            ui.chart(screen, pygame.Rect(col2.x, y2, col2.w, chart_h), series,
                     r.env.max_days, f"Gold by day - {r.name} highlighted")
            y2 += chart_h + 10
        if two_col:
            self.draw_log(screen, pygame.Rect(col2.x, y2, col2.w, col2.bottom - y2), r)

    def draw_stats(self, screen, rect, r: Runner) -> int:
        if rect.h < 70:
            return rect.y
        ui = self.ui
        env = r.env
        hist = self.history[r.key]
        rows = [
            ("Gold", f"{env.gold}   (profit {env.gold - 100:+d})"),
            ("Energy", f"{max(env.energy, 0)}/{env.energy_per_day}"),
            ("Steps this season", f"{r.steps}"),
            ("Harvests / plantings", f"{r.info['harvests']} / {r.info['plantings']}"),
            ("Invalid actions", f"{r.info['invalid_actions']}"),
            ("Season return", f"{r.total_return:.3f}"),
            ("Final gold, past seasons", f"{np.mean(hist):.0f} ± {np.std(hist):.0f}  (n={len(hist)})" if hist else "-"),
        ]
        y = ui.section(screen, rect.x, rect.y, rect.w, "Season stats")
        rh = 19 if rect.bottom - y >= len(rows) * 19 else 16
        for label, value in rows:
            if y + rh > rect.bottom:
                break
            ui.text(screen, label, (rect.x, y), 13, MUTED)
            ui.text(screen, value, (rect.right, y), 13, TEXT, False, "topright")
            y += rh
        return y

    def draw_log(self, screen, rect, r: Runner) -> None:
        if rect.h < 60:
            return
        ui = self.ui
        y = ui.section(screen, rect.x, rect.y, rect.w, "Recent actions")
        for day, name, ok, delta in r.log:
            if y + 17 > rect.bottom:
                break
            color = TEXT if ok else BAD
            ui.text(screen, f"d{day}", (rect.x, y), 13, FAINT)
            ui.text(screen, ("x " if not ok else "") + name, (rect.x + 36, y), 13, color, not ok)
            if delta:
                ui.text(screen, f"{delta:+d}g", (rect.right, y), 13, GOLD if delta > 0 else (230, 150, 150),
                        False, "topright")
            y += 17

    # -- main loop
    def run(self) -> None:
        clock = pygame.time.Clock()
        while self.running:
            dt = min(clock.tick(60) / 1000.0, 0.1)
            for event in pygame.event.get():
                self.handle(event)
            self.update(dt)
            self.draw()
            pygame.display.flip()
            if self.pending_screenshot_season is not None:
                season_number = self.pending_screenshot_season
                self.pending_screenshot_season = None
                self.screenshot(season_number, automatic=True)


# --------------------------------------------------------------------------- entry point
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Watch trained agents play FarmEnv in pygame.")
    p.add_argument("--seed", type=int, default=100_000,
                   help="seed of the first season (100000 = the held-out seeds your evaluate() uses)")
    p.add_argument("--models-dir", default="models", help="folder holding the saved checkpoints")
    p.add_argument("--agents", default="mlp_dqn,cnn_dqn,mlp_ppo,cnn_ppo,random",
                   help="comma-separated: mlp_dqn, cnn_dqn, mlp_ppo, cnn_ppo, random")
    for spec in SPECS:
        p.add_argument(f"--{spec.key.replace('_', '-')}", dest=spec.key, default=None,
                       metavar="CKPT", help=f"checkpoint for {spec.label} (default: <models-dir>/{spec.ckpt})")
    p.add_argument("--device", default="cpu", help="cpu is plenty for these small networks")
    p.add_argument("--speed", type=int, default=15, help="initial environment steps per second")
    p.add_argument("--paused", action="store_true", help="start paused")
    p.add_argument("--no-auto-next", action="store_true", help="wait for N after each season")
    p.add_argument("--end-pause", type=float, default=3.0, help="seconds to show the final scores")
    p.add_argument("--sample-ppo", action="store_true",
                   help="PPO agents sample actions (as in training) instead of acting greedily")
    p.add_argument("--width", type=int, default=1400)
    p.add_argument("--height", type=int, default=860)
    p.add_argument(
        "--seasons",
        type=int,
        default=12,
        help="number of seasons to run (12 seasons is 3 years)",
    )
    args = p.parse_args(argv)
    if args.seasons < 1:
        p.error("--seasons must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    runners = [r for r in (build_runner(k.strip(), args) for k in args.agents.split(",") if k.strip()) if r]
    if not runners:
        sys.exit("[farm_gui] nothing to show - check --agents")
    if all(r.status != "trained" for r in runners if r.key != "random"):
        print("[farm_gui] no trained checkpoints found - train an agent first, e.g. "
              "`python cnn_ppo_agent.py --days 500`, or pass --models-dir")
    pygame.display.init()  # no need for pygame's audio
    pygame.font.init()
    pygame.display.set_caption("Farm agents")
    pygame.display.set_mode((args.width, args.height), pygame.RESIZABLE)
    try:
        App(args, runners).run()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
