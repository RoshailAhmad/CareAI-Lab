"""Reinforcement learning: a robot learns to reach the ward by trial and error.

Grid world: free cells, walls, wet-floor hazards (big penalty, and the robot slips
back to the start) and a goal.
Two tabular algorithms: Q-learning (off-policy) and SARSA (on-policy),
both with an epsilon-greedy policy whose exploration decays over time.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
ACTION_ARROWS = ["↑", "↓", "←", "→"]

FREE, WALL, HAZARD, GOAL = 0, 1, 2, 3


@dataclass
class RLConfig:
    algorithm: str = "Q-learning"  # or "SARSA"
    episodes: int = 500
    alpha: float = 0.1  # learning rate
    gamma: float = 0.95  # discount factor
    epsilon: float = 1.0  # starting exploration rate
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.99
    step_reward: float = -1.0
    hazard_reward: float = -50.0
    goal_reward: float = 100.0
    max_steps: int = 200
    seed: int = 0


@dataclass
class RLResult:
    q: np.ndarray  # shape (rows, cols, 4)
    episode_rewards: list[float]
    episode_steps: list[int]
    success: list[bool]
    epsilons: list[float]


def default_world() -> np.ndarray:
    """A 6x10 hospital corridor: start top-left, ward top-right, and a strip of wet floor
    between them along the shortest route (the classic "cliff walking" layout)."""
    layout = [
        "SHHHHHHHHG",
        "..........",
        "..........",
        "...#..#...",
        "..........",
        ".##....##.",
    ]
    world = np.zeros((len(layout), len(layout[0])), dtype=int)
    for r, line in enumerate(layout):
        for c, ch in enumerate(line):
            world[r, c] = {"#": WALL, "H": HAZARD, "G": GOAL}.get(ch, FREE)
    return world


def random_world(rows: int, cols: int, wall_density: float, hazard_density: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    roll = rng.random((rows, cols))
    world = np.where(roll < wall_density, WALL, FREE)
    world[(roll >= wall_density) & (roll < wall_density + hazard_density)] = HAZARD
    world[0, 0] = FREE
    world[rows - 1, cols - 1] = GOAL
    return world


def step(world: np.ndarray, state: tuple[int, int], action: int, cfg: RLConfig, start=(0, 0)):
    r, c = state
    dr, dc = ACTIONS[action]
    nr, nc = r + dr, c + dc
    if not (0 <= nr < world.shape[0] and 0 <= nc < world.shape[1]) or world[nr, nc] == WALL:
        nr, nc = r, c  # bumped into a wall: stay put, still pay the step cost
    cell = world[nr, nc]
    if cell == GOAL:
        return (nr, nc), cfg.goal_reward, True
    if cell == HAZARD:
        return start, cfg.hazard_reward, False  # slipped on a wet floor: penalty, back to the start
    return (nr, nc), cfg.step_reward, False


def _choose(q: np.ndarray, state, epsilon: float, rng: random.Random) -> int:
    if rng.random() < epsilon:
        return rng.randrange(4)
    values = q[state]
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(list(best)))


def train(world: np.ndarray, cfg: RLConfig, start=(0, 0)) -> RLResult:
    rng = random.Random(cfg.seed)
    q = np.zeros((*world.shape, 4))
    eps = cfg.epsilon
    rewards, steps, success, epsilons = [], [], [], []
    for _ in range(cfg.episodes):
        state, total, done = start, 0.0, False
        action = _choose(q, state, eps, rng)
        n = 0
        for n in range(1, cfg.max_steps + 1):
            nxt, reward, done = step(world, state, action, cfg, start)
            total += reward
            next_action = _choose(q, nxt, eps, rng)
            if cfg.algorithm == "SARSA":
                target = reward + (0 if done else cfg.gamma * q[nxt][next_action])
            else:  # Q-learning bootstraps from the best next action
                target = reward + (0 if done else cfg.gamma * q[nxt].max())
            q[state][action] += cfg.alpha * (target - q[state][action])
            state, action = nxt, next_action
            if done:
                break
        rewards.append(total)
        steps.append(n)
        success.append(done)
        epsilons.append(eps)
        eps = max(cfg.epsilon_min, eps * cfg.epsilon_decay)
    return RLResult(q, rewards, steps, success, epsilons)


def greedy_path(world: np.ndarray, q: np.ndarray, start=(0, 0), max_steps: int = 200) -> tuple[list, bool]:
    """Follow the learned policy (always the best action) from start."""
    cfg = RLConfig()
    state, path, seen = start, [start], {start}
    for _ in range(max_steps):
        action = int(np.argmax(q[state]))
        state, _, done = step(world, state, action, cfg, start)
        path.append(state)
        if done:
            return path, True
        if state in seen and len(path) > 2 and path[-2] == state:
            break  # stuck against a wall
        seen.add(state)
    return path, False


def policy_arrows(world: np.ndarray, q: np.ndarray) -> list[list[str]]:
    out = []
    for r in range(world.shape[0]):
        row = []
        for c in range(world.shape[1]):
            cell = world[r, c]
            if cell == WALL:
                row.append("")
            elif cell == GOAL:
                row.append("G")
            elif not q[r, c].any():
                row.append("·")
            else:
                row.append(ACTION_ARROWS[int(np.argmax(q[r, c]))])
        out.append(row)
    return out


def steps_next_to_hazard(world: np.ndarray, path: list) -> int:
    """How many cells of a route touch a wet floor: a measure of how risky the route is."""
    count = 0
    for r, c in path:
        for dr, dc in ACTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < world.shape[0] and 0 <= nc < world.shape[1] and world[nr, nc] == HAZARD:
                count += 1
                break
    return count
