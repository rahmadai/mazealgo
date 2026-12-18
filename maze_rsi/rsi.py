"""The recursive self-improvement (RSI) loop.

Each generation the agent:

1. **Acts**     - solves a batch of fresh mazes with its *current* policy.
2. **Reflects** - shortens each of its own solutions using only what it saw
                  (``self_refine``), turning experience into better labels.
3. **Learns**   - trains a new candidate policy (scikit-learn) on its replay
                  buffer of self-generated data.
4. **Judges**   - candidate vs incumbent on held-out mazes; the candidate
                  replaces the incumbent only if it is measurably better.
5. **Grows**    - when it is good enough, the curriculum gives it bigger mazes.

The improved policy then produces the data for the next generation, so the
agent bootstraps itself from a random walker to an efficient solver without
ever being shown a correct answer (BFS is only used to *score* it).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import maze_features
from .maze import Maze, bfs_shortest_path, generate_maze
from .solver import LearnedPolicy, RandomPolicy, self_refine, solve


@dataclass
class RSIConfig:
    generations: int = 8
    mazes_per_gen: int = 40
    val_mazes: int = 30
    start_size: int = 6
    size_step: int = 3
    max_size: int = 18
    loop_fraction: float = 0.08
    # "Solved" in evaluation = reached the goal visiting at most
    # tight_budget_factor * (optimal path length) cells.
    tight_budget_factor: float = 2.0
    promote_threshold: float = 0.7
    buffer_size: int = 60_000
    seed: int = 0


# --------------------------------------------------------------------------
# Experience -> training data
# --------------------------------------------------------------------------
def experience_from_solution(maze: Maze, path: list) -> tuple[np.ndarray, np.ndarray]:
    """Label every legal move from every cell on ``path``.

    The move the (refined) path takes is labelled 1, the alternatives 0.
    """
    X, index = maze_features(maze)
    row_of = {key: i for i, key in enumerate(index)}
    next_on_path = {path[i]: path[i + 1] for i in range(len(path) - 1)}

    rows, labels = [], []
    for cell, nxt in next_on_path.items():
        for a, neighbour in maze.neighbors(cell):
            rows.append(row_of[(cell, a)])
            labels.append(int(neighbour == nxt))
    return X[rows], np.array(labels, dtype=np.int8)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate(policy, mazes: list[Maze], tight_budget_factor: float = 2.0) -> dict:
    """Score a policy. Uses BFS only as a measuring stick, never for training."""
    solved, efficiency, path_ratio = [], [], []
    for maze in mazes:
        optimal = bfs_shortest_path(maze)
        res = solve(maze, policy)  # full budget: DFS always finds the goal
        solved.append(res.expansions <= tight_budget_factor * len(optimal))
        efficiency.append(res.expansions / len(optimal))
        path_ratio.append(len(res.path) / len(optimal))
    return {
        "success_rate": float(np.mean(solved)),
        "cells_visited_per_optimal": float(np.mean(efficiency)),  # 1.0 = perfect
        "path_len_vs_optimal": float(np.mean(path_ratio)),        # 1.0 = shortest
    }


def make_mazes(n: int, size: int, rng: np.random.Generator, loop_fraction: float):
    return [generate_maze(size, size, rng, loop_fraction) for _ in range(n)]


def new_model(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=seed
    )


# --------------------------------------------------------------------------
# The loop
# --------------------------------------------------------------------------
class SelfImprovingSolver:
    def __init__(self, config: RSIConfig | None = None, verbose: bool = True):
        self.cfg = config or RSIConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.policy = RandomPolicy(seed=self.cfg.seed)  # generation 0
        self.size = self.cfg.start_size
        self.buffer_X: list[np.ndarray] = []
        self.buffer_y: list[np.ndarray] = []
        self.history: list[dict] = []
        self.verbose = verbose

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, flush=True)

    def _add_to_buffer(self, X: np.ndarray, y: np.ndarray) -> None:
        self.buffer_X.append(X)
        self.buffer_y.append(y)
        while sum(len(b) for b in self.buffer_y) > self.cfg.buffer_size:
            self.buffer_X.pop(0)  # forget the oldest (worst-policy) experience
            self.buffer_y.pop(0)

    def run_generation(self, gen: int) -> dict:
        cfg = self.cfg

        # 1. ACT: solve fresh mazes with the current policy.
        train_mazes = make_mazes(cfg.mazes_per_gen, self.size, self.rng, cfg.loop_fraction)
        raw_len, refined_len = [], []
        for maze in train_mazes:
            result = solve(maze, self.policy)
            # 2. REFLECT: improve our own answer with what we explored.
            refined = self_refine(maze, result)
            raw_len.append(len(result.path))
            refined_len.append(len(refined))
            self._add_to_buffer(*experience_from_solution(maze, refined))

        # 3. LEARN: train a candidate successor on self-generated data.
        X = np.vstack(self.buffer_X)
        y = np.concatenate(self.buffer_y)
        model = new_model(cfg.seed + gen)
        model.fit(X, y)
        candidate = LearnedPolicy(model, name=f"gen{gen + 1}")

        # 4. JUDGE: keep the candidate only if it beats the incumbent.
        val_mazes = make_mazes(cfg.val_mazes, self.size, self.rng, cfg.loop_fraction)
        inc = evaluate(self.policy, val_mazes, cfg.tight_budget_factor)
        cand = evaluate(candidate, val_mazes, cfg.tight_budget_factor)
        accepted = (
            cand["cells_visited_per_optimal"] < inc["cells_visited_per_optimal"]
            and cand["success_rate"] >= inc["success_rate"]
        )
        if accepted:
            self.policy = candidate
        best = cand if accepted else inc

        # 5. GROW: harder mazes once the agent is competent.
        promoted = best["success_rate"] >= cfg.promote_threshold and self.size < cfg.max_size
        record = {
            "generation": gen + 1,
            "maze_size": self.size,
            "train_rows": int(len(y)),
            "self_refine_gain": float(1 - np.mean(refined_len) / np.mean(raw_len)),
            "incumbent": inc,
            "candidate": cand,
            "accepted": bool(accepted),
            "policy": self.policy.name,
            "promoted": bool(promoted),
        }
        self._log(
            f"gen {gen + 1:>2} | size {self.size:>2}x{self.size:<2} | rows {len(y):>6} | "
            f"incumbent eff {inc['cells_visited_per_optimal']:.2f} succ {inc['success_rate']:.0%} | "
            f"candidate eff {cand['cells_visited_per_optimal']:.2f} succ {cand['success_rate']:.0%} | "
            f"{'ACCEPT' if accepted else 'reject'}"
            f"{' -> promote' if promoted else ''}"
        )
        if promoted:
            self.size = min(self.size + cfg.size_step, cfg.max_size)
        return record

    def run(self) -> list[dict]:
        self._log(f"Recursive self-improvement, config: {asdict(self.cfg)}")
        self._log("eff = cells visited / optimal path length (1.00 is perfect)\n")
        for gen in range(self.cfg.generations):
            self.history.append(self.run_generation(gen))
        return self.history
