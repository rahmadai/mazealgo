"""Policies (how to rank moves) and the policy-guided search that uses them."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import maze_features
from .maze import ACTIONS, Cell, Maze, bfs_shortest_path


# --------------------------------------------------------------------------
# Policies: each returns a score table of shape (h, w, 4); higher = better.
# --------------------------------------------------------------------------
class RandomPolicy:
    """Generation 0: knows nothing, ranks moves at random."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def score_table(self, maze: Maze) -> np.ndarray:
        return self.rng.random((maze.h, maze.w, 4))


class ManhattanPolicy:
    """Hand-written baseline: prefer moves that reduce distance to the goal."""

    name = "manhattan"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def score_table(self, maze: Maze) -> np.ndarray:
        scores = self.rng.random((maze.h, maze.w, 4)) * 1e-3  # tie-breaking
        gr, gc = maze.goal
        for r in range(maze.h):
            for c in range(maze.w):
                d = abs(r - gr) + abs(c - gc)
                for a, (dr, dc) in enumerate(ACTIONS):
                    scores[r, c, a] += d - (abs(r + dr - gr) + abs(c + dc - gc))
        return scores


class LearnedPolicy:
    """A scikit-learn classifier predicting P(move lies on a good path)."""

    def __init__(self, model, name: str = "learned"):
        self.model = model
        self.name = name

    def score_table(self, maze: Maze) -> np.ndarray:
        X, index = maze_features(maze)
        proba = self.model.predict_proba(X)[:, 1]
        scores = np.full((maze.h, maze.w, 4), -np.inf)
        for ((r, c), a), p in zip(index, proba):
            scores[r, c, a] = p
        return scores


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------
@dataclass
class SolveResult:
    solved: bool
    path: list[Cell]
    expansions: int  # number of distinct cells the agent had to visit
    explored: set[Cell] = field(default_factory=set)


def guided_dfs(maze: Maze, scores: np.ndarray, budget: int | None = None) -> SolveResult:
    """Depth-first search that always tries the highest-scoring unvisited move.

    It behaves like a walker in the maze: go to the most promising neighbour,
    and backtrack when stuck. A better policy => fewer wasted cells visited.
    """
    budget = maze.n_cells if budget is None else budget
    path = [maze.start]
    visited = {maze.start}
    while path:
        cur = path[-1]
        if cur == maze.goal:
            return SolveResult(True, list(path), len(visited), visited)
        candidates = [
            (scores[cur[0], cur[1], a], nxt)
            for a, nxt in maze.neighbors(cur)
            if nxt not in visited
        ]
        if not candidates:
            path.pop()  # dead end: backtrack
            continue
        if len(visited) >= budget:
            break  # out of thinking budget
        _, best = max(candidates, key=lambda t: t[0])
        visited.add(best)
        path.append(best)
    return SolveResult(False, [], len(visited), visited)


def solve(maze: Maze, policy, budget: int | None = None) -> SolveResult:
    return guided_dfs(maze, policy.score_table(maze), budget)


def self_refine(maze: Maze, result: SolveResult) -> list[Cell]:
    """Self-critique step: shorten our own path using only cells we explored.

    No outside knowledge is used: BFS runs on the sub-maze the agent has
    already seen. This makes the training targets better than the raw
    behaviour that produced them (the core of the self-improvement loop).
    """
    refined = bfs_shortest_path(maze, allowed=result.explored)
    return refined if refined is not None else result.path
