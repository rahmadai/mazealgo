"""Maze generation and exact (reference) solving.

A maze of ``h x w`` cells is stored as a ``(2h+1) x (2w+1)`` numpy grid where
``1`` is a wall and ``0`` is open floor. Cell ``(r, c)`` lives at grid position
``(2r+1, 2c+1)``; the grid square between two neighbouring cells is the wall
(or opening) that separates them.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

WALL, OPEN = 1, 0

# Action order is shared by the whole project: UP, RIGHT, DOWN, LEFT.
ACTIONS: list[tuple[int, int]] = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ACTION_NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]

Cell = tuple[int, int]


@dataclass
class Maze:
    grid: np.ndarray
    start: Cell
    goal: Cell

    @property
    def h(self) -> int:
        return (self.grid.shape[0] - 1) // 2

    @property
    def w(self) -> int:
        return (self.grid.shape[1] - 1) // 2

    @property
    def n_cells(self) -> int:
        return self.h * self.w

    def can_move(self, cell: Cell, action: int) -> bool:
        dr, dc = ACTIONS[action]
        return self.grid[2 * cell[0] + 1 + dr, 2 * cell[1] + 1 + dc] == OPEN

    def neighbors(self, cell: Cell):
        """Yield ``(action, next_cell)`` for every legal move from ``cell``."""
        for a, (dr, dc) in enumerate(ACTIONS):
            if self.can_move(cell, a):
                yield a, (cell[0] + dr, cell[1] + dc)

    def degree(self, cell: Cell) -> int:
        return sum(1 for _ in self.neighbors(cell))


def generate_maze(
    h: int,
    w: int,
    rng: np.random.Generator,
    loop_fraction: float = 0.08,
) -> Maze:
    """Recursive-backtracker maze, plus a few removed walls to create loops.

    Start and goal are random cells that are reasonably far apart, so the
    learned policy cannot simply memorise "always go down-right".
    """
    grid = np.ones((2 * h + 1, 2 * w + 1), dtype=np.int8)
    visited = np.zeros((h, w), dtype=bool)

    stack = [(int(rng.integers(h)), int(rng.integers(w)))]
    visited[stack[0]] = True
    grid[2 * stack[0][0] + 1, 2 * stack[0][1] + 1] = OPEN
    while stack:
        r, c = stack[-1]
        options = [
            (dr, dc)
            for dr, dc in ACTIONS
            if 0 <= r + dr < h and 0 <= c + dc < w and not visited[r + dr, c + dc]
        ]
        if not options:
            stack.pop()
            continue
        dr, dc = options[int(rng.integers(len(options)))]
        nr, nc = r + dr, c + dc
        grid[2 * r + 1 + dr, 2 * c + 1 + dc] = OPEN  # knock down the wall
        grid[2 * nr + 1, 2 * nc + 1] = OPEN
        visited[nr, nc] = True
        stack.append((nr, nc))

    # Remove some interior walls so there are multiple routes (loops).
    interior_walls = [
        (i, j)
        for i in range(1, 2 * h)
        for j in range(1, 2 * w)
        if grid[i, j] == WALL and (i % 2) != (j % 2)
    ]
    n_remove = int(loop_fraction * len(interior_walls))
    if n_remove:
        for k in rng.choice(len(interior_walls), size=n_remove, replace=False):
            grid[interior_walls[k]] = OPEN

    # Pick start/goal at least half the maze apart (Manhattan distance).
    min_dist = (h + w) // 2
    while True:
        start = (int(rng.integers(h)), int(rng.integers(w)))
        goal = (int(rng.integers(h)), int(rng.integers(w)))
        if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) >= min_dist:
            break
    return Maze(grid=grid, start=start, goal=goal)


def bfs_shortest_path(
    maze: Maze,
    start: Cell | None = None,
    goal: Cell | None = None,
    allowed: set[Cell] | None = None,
) -> list[Cell] | None:
    """Shortest path by breadth-first search.

    ``allowed`` restricts the search to a subset of cells (used by the agent
    to shorten its own path using only the cells it has already explored).
    """
    start = maze.start if start is None else start
    goal = maze.goal if goal is None else goal
    parent: dict[Cell, Cell | None] = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            path = []
            node: Cell | None = cur
            while node is not None:
                path.append(node)
                node = parent[node]
            return path[::-1]
        for _, nxt in maze.neighbors(cur):
            if nxt in parent or (allowed is not None and nxt not in allowed):
                continue
            parent[nxt] = cur
            queue.append(nxt)
    return None
