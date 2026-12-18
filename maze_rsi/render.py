"""ASCII rendering of a maze, the cells an agent explored, and its path."""
from __future__ import annotations

from .maze import WALL, Maze


def render(maze: Maze, path=None, explored=None) -> str:
    path = set(path or [])
    explored = set(explored or [])
    lines = []
    for i in range(maze.grid.shape[0]):
        row = []
        for j in range(maze.grid.shape[1]):
            cell = ((i - 1) // 2, (j - 1) // 2) if i % 2 and j % 2 else None
            if maze.grid[i, j] == WALL:
                ch = "██"
            elif cell == maze.start:
                ch = "S "
            elif cell == maze.goal:
                ch = "G "
            elif cell in path:
                ch = "• "
            elif cell in explored:
                ch = "· "
            elif cell is None and _between(i, j, path):
                ch = "• "
            else:
                ch = "  "
            row.append(ch)
        lines.append("".join(row))
    return "\n".join(lines)


def _between(i: int, j: int, path: set) -> bool:
    """Is the opening at grid (i, j) between two consecutive-looking path cells?"""
    if i % 2 == 0:  # vertical opening between (i/2-1, ·) and (i/2, ·)
        a, b = (i // 2 - 1, (j - 1) // 2), (i // 2, (j - 1) // 2)
    else:  # horizontal opening
        a, b = ((i - 1) // 2, j // 2 - 1), ((i - 1) // 2, j // 2)
    return a in path and b in path
