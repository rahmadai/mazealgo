"""Turn (cell, action) pairs into feature vectors for the learned policy.

Features are *egocentric*: the local wall patch and goal vector are rotated so
that the candidate move always points "up". A rule learned for one direction
("don't walk into a visible dead end", "head toward the goal") therefore
transfers to all four directions, which makes learning far more data-efficient.
"""
from __future__ import annotations

import numpy as np

from .maze import ACTIONS, WALL, Cell, Maze

PATCH_RADIUS = 3  # 7x7 grid squares around the candidate next cell
N_FEATURES = (2 * PATCH_RADIUS + 1) ** 2 + 8


def _rotate_vec(dr: float, dc: float, k: int) -> tuple[float, float]:
    """Rotate a (row, col) displacement the same way ``np.rot90(_, k)`` does."""
    for _ in range(k):
        dr, dc = -dc, dr
    return dr, dc


def maze_features(maze: Maze) -> tuple[np.ndarray, list[tuple[Cell, int]]]:
    """Feature matrix for every legal (cell, action) pair in the maze.

    Features depend only on the maze and goal (not on the search state), so
    they are computed once per maze and scored in a single batched predict.
    """
    R = PATCH_RADIUS
    padded = np.pad(maze.grid, R, constant_values=WALL)
    gr, gc = maze.goal
    scale = float(maze.h + maze.w)

    rows: list[np.ndarray] = []
    index: list[tuple[Cell, int]] = []
    for r in range(maze.h):
        for c in range(maze.w):
            cur_dist = abs(r - gr) + abs(c - gc)
            for a, (dr, dc) in enumerate(ACTIONS):
                if not maze.can_move((r, c), a):
                    continue
                nr, nc = r + dr, c + dc
                py, px = 2 * nr + 1, 2 * nc + 1  # next cell in grid coords
                patch = padded[py : py + 2 * R + 1, px : px + 2 * R + 1]
                patch = np.rot90(patch, k=a)  # make the move point "up"

                g_dr, g_dc = _rotate_vec(gr - nr, gc - nc, a)
                next_dist = abs(nr - gr) + abs(nc - gc)
                extra = np.array(
                    [
                        g_dr / scale,                    # goal offset (ego frame)
                        g_dc / scale,
                        np.sign(g_dr),
                        np.sign(g_dc),
                        next_dist - cur_dist,            # -1 closer, +1 further
                        next_dist / scale,
                        maze.degree((nr, nc)),           # 1 => dead end
                        float((nr, nc) == maze.goal),
                    ],
                    dtype=np.float32,
                )
                rows.append(np.concatenate([patch.ravel().astype(np.float32), extra]))
                index.append(((r, c), a))
    return np.vstack(rows), index
