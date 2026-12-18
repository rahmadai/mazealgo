import numpy as np
import pytest

from maze_rsi import (
    ManhattanPolicy,
    RandomPolicy,
    RSIConfig,
    SelfImprovingSolver,
    bfs_shortest_path,
    generate_maze,
    solve,
)
from maze_rsi.features import N_FEATURES, _rotate_vec, maze_features
from maze_rsi.rsi import experience_from_solution
from maze_rsi.solver import guided_dfs, self_refine


@pytest.fixture
def maze():
    return generate_maze(8, 8, np.random.default_rng(42))


def _is_valid_path(maze, path):
    if path[0] != maze.start or path[-1] != maze.goal:
        return False
    return all(b in dict(maze.neighbors(a)).values() for a, b in zip(path, path[1:]))


def test_maze_is_fully_connected(maze):
    for r in range(maze.h):
        for c in range(maze.w):
            assert bfs_shortest_path(maze, goal=(r, c)) is not None


def test_bfs_path_is_valid(maze):
    assert _is_valid_path(maze, bfs_shortest_path(maze))


@pytest.mark.parametrize("policy", [RandomPolicy(0), ManhattanPolicy(0)])
def test_guided_dfs_finds_valid_path(maze, policy):
    res = solve(maze, policy)
    assert res.solved and _is_valid_path(maze, res.path)
    assert len(res.path) >= len(bfs_shortest_path(maze))


def test_budget_is_respected(maze):
    res = solve(maze, RandomPolicy(0), budget=3)
    assert not res.solved and res.expansions <= 3


def test_self_refine_never_worse(maze):
    res = solve(maze, RandomPolicy(0))
    refined = self_refine(maze, res)
    assert _is_valid_path(maze, refined)
    assert len(refined) <= len(res.path)
    assert set(refined) <= res.explored  # uses only what the agent saw


def test_rotation_matches_numpy():
    # Mark a displacement in a grid, rotate with numpy, check _rotate_vec agrees.
    for k in range(4):
        g = np.zeros((7, 7))
        g[3 - 2, 3 + 1] = 1  # dr=-2, dc=+1 from centre
        r, c = np.argwhere(np.rot90(g, k))[0]
        assert _rotate_vec(-2, 1, k) == (r - 3, c - 3)


def test_features_shape_and_labels(maze):
    X, index = maze_features(maze)
    assert X.shape == (len(index), N_FEATURES)
    Xp, y = experience_from_solution(maze, bfs_shortest_path(maze))
    assert len(Xp) == len(y) and y.sum() == len(bfs_shortest_path(maze)) - 1


def test_rsi_loop_improves_over_random():
    cfg = RSIConfig(generations=2, mazes_per_gen=15, val_mazes=10, seed=0)
    agent = SelfImprovingSolver(cfg, verbose=False)
    history = agent.run()
    assert len(history) == 2
    assert any(h["accepted"] for h in history)
    assert agent.policy.name != "random"
