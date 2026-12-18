"""Train the self-improving maze solver, then benchmark it.

    python main.py                 # full run (~1 minute)
    python main.py --quick         # smoke run (~10 seconds)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from maze_rsi import (
    ManhattanPolicy,
    RandomPolicy,
    RSIConfig,
    SelfImprovingSolver,
    evaluate,
    generate_maze,
    solve,
)
from maze_rsi.render import render


def benchmark(policies, sizes, n_mazes, seed, factor):
    print("\nBenchmark on unseen mazes (eff: cells visited / optimal length, lower is better)")
    header = f"{'size':>6} | " + " | ".join(f"{p.name:^30}" for p in policies)
    print(header)
    print("-" * len(header))
    results = {}
    for size in sizes:
        rng = np.random.default_rng(seed + size)
        mazes = [generate_maze(size, size, rng) for _ in range(n_mazes)]
        cells = []
        for p in policies:
            m = evaluate(p, mazes, factor)
            results.setdefault(p.name, {})[size] = m
            cells.append(
                f"eff {m['cells_visited_per_optimal']:5.2f}  succ {m['success_rate']:4.0%}  "
                f"len {m['path_len_vs_optimal']:.2f}"
            )
        print(f"{f'{size}x{size}':>6} | " + " | ".join(f"{c:^30}" for c in cells))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--generations", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="tiny run for a smoke test")
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    args = ap.parse_args()

    cfg = RSIConfig(generations=args.generations, seed=args.seed)
    if args.quick:
        cfg.generations, cfg.mazes_per_gen, cfg.val_mazes, cfg.max_size = 3, 15, 10, 12

    agent = SelfImprovingSolver(cfg)
    history = agent.run()

    policies = [RandomPolicy(seed=1), ManhattanPolicy(seed=1), agent.policy]
    agent.policy.name = "rsi (final)" if agent.policy.name != "random" else "random"
    sizes = (10, 20) if args.quick else (10, 20, 30)
    results = benchmark(policies, sizes, 20 if args.quick else 50, 1234, cfg.tight_budget_factor)

    # Side-by-side picture: generation 0 vs the final self-improved agent.
    maze = generate_maze(12, 12, np.random.default_rng(7))
    for p in (RandomPolicy(seed=3), agent.policy):
        res = solve(maze, p)
        print(f"\n[{p.name}] visited {res.expansions} cells, path length {len(res.path)}"
              "   (• path, · explored but abandoned)")
        print(render(maze, res.path, res.explored))

    args.out.mkdir(exist_ok=True)
    (args.out / "history.json").write_text(json.dumps({"history": history, "benchmark": results}, indent=2))
    if hasattr(agent.policy, "model"):
        joblib.dump(agent.policy.model, args.out / "policy.joblib")
    print(f"\nSaved training history and model to {args.out}/")


if __name__ == "__main__":
    main()
