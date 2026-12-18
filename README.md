# Maze solver with Recursive Self-Improvement (RSI)

A small Python project where a maze-solving agent **teaches itself**. It starts
as a random walker. Each generation it learns from its own solutions and
replaces itself with a better version. Only `numpy` and `scikit-learn` are used.

The agent is never shown a correct answer. BFS (the exact shortest path) is used
only to **measure** the agent, never to train it.

## The loop (`maze_rsi/rsi.py`)

```
            ┌──────────────────────────────────────────────────────────┐
            ▼                                                          │
  1. ACT      solve fresh mazes with the current policy                │
  2. REFLECT  shorten own solution using only cells it explored        │
  3. LEARN    fit a new scikit-learn classifier on its own data        │
  4. JUDGE    candidate vs incumbent on held-out mazes; keep the winner│
  5. GROW     if it's good enough, give it bigger mazes ───────────────┘
```

* **Policy**: a `HistGradientBoostingClassifier` that scores each possible move
  with P(this move lies on a good path).
* **Search**: depth-first search that always tries the highest-scoring move and
  backtracks at dead ends, like a person walking the maze. A better policy wastes
  fewer steps.
* **Self-refinement** (`solver.self_refine`): after solving, the agent runs BFS
  over the part of the maze it has already *seen* to find a shorter route. This
  makes its training labels better than the behaviour that produced them. That
  gap is what drives each round of improvement (the same idea as expert
  iteration or AlphaZero-style "search, then distil").
* **Features** (`features.py`): a 7x7 patch of walls around the next cell, plus
  the goal direction. Both are rotated so the move always points "up". A rule
  learned for one direction therefore works for all four.
* **Gate**: a new model replaces the old one only if it is measurably better.
  This stops the agent from getting worse.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python main.py            # full run, ~20 s
python main.py --quick    # smoke run, ~10 s
pytest -q                 # 9 tests
```

The output goes to `artifacts/history.json` (metrics for each generation) and
`artifacts/policy.joblib` (the final model).

## Results (seed 0)

`eff` is cells visited divided by the optimal path length (1.00 is perfect).
`succ` is the share of mazes solved while visiting at most 2x the optimal number
of cells.

```
gen  1 | size  6x6  | incumbent eff 1.81 succ 67% | candidate eff 1.53 succ 83% | ACCEPT -> promote
gen  2 | size  9x9  | incumbent eff 1.54 succ 90% | candidate eff 1.35 succ 93% | ACCEPT -> promote
gen  3 | size 12x12 | incumbent eff 1.90 succ 63% | candidate eff 1.75 succ 70% | ACCEPT -> promote
gen  4 | size 15x15 | incumbent eff 2.08 succ 60% | candidate eff 2.15 succ 63% | reject
gen  5 | size 15x15 | incumbent eff 2.32 succ 67% | candidate eff 2.11 succ 63% | reject
gen  6 | size 15x15 | incumbent eff 1.98 succ 70% | candidate eff 1.65 succ 80% | ACCEPT -> promote
gen  7 | size 18x18 | incumbent eff 2.19 succ 67% | candidate eff 2.19 succ 60% | reject
gen  8 | size 18x18 | incumbent eff 1.83 succ 77% | candidate eff 1.85 succ 73% | reject
```

Benchmark on unseen mazes (50 per size). The 20x20 and 30x30 mazes are bigger
than anything the agent trained on:

| size  | random (gen 0)  | Manhattan heuristic | RSI final       |
|-------|-----------------|---------------------|-----------------|
| 10x10 | eff 2.66 / 34%  | eff 1.95 / 64%      | **eff 1.56 / 80%** |
| 20x20 | eff 4.85 / 10%  | eff 2.72 / 40%      | **eff 2.27 / 58%** |
| 30x30 | eff 7.23 / 4%   | eff 3.47 / 40%      | **eff 3.02 / 46%** |

The agent starts out random, and by the end it beats the hand-written
"move toward the goal" heuristic. It has learned two things: head toward the
goal, and avoid dead ends it can see nearby.

## Layout

```
maze_rsi/
  maze.py      maze generation (recursive backtracker + loops), BFS
  features.py  egocentric (rotation-invariant) move features
  solver.py    Random / Manhattan / Learned policies, guided DFS, self_refine
  rsi.py       the self-improvement loop, evaluation
  render.py    ASCII rendering
main.py        train + benchmark + side-by-side picture
tests/         pytest suite
```

## Ideas to extend

* Replace the classifier with `MLPClassifier`, or add search-state features
  (for example, visited neighbours).
* Use the learned score as an A* heuristic instead of in DFS.
* Make the gate stricter with more validation mazes or a significance test.
