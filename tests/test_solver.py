import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.score import expected_damage
from solver.engine import Tracker, expected_value
from solver.solver import SolveParams, greedy, solve


def _rand_case(rng, n, m, allow_one=False):
    P = [[round(rng.uniform(0.05, 0.9), 4) for _ in range(m)] for _ in range(n)]
    if allow_one:
        P[0][0] = 1.0
    V = [round(rng.uniform(1, 10), 2) for _ in range(m)]
    return P, V


def test_tracker_matches_full_recompute():
    rng = random.Random(1)
    P, V = _rand_case(rng, 12, 5, allow_one=True)
    a = [rng.randrange(5) for _ in range(12)]
    t = Tracker(P, V, a)
    assert abs(t.val - expected_value(P, V, a)) < 1e-9
    for _ in range(60):
        i = rng.randrange(12)
        if rng.random() < 0.5:
            t.move(i, rng.randrange(5))
        else:
            t.swap(i, rng.randrange(12))
        assert abs(t.val - expected_value(P, V, t.a)) < 1e-6
    t.rebuild()
    assert abs(t.val - expected_value(P, V, t.a)) < 1e-9


def test_solve_reaches_optimal_toy():
    P = [[0.8, 0.5], [0.9, 0.2]]
    V = [10.0, 10.0]
    assert expected_damage(solve(P, V), P, V) >= 14.0 - 1e-9


def test_solve_not_worse_than_greedy():
    rng = random.Random(2)
    P, V = _rand_case(rng, 30, 10)
    g = expected_damage([j + 1 for j in greedy(P, V)], P, V)
    assert expected_damage(solve(P, V), P, V) >= g - 1e-9


def test_initial_assignment_is_used():
    P = [[0.8, 0.5], [0.9, 0.2]]
    V = [10.0, 10.0]
    params = SolveParams(
        local_search_rounds=2,
        extras={"initial_assignment": [2, 1]},  # 1-based, optimal
    )
    a = solve(P, V, params)
    assert len(a) == 2 and all(1 <= j <= 2 for j in a)
    assert expected_damage(a, P, V) >= 14.0 - 1e-9

    bad = SolveParams(extras={"initial_assignment": [0, 3]})
    b = solve(P, V, bad)
    assert len(b) == 2 and all(1 <= j <= 2 for j in b)


def test_solve_large_scale_fast():
    rng = random.Random(0)
    P, V = _rand_case(rng, 500, 200)
    t0 = time.perf_counter()
    a = solve(P, V)
    dt = time.perf_counter() - t0
    assert len(a) == 500 and all(1 <= j <= 200 for j in a)
    assert dt < 15, f"500x200 默认求解应远快于 15s，实际 {dt:.1f}s"
    assert expected_damage(a, P, V) / sum(V) > 0.9


def test_metaheuristics_valid_and_deterministic():
    rng = random.Random(3)
    P, V = _rand_case(rng, 25, 8)
    for algo in ("ga", "pso", "aco"):
        params = SolveParams(seed=7, extras={"algorithm": algo, "iterations": 6, "time_budget_s": 60})
        a = solve(P, V, params)
        b = solve(P, V, params)
        assert a == b, f"{algo} 同种子应可复现"
        assert len(a) == 25 and all(1 <= j <= 8 for j in a)
        assert expected_damage(a, P, V) > 0
