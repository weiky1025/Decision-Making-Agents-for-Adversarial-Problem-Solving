"""WTA 求解器（L2 维护）。

接口约定（勿随意改动，agent 依赖它）：
    solve(P, V, params=None) -> list[int]
    返回长度 n 的列表，元素为目标编号（1-based，1..m），与 eval.score/官方提交格式一致。

默认算法：增量贪心构造 + move/swap 局部搜索 + 多次重启。
全部评估走 engine.Tracker 的 O(1) 增量，500x200 规模可在秒级完成。

可选算法（params.extras["algorithm"]）：
    "ls"  默认，贪心 + 局部搜索
    "ga"  遗传算法
    "pso" 离散粒子群
    "aco" 蚁群
见 solver/metaheuristics.py。

可选时间预算（params.extras["time_budget_s"]，秒）：
    超时即返回当前最优，保证不会卡死集成层。

内部构造/局部搜索/元启发式均用 0-based 下标，仅在 solve() 出口统一 +1。
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from solver.engine import Tracker


@dataclass
class SolveParams:
    seed: int = 0
    local_search_rounds: int = 2
    extra_restarts: int = 0
    extras: dict = field(default_factory=dict)


def greedy(P, V, seed=None) -> list[int]:
    """增量贪心构造：逐件武器选当前边际收益最大的目标。O(n*m)。

    返回 0-based 下标（内部构造/元启发式复用）；对外提交口径见 solve()（1-based）。
    """
    n, m = len(P), len(V)
    t = Tracker(P, V)
    order = list(range(n))
    if seed is not None:
        random.Random(seed).shuffle(order)
    for i in order:
        row = P[i]
        best_j, best_g = 0, -1.0
        for j in range(m):
            g = V[j] * t.q(j) * row[j]
            if g > best_g:
                best_g, best_j = g, j
        t.add(i, best_j)
    return t.a


def _move_pass(t: Tracker, rounds: int, deadline) -> None:
    """单武器移动局部搜索：只接受严格改进。一轮 O(n*m)。"""
    n, m = t.n, t.m
    for _ in range(rounds):
        t.rebuild()
        improved = False
        for i in range(n):
            cur = t.a[i]
            t.remove(i)
            best_j, best_g = cur, t.gain(i, cur)
            for j in range(m):
                if j == cur:
                    continue
                g = t.gain(i, j)
                if g > best_g + 1e-12:
                    best_g, best_j = g, j
            t.add(i, best_j)
            if best_j != cur:
                improved = True
            if deadline and time.perf_counter() > deadline:
                return
        if not improved:
            break


def _swap_pass(t: Tracker, rounds: int, deadline) -> None:
    """成对交换局部搜索：能跳出 move 到不了的位置。一轮 O(n^2)。"""
    n = t.n
    for _ in range(rounds):
        t.rebuild()
        improved = False
        for i in range(n):
            for k in range(i + 1, n):
                if t.a[i] == t.a[k]:
                    continue
                before = t.val
                t.swap(i, k)
                if t.val > before + 1e-12:
                    improved = True
                else:
                    t.swap(i, k)   # 撤销
                if deadline and time.perf_counter() > deadline:
                    return
        if not improved:
            break


def _solve_ls(P, V, params: SolveParams) -> list[int]:
    ex = params.extras or {}
    budget = ex.get("time_budget_s")
    deadline = time.perf_counter() + budget if budget else None
    operator = ex.get("operator", "swap")

    best, best_val = None, -1.0
    initial = ex.get("initial_assignment")
    for r in range(1 + params.extra_restarts):
        a = None
        if r == 0 and initial:
            try:
                cand = [int(j) - 1 for j in initial]
                if len(cand) == len(P) and all(0 <= j < len(V) for j in cand):
                    a = cand
            except (TypeError, ValueError):
                a = None
        if a is None:
            a = greedy(P, V, seed=None if r == 0 else params.seed + r)
        t = Tracker(P, V, a)
        _move_pass(t, params.local_search_rounds, deadline)
        if operator == "swap":
            _swap_pass(t, max(1, params.local_search_rounds // 2), deadline)
        if t.val > best_val:
            best_val, best = t.val, list(t.a)
        if deadline and time.perf_counter() > deadline:
            break
    return best if best is not None else [0] * len(P)


def solve(P: list[list[float]], V: list[float], params: SolveParams | None = None) -> list[int]:
    """求解入口。默认贪心 + 局部搜索；extras["algorithm"] 可切换元启发式。

    返回 1-based 目标编号（1..m），与 eval.score / 官方提交格式一致。
    """
    params = params or SolveParams()
    if not P or not V:
        return [1] * len(P)
    algo = (params.extras or {}).get("algorithm", "ls")
    if algo in ("ga", "pso", "aco"):
        from solver import metaheuristics
        best = metaheuristics.solve_meta(P, V, params, algo)
    else:
        best = _solve_ls(P, V, params)
    # 对外统一 1-based（与 eval.score / 官方提交格式一致）；内部仍用 0-based 下标。
    return [int(j) + 1 for j in best]
