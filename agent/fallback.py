"""快路径兜底求解器（L3 集成层用，临时地板）。

为什么要有它：正式求解器（solver/solver.py，L2 张浩维护）异常时，集成层必须有
"永远能在毫秒级给出合规解"的地板，否则 M1（端到端）无法验收。
★张浩的正式求解器就绪后，本文件保留作为降级路径，不删除。

★2026-12 v5 重构（去重复实现）：此前这里自带了一份贪心 + move/swap 局部搜索，
与 solver/solver.py 的 _solve_ls 完全同义（三处同义实现 = 改口径要改三处）。
现 solve_fast 改为薄委托 solver.solve()；本文件只保留 fast_greedy 极简贪心地板。
接口保持兼容：solve_fast(P, V, params) -> list[int]（1-based）。
"""
from __future__ import annotations

from solver.solver import SolveParams


def _fast_greedy_0based(P, V, seed: int | None = None) -> list[int]:
    """贪心构造（内部 0-based）：按（可打乱的）顺序给每件武器选边际收益最大的目标。

    这是"必出合规解"的最后地板，独立于 solver（不 import solver.solve，避免循环）。
    """
    import random
    n, m = len(P), len(V)
    assigned = [-1] * n
    prod = [1.0] * m
    order = list(range(n))
    if seed is not None:
        random.Random(seed).shuffle(order)
    for i in order:
        row = P[i]
        best_j, best_g = 0, -1.0
        for j in range(m):
            g = V[j] * prod[j] * row[j]
            if g > best_g:
                best_g, best_j = g, j
        assigned[i] = best_j
        prod[best_j] *= 1.0 - row[best_j]
    return assigned


def fast_greedy(P, V, seed: int | None = None) -> list[int]:
    """贪心构造，返回 1-based 目标编号（与最终提交口径一致）。"""
    return [int(j) + 1 for j in _fast_greedy_0based(P, V, seed)]


def solve_fast(P, V, params: SolveParams | None = None) -> list[int]:
    """贪心 + 重启 + move/swap 局部搜索（1-based）。

    ★ v5 起薄委托 solver.solve()：两者语义一致（同 seed 规则、operator 默认 swap、
    同 local_search_rounds/extra_restarts），消除重复实现。任何异常回退 fast_greedy。
    """
    try:
        from solver.solver import solve  # 延迟导入，避免循环依赖
        return solve(P, V, params)
    except Exception:  # noqa: BLE001  solver 异常时回到贪心地板
        return fast_greedy(P, V)
