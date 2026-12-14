"""元启发式求解器（L2 维护）：GA / 离散 PSO / ACO。

三者都解同一个分配问题：a[i] in [0, m)，最大化 engine.expected_value。
统一通过 solve_meta(P, V, params, algo) 调用，也可由 solver.solve 的
extras["algorithm"] 分发。所有随机性由 params.seed 控制；
extras["time_budget_s"] 控制时间上限，extras["iterations"] 控制代数/迭代数。

说明：这里是"纯"元启发式，便于横向比较算法本身。若要在竞赛里冲分，
可以把它们的输出再喂给 solver._solve_ls 做局部搜索（混合算法），
基准脚本里默认算法 ls 就是这种强基线。
"""
from __future__ import annotations

import random
import time

from solver.engine import expected_value
from solver.solver import SolveParams, greedy


def _deadline(params):
    budget = (params.extras or {}).get("time_budget_s", 10.0)
    return time.perf_counter() + budget


def _rand_assign(rng, n, m):
    return [rng.randrange(m) for _ in range(n)]


# ---- 遗传算法 -----------------------------------------------------------
def solve_ga(P, V, params: SolveParams) -> list[int]:
    rng = random.Random(params.seed)
    n, m = len(P), len(V)
    ex = params.extras or {}
    pop_size = ex.get("population", 30)
    gens = ex.get("iterations", 150)
    mut = ex.get("mutation", max(1.0 / n, 0.005))
    deadline = _deadline(params)

    # 初始种群：少量贪心解 + 随机解，兼顾质量与多样性
    pop = []
    for k in range(pop_size):
        if k < 2:
            pop.append(greedy(P, V, seed=rng.randrange(10**6)))
        else:
            pop.append(_rand_assign(rng, n, m))
    fit = [expected_value(P, V, a) for a in pop]

    def tournament():
        idx = [rng.randrange(pop_size) for _ in range(3)]
        return pop[max(idx, key=lambda k: fit[k])]

    best_i = max(range(pop_size), key=lambda k: fit[k])
    best, best_f = list(pop[best_i]), fit[best_i]

    for _ in range(gens):
        if time.perf_counter() > deadline:
            break
        new = [list(best)]                      # 精英保留
        while len(new) < pop_size:
            p1, p2 = tournament(), tournament()
            child = [p1[i] if rng.random() < 0.5 else p2[i] for i in range(n)]
            for i in range(n):
                if rng.random() < mut:
                    child[i] = rng.randrange(m)
            new.append(child)
        pop = new
        fit = [expected_value(P, V, a) for a in pop]
        bi = max(range(pop_size), key=lambda k: fit[k])
        if fit[bi] > best_f:
            best, best_f = list(pop[bi]), fit[bi]
    return best


# ---- 离散粒子群 ---------------------------------------------------------
def solve_pso(P, V, params: SolveParams) -> list[int]:
    """速度用"该基因改变的概率"表示的离散 PSO。"""
    rng = random.Random(params.seed)
    n, m = len(P), len(V)
    ex = params.extras or {}
    swarm = ex.get("population", 24)
    iters = ex.get("iterations", 120)
    w, c1, c2 = 0.4, 0.3, 0.3
    vmin, vmax = 0.02, 0.5
    deadline = _deadline(params)

    xs, vs = [], []
    for k in range(swarm):
        xs.append(greedy(P, V, seed=rng.randrange(10**6)) if k < 2 else _rand_assign(rng, n, m))
        vs.append([rng.uniform(vmin, vmax) for _ in range(n)])
    pbest = [list(x) for x in xs]
    pbest_f = [expected_value(P, V, x) for x in xs]
    gi = max(range(swarm), key=lambda k: pbest_f[k])
    gbest, gbest_f = list(pbest[gi]), pbest_f[gi]

    for _ in range(iters):
        if time.perf_counter() > deadline:
            break
        for p in range(swarm):
            x = xs[p]
            for i in range(n):
                if rng.random() < vs[p][i]:
                    r = rng.random()
                    if r < c1 and pbest[p][i] != x[i]:
                        x[i] = pbest[p][i]
                    elif r < c1 + c2 and gbest[i] != x[i]:
                        x[i] = gbest[i]
                    else:
                        x[i] = rng.randrange(m)
            f = expected_value(P, V, x)
            if f > pbest_f[p]:
                pbest[p], pbest_f[p] = list(x), f
            if f > gbest_f:
                gbest, gbest_f = list(x), f
            for i in range(n):
                v = (w * vs[p][i]
                     + c1 * rng.random() * (pbest[p][i] != x[i])
                     + c2 * rng.random() * (gbest[i] != x[i]))
                vs[p][i] = min(vmax, max(vmin, v))
    return gbest


# ---- 蚁群 ---------------------------------------------------------------
def solve_aco(P, V, params: SolveParams) -> list[int]:
    """构造式蚁群：信息素 tau[i][j] + 动态边际收益启发式。"""
    rng = random.Random(params.seed)
    n, m = len(P), len(V)
    ex = params.extras or {}
    ants = ex.get("ants", 10)
    iters = ex.get("iterations", 80)
    beta = ex.get("beta", 2.0)
    rho = ex.get("evaporation", 0.1)
    q0 = ex.get("q0", 0.9)                 # 概率 q0 走贪心 exploitation
    total = sum(V) or 1.0
    tau_min, tau_max = 0.01, 10.0
    deadline = _deadline(params)

    tau = [[1.0] * m for _ in range(n)]
    gbest, gbest_f = None, -1.0

    for _ in range(iters):
        if time.perf_counter() > deadline:
            break
        iter_best, iter_f = None, -1.0
        for _ant in range(ants):
            q = [1.0] * m
            a = [0] * n
            order = list(range(n))
            rng.shuffle(order)
            for i in order:
                row, trow = P[i], tau[i]
                weights = [0.0] * m
                best_j, best_w = 0, -1.0
                for j in range(m):
                    h = V[j] * q[j] * row[j]
                    w = trow[j] * (h ** beta)
                    weights[j] = w
                    if w > best_w:
                        best_w, best_j = w, j
                if rng.random() < q0:
                    j = best_j
                else:
                    s = sum(weights)
                    if s <= 0:
                        j = best_j
                    else:
                        r = rng.random() * s
                        acc = 0.0
                        j = best_j
                        for jj in range(m):
                            acc += weights[jj]
                            if acc >= r:
                                j = jj
                                break
                a[i] = j
                q[j] *= 1.0 - row[j]
            f = expected_value(P, V, a)
            if f > iter_f:
                iter_best, iter_f = a, f
            if f > gbest_f:
                gbest, gbest_f = list(a), f

        # 蒸发 + 迭代最优/全局最优沉积（精英蚁群）
        for i in range(n):
            trow = tau[i]
            for j in range(m):
                trow[j] *= 1.0 - rho
        for i, j in enumerate(iter_best):
            tau[i][j] += iter_f / total
        for i, j in enumerate(gbest):
            tau[i][j] += gbest_f / total
        for i in range(n):
            trow = tau[i]
            for j in range(m):
                trow[j] = min(tau_max, max(tau_min, trow[j]))
    return gbest if gbest is not None else greedy(P, V)


def solve_meta(P, V, params: SolveParams, algo: str) -> list[int]:
    if algo == "ga":
        return solve_ga(P, V, params)
    if algo == "pso":
        return solve_pso(P, V, params)
    if algo == "aco":
        return solve_aco(P, V, params)
    raise ValueError(f"未知算法: {algo}")
