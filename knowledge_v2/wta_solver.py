#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B05 WTA 基线求解器（官方 P/v 口径）
==================================

官方口径：
- P: n×m，行 = 红方武器，列 = 蓝方目标
- v: 长度 m，目标价值
- 每件武器只能分配一个目标；多个武器可以打同一个目标
- 输出: {"results": [j1, ..., jn]}，长度 n，目标编号 1-based

算法：
1. 多起点贪心：按随机武器顺序，每次选择边际增益最大的目标；
2. 1-swap 局部搜索：O(1) 增量评估，交换某件武器的目标；
3. anytime：在时间预算内保留 best-so-far。

这是任务 2 的基线 /norethink 求解器；反思模块可以在此基础上
调整目标优先级、武器偏好或 warm start，但最终仍由本求解器执行
并用目标函数 E 验证。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

Matrix = list[list[float]]
Vector = list[float]


def validate_input(P: Matrix, v: Vector) -> tuple[int, int]:
    n, m = len(P), len(v)
    if n == 0 or m == 0:
        raise ValueError("P/v 不能为空")
    for i, row in enumerate(P):
        if len(row) != m:
            raise ValueError(f"P 第 {i} 行长度 {len(row)} != m {m}")
        for p in row:
            if not (0.0 <= float(p) <= 1.0):
                raise ValueError(f"P[{i}] 存在越界概率: {p!r}")
    for x in v:
        if float(x) <= 0:
            raise ValueError(f"v 存在非正值: {x!r}")
    return n, m


def greedy(
    P: Matrix,
    v: Vector,
    order: list[int],
) -> tuple[float, list[int], list[float]]:
    """一器一目标贪心；返回 (E, assignment 0-based, survival)。"""
    m = len(v)
    survival = [1.0] * m
    assignment = [0] * len(P)
    E = 0.0
    for i in order:
        row = P[i]
        best_gain = -1.0
        best_j = 0
        for j in range(m):
            gain = v[j] * row[j] * survival[j]
            if gain > best_gain:
                best_gain = gain
                best_j = j
        assignment[i] = best_j
        E += best_gain
        survival[best_j] *= 1.0 - row[best_j]
    return E, assignment, survival


def evaluate(P: Matrix, v: Vector, assignment: list[int]) -> float:
    m = len(v)
    survival = [1.0] * m
    for i, j in enumerate(assignment):
        survival[j] *= 1.0 - P[i][j]
    return sum(v[j] * (1.0 - survival[j]) for j in range(m))


def local_search(
    P: Matrix,
    v: Vector,
    assignment: list[int],
    survival: list[float],
    E: float,
    max_passes: int = 30,
) -> tuple[float, list[int], list[float]]:
    """1-swap 局部搜索，使用 O(1) 增量评估。"""
    n, m = len(P), len(v)
    a = assignment.copy()
    S = survival.copy()
    current = E

    for _ in range(max_passes):
        best_delta = 0.0
        best_move: tuple[int, int, float, float] | None = None

        for i in range(n):
            old = a[i]
            p_old = P[i][old]
            denom = 1.0 - p_old
            old_surv = S[old]
            if denom > 1e-15:
                old_excl = old_surv / denom
            else:
                # ★ p=1 退化（H4 修复）：必中武器使 denom=0，不能用 old_surv/denom。
                #   正确语义=「去掉本武器后、目标 old 的生存率」= 其余分配给 old 的武器 (1-p) 连乘。
                old_excl = 1.0
                for k in range(n):
                    if k != i and a[k] == old:
                        old_excl *= 1.0 - float(P[k][old])
            row = P[i]
            for j in range(m):
                if j == old:
                    continue
                new_surv = S[j]
                new_after = new_surv * (1.0 - row[j])
                delta = (
                    v[old] * (old_surv - old_excl)
                    + v[j] * (new_surv - new_after)
                )
                if delta > best_delta + 1e-12:
                    best_delta = delta
                    best_move = (i, j, old_excl, new_after)

        if best_move is None:
            break

        i, j, old_excl, new_after = best_move
        old = a[i]
        S[old] = old_excl
        S[j] = new_after
        a[i] = j
        current += best_delta

    return current, a, S


def solve(
    P: Matrix,
    v: Vector,
    time_budget: float = 2.0,
    restarts: int = 20,
    seed: int = 20261116,
    do_local_search: bool = True,
) -> tuple[float, list[int]]:
    """返回 (E, assignment 0-based)。"""
    n, _ = validate_input(P, v)
    rng = random.Random(seed)
    start = time.perf_counter()

    best_E = -1.0
    best_a: list[int] = []
    best_S: list[float] = []

    orders = [list(range(n))]
    for _ in range(restarts):
        order = list(range(n))
        rng.shuffle(order)
        orders.append(order)

    for order in orders:
        E, a, S = greedy(P, v, order)
        if E > best_E:
            best_E, best_a, best_S = E, a, S
        if time.perf_counter() - start > time_budget:
            break

    if do_local_search and time.perf_counter() - start < time_budget:
        best_E, best_a, best_S = local_search(P, v, best_a, best_S, best_E)

    return best_E, best_a


def solve_file(
    input_path: Path,
    output_path: Path,
    time_budget: float = 2.0,
    restarts: int = 20,
    seed: int = 20261116,
) -> dict[str, Any]:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    P = data["P"]
    v = data["v"]
    start = time.perf_counter()
    E, assignment = solve(
        P,
        v,
        time_budget=time_budget,
        restarts=restarts,
        seed=seed,
    )
    elapsed = time.perf_counter() - start
    results = [j + 1 for j in assignment]  # 1-based
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({"results": results}, f, ensure_ascii=False, separators=(",", ":"))
    total = sum(float(x) for x in v)
    return {
        "input": input_path.name,
        "n": len(P),
        "m": len(v),
        "E": round(E, 4),
        "total": round(total, 4),
        "E_over_total": round(E / total, 6) if total else 0.0,
        "time_s": round(elapsed, 4),
        "results_len": len(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="B05 WTA baseline solver")
    parser.add_argument("--input", required=True, help="输入 JSON 文件或目录")
    parser.add_argument("--output", required=True, help="输出 JSON 文件或目录")
    parser.add_argument("--time-budget", type=float, default=2.0, help="每例时间预算（秒）")
    parser.add_argument("--restarts", type=int, default=20, help="贪心随机重启次数")
    parser.add_argument("--seed", type=int, default=20261116, help="随机种子")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.is_dir():
        output_path.mkdir(parents=True, exist_ok=True)
        files = sorted(input_path.glob("*.json"))
    else:
        files = [input_path]

    for path in files:
        out = output_path / path.name if input_path.is_dir() else output_path
        stats = solve_file(
            path,
            out,
            time_budget=args.time_budget,
            restarts=args.restarts,
            seed=args.seed,
        )
        print(
            f"{stats['input']}: n={stats['n']} m={stats['m']} "
            f"E/Ptotal={stats['E_over_total']:.4f} time={stats['time_s']:.3f}s"
        )


if __name__ == "__main__":
    main()
