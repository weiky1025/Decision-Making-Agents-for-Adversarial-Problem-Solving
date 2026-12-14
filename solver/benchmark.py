"""算法对比基准（L2 维护）。

在同一批用例、同一组随机种子下比较各算法的解质量与耗时。

用法：
    python solver/benchmark.py --input data/baseline --seeds 2 --time-budget 5
    python solver/benchmark.py --input data/sample --algorithms ls,ga --seeds 3
    python solver/benchmark.py --input data/baseline --json out/bench.json --md experiments/benchmark.md

指标：
    value   期望毁伤价值（与 P1/P2 同口径）
    ratio   value / sum(V)，越接近 1 越好
    time    单次求解耗时（秒）
每个 (用例, 算法) 跑 seeds 次，报告均值/标准差/最优。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.score import expected_damage, load_scene
from solver.solver import SolveParams, greedy, solve

ALGOS = ["greedy", "ls", "ga", "pso", "aco"]
try:
    from agent.fallback import solve_fast
    ALGOS.append("fast")
except Exception:
    solve_fast = None


def run_algo(name, P, V, seed, budget):
    t0 = time.perf_counter()
    if name == "greedy":
        a = [j + 1 for j in greedy(P, V)]   # greedy 内部 0-based，评估口径统一 1-based
    elif name == "fast":
        a = solve_fast(P, V, SolveParams(seed=seed))
    else:
        params = SolveParams(seed=seed, extras={"algorithm": name, "time_budget_s": budget})
        a = solve(P, V, params)
    dt = time.perf_counter() - t0
    return expected_damage(a, P, V), dt


def main() -> int:
    ap = argparse.ArgumentParser(description="求解算法对比基准")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--algorithms", default=",".join(ALGOS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--time-budget", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--md", type=Path, default=None)
    args = ap.parse_args()

    algos = [a.strip() for a in args.algorithms.split(",") if a.strip()]
    cases = sorted(args.input.glob("*.json"))
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print(f"[错误] {args.input} 下没有 json", file=sys.stderr)
        return 2

    rows = []
    for case in cases:
        P, V = load_scene(case)
        total = sum(V) or 1.0
        for algo in algos:
            if algo == "fast" and solve_fast is None:
                continue
            vals, times = [], []
            for s in range(args.seeds):
                v, dt = run_algo(algo, P, V, s, args.time_budget)
                vals.append(v)
                times.append(dt)
            rows.append({
                "case": case.name, "algo": algo,
                "n": len(P), "m": len(V),
                "mean": statistics.mean(vals),
                "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
                "best": max(vals),
                "ratio": max(vals) / total,
                "time": statistics.mean(times),
            })
            print(f"[完成] {case.name:<24} {algo:<7} "
                  f"best={max(vals):9.2f} ratio={max(vals)/total:6.3f} "
                  f"time={statistics.mean(times):6.3f}s")

    header = f"{'case':<24}{'algo':<8}{'best':>10}{'ratio':>8}{'mean_s':>9}"
    print("\n" + header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['case']:<24}{r['algo']:<8}{r['best']:>10.2f}{r['ratio']:>8.3f}{r['time']:>9.3f}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "config": {"seeds": args.seeds, "time_budget": args.time_budget, "algorithms": algos},
            "rows": rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# 算法对比基准",
            f"",
            f"- 输入：`{args.input}`，用例数 {len(cases)}",
            f"- 种子数 {args.seeds}，单算法时间预算 {args.time_budget}s",
            f"- 算法：{', '.join(algos)}",
            f"",
            f"| 用例 | 算法 | 最优值 | 占总价值 | 平均耗时(s) |",
            f"|---|---|---:|---:|---:|",
        ]
        for r in rows:
            lines.append(f"| {r['case']} | {r['algo']} | {r['best']:.2f} | {r['ratio']:.3f} | {r['time']:.3f} |")
        args.md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
