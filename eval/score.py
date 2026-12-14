"""本地评分闭环：复现赛题公式，用于版本间比较与提交前回归守卫。

用法：
    python eval/score.py --input data/sample --output out/ \
        [--pset-file psets.json] [--json report.json]

- --input  目录，含若干输入 json（scene<S>_<I>_<N>_<M>.json 或自定义名）
- --output 目录，含 norethink/ 与 rethink/ 两个子目录，文件名与输入一致
- --pset-file 可选，{用例名: Pset} 的 json；不给则用「本次最好解 × 0.9」作乐观代理

注意：Pset 由主办方按「有限时间内最优解值的 90%」设定，参赛方不知道真值。
本脚本在不提供 --pset-file 时的自评分必然偏乐观，只可用于横向比较，
不可用于预测榜单分数。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ALPHA = 0.3  # 基线质量惩罚系数【原文】
FULL_SCORE = 4.0  # 初赛单用例效果分上限【原文】


def load_scene(path: Path) -> tuple[list[list[float]], list[float]]:
    """读取一个场景输入，返回 (P, V)。

    P 形状 n×m：p[i][j] = 武器 i 对目标 j 的毁伤概率；
    V 长度 m：目标价值。
    输入 json 的具体字段名以主办方基线文件为准；这里做尽量宽松的兼容。
    """
    with open(path, encoding="utf-8") as f:
        data: Any = json.load(f)

    P = data.get("P") or data.get("damage_prob") or data.get("p")
    V = data.get("V") or data.get("value") or data.get("v")
    if P is None or V is None:
        raise ValueError(f"{path.name}: 找不到概率矩阵 P 或价值向量 V")

    P = [[float(x) for x in row] for row in P]
    V = [float(x) for x in V]

    n_w = data.get("W")
    m = len(V)
    if isinstance(n_w, list) and len(n_w) != len(P):
        raise ValueError(f"{path.name}: |W|={len(n_w)} 与 P 的行数 {len(P)} 不一致")
    if any(len(row) != m for row in P):
        raise ValueError(f"{path.name}: P 的列数必须等于 |V|={m}")
    return P, V


def load_assignment(path: Path, n: int, m: int) -> list[int]:
    """读取一个分配结果 {"results": [j...]}，并做格式校验（格式错 = 0 分）。

    目标编号按终版赛题示例统一为 1-based：合法范围 1..m。
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "results" not in data:
        raise ValueError(f"{path.name}: 缺少 results 字段")
    res = data["results"]
    if not isinstance(res, list):
        raise ValueError(f"{path.name}: results 必须是数组")
    if len(res) != n:
        raise ValueError(f"{path.name}: results 长度 {len(res)} != 装备数 {n}")
    for j in res:
        if not isinstance(j, int) or isinstance(j, bool):
            raise ValueError(f"{path.name}: 元素必须是整数，出现 {j!r}")
        if not (1 <= j <= m):
            raise ValueError(f"{path.name}: 目标编号 {j} 越界（合法范围 1..{m}）")
    return res


def expected_damage(assign: list[int], P: list[list[float]], V: list[float]) -> float:
    """P = Σ_j v_j [1 - Π_{i 分配给 j}(1 - p_ij)]

    assign 中的目标编号为 1-based；内部转换为 0-based 列下标计算。
    """
    m = len(V)
    survival = [1.0] * m
    for i, target in enumerate(assign):
        if not (1 <= int(target) <= m):
            raise ValueError(f"目标编号 {target} 越界（合法范围 1..{m}）")
        j = int(target) - 1
        survival[j] *= 1.0 - P[i][j]
    return sum(V[j] * (1.0 - survival[j]) for j in range(m))


def penalty_lambda(p1: float, pset: float) -> float:
    if pset <= 0:
        return 1.0
    if p1 >= pset:
        return 1.0
    return 1.0 - ALPHA * (pset - p1) / pset


def case_score(p1: float, p2: float, ptotal: float, pset: float) -> float:
    """初赛单用例效果分 = 4λP2/Ptotal"""
    if ptotal <= 0:
        return 0.0
    return FULL_SCORE * penalty_lambda(p1, pset) * p2 / ptotal


def main() -> int:
    ap = argparse.ArgumentParser(description="本地评分闭环（复现赛题公式）")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--pset-file", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    inputs = sorted(p for p in args.input.glob("*.json"))
    if not inputs:
        print(f"[错误] {args.input} 下没有 json 文件", file=sys.stderr)
        return 2

    psets: dict[str, float] = {}
    if args.pset_file:
        psets = json.loads(args.pset_file.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for inp in inputs:
        name = inp.name
        try:
            P, V = load_scene(inp)
            n, m = len(P), len(V)
            ptotal = sum(V)
            p1 = expected_damage(load_assignment(args.output / "norethink" / name, n, m), P, V)
            p2 = expected_damage(load_assignment(args.output / "rethink" / name, n, m), P, V)
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
            errors.append(str(e))
            rows.append({"case": name, "error": str(e), "score": 0.0})
            continue

        pset = psets.get(name, 0.9 * max(p1, p2))  # 无真值时用乐观代理
        rows.append(
            {
                "case": name,
                "n": n,
                "m": m,
                "P1": round(p1, 4),
                "P2": round(p2, 4),
                "Ptotal": round(ptotal, 4),
                "Pset": round(pset, 4),
                "lambda": round(penalty_lambda(p1, pset), 4),
                "score": round(case_score(p1, p2, ptotal, pset), 4),
                "gain": round((p2 - p1) / p1, 4) if p1 > 0 else None,
            }
        )

    header = f"{'case':<28}{'P1':>10}{'P2':>10}{'λ':>8}{'score':>8}{'ΔP2/P1':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        if "error" in r and "P1" not in r:
            print(f"{r['case']:<28}{'格式错误':>10}  {r['error']}")
        else:
            print(
                f"{r['case']:<28}{r['P1']:>10.4f}{r['P2']:>10.4f}"
                f"{r['lambda']:>8.3f}{r['score']:>8.4f}"
                f"{(r['gain'] if r['gain'] is not None else 0):>9.2%}"
            )
    total = sum(r.get("score", 0.0) for r in rows)
    print("-" * len(header))
    print(f"{'合计':<28}{'':>10}{'':>10}{'':>8}{total:>8.4f}   （满分 {FULL_SCORE * len(rows):.0f}）")
    if errors:
        print(f"\n[警告] {len(errors)} 个用例有格式错误，该用例记 0 分。", file=sys.stderr)

    if args.json:
        args.json.write_text(
            json.dumps({"rows": rows, "total": total}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
