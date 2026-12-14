"""互补性选择器（devtool 新增 · 论文 §5.1 的落地版）。

问题背景（2026-12 审计）：现有 op1/op2/op3 三个算子都是"单武器 move"的同质实现，
串行套用 = 套一个（实测增益完全相同）。论文 LACE 的 Stage Two 用"互补性选择"解决
这个问题——不是"谁强留谁"，而是"谁能让 best-of-set 提升最大就留谁"。

本模块实现论文 §5.1 消融里的 **Greedy forward selection**（贪心前向）弱化版：
    1. 每个候选算子在官方用例上、以真实求解器 P1（ls）为基线，逐用例求增量 Δ；
    2. 贪心挑选：每轮选"使当前 best-of-set 合计增量提升最大"的算子，直到无正增益；
    3. 输出 portfolio.json（入选清单 + 逐算子增量 + best-of-set 提升曲线）。

与现有串行链（apply_ops 逐个套、只接受改进）的差异：
    串行链会把同质算子的效果吃光（第二个套上去零增益）；best-of-set 是"每个算子
    独立从 P1 出发、每个用例取各算子的最优"——能真实测出"这个算子单独贡献多少、
    和已选的重复不重复"。互补与否，用数据说话。

用法：
    python -m devtool.select --candidates devtool/candidates --cases 10
    （不指定 --candidates 时，用 devtool/candidates 全部 *.py + 现有 ops 作对照）
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.score import expected_damage

DEVTOOL_DIR = Path(__file__).resolve().parent
DB_DIR = Path(__file__).resolve().parents[1] / "data" / "database"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_apply(path: Path):
    spec = importlib.util.spec_from_file_location(f"sel_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "apply"):
        raise ValueError(f"{path.name} 缺 apply")
    return mod.apply


def _baseline_solve(P, V):
    from agent.main import solve_baseline  # noqa: E402
    return solve_baseline(P, V, time.time() + 8.0, algo="ls")


def _load_cases(limit: int) -> list[tuple[str, list, list]]:
    out = []
    for case in sorted(DB_DIR.glob("*.json"))[:limit]:
        d = json.loads(case.read_text(encoding="utf-8"))
        P = d.get("P") or d.get("p"); V = d.get("v") or d.get("V")
        if P is not None and V is not None:
            out.append((case.stem, [[float(x) for x in r] for r in P],
                        [float(x) for x in V]))
    return out


def evaluate_deltas(apply_fn, cases, time_budget=6.0):
    """对候选算子在每个用例上求"相对真实 P1 的增量"。异常/超时 → 该用例 None。"""
    deltas = []
    for name, P, V in cases:
        try:
            base = _baseline_solve(P, V)   # 1-based（与提交链路同口径）
            e0 = expected_damage(base, P, V)
            # 契约口径转换（与 main.apply_ops 同款）：算子 0-based 读写
            cand0 = apply_fn(P, V, [int(x) - 1 for x in base])
            cand = [int(x) + 1 for x in cand0]
            e1 = expected_damage(cand, P, V)
            deltas.append(max(0.0, e1 - e0))  # 负增益按 0 计（保证 best-of-set 单调）
        except Exception:
            deltas.append(None)
    return deltas


def greedy_forward(cand_deltas: dict[str, list], max_pick: int = 5):
    """贪心前向选择：每轮选"使 best-of-set 合计增量提升最大"的候选，直到无正增益。"""
    picked: list[str] = []
    best_of_set = [0.0] * len(next(iter(cand_deltas.values())))
    remaining = set(cand_deltas)
    while remaining and len(picked) < max_pick:
        best_name, best_gain = None, 0.0
        for name in remaining:
            gain = sum(max(0.0, (cand_deltas[name][i] or 0.0) - best_of_set[i])
                       for i in range(len(best_of_set)))
            if gain > best_gain + 1e-12:
                best_name, best_gain = name, gain
        if best_name is None:
            break
        picked.append(best_name)
        for i in range(len(best_of_set)):
            v = cand_deltas[best_name][i] or 0.0
            if v > best_of_set[i]:
                best_of_set[i] = v
        remaining.discard(best_name)
    return picked, best_of_set


def main() -> int:
    ap = argparse.ArgumentParser(description="互补性选择：在真实 P1 基线上挑互补算子组合")
    ap.add_argument("--candidates", type=Path, default=None,
                    help="候选目录（默认 devtool/candidates；不存在则用现有 ops 做演示）")
    ap.add_argument("--cases", type=int, default=10, help="评估用例数（官方用例）")
    ap.add_argument("--max-pick", type=int, default=5)
    ap.add_argument("--out", type=Path, default=DEVTOOL_DIR / "portfolio.json")
    args = ap.parse_args()

    cases = _load_cases(args.cases)
    if not cases:
        print(f"[错误] {DB_DIR} 下无官方用例"); return 2

    cand_dir = args.candidates or (DEVTOOL_DIR / "candidates")
    files = sorted(cand_dir.glob("*.py")) if cand_dir.exists() else []
    if not files:  # 演示模式：用现有 ops
        files = sorted((DEVTOOL_DIR / "ops").glob("*.py"))
        print(f"[提示] 无 candidates，演示模式：用现有 {len(files)} 个 ops 作候选")

    cand_deltas: dict[str, list] = {}
    for f in files:
        try:
            fn = _load_apply(f)
        except Exception as e:
            print(f"[跳过] {f.name}: {e!r}")
            continue
        deltas = evaluate_deltas(fn, cases)
        cand_deltas[f.name] = deltas
        s = sum(d or 0.0 for d in deltas)
        print(f"  候选 {f.name:14} 相对 P1 合计增量 {s:+9.3f}  逐用例 {['%.2f'%(d or 0) for d in deltas]}")

    if not cand_deltas:
        print("[错误] 没有可评估的候选"); return 2

    picked, best_of_set = greedy_forward(cand_deltas, args.max_pick)
    print("\n===== 互补性选择结果（贪心前向）=====")
    for i, name in enumerate(picked, 1):
        solo = sum(cand_deltas[name][j] or 0.0 for j in range(len(cases)))
        print(f"  {i}. {name:14} 单独合计 {solo:+9.3f}")
    print(f"  best-of-set 合计增量: {sum(best_of_set):+9.3f}")
    if picked:
        solo_top = max(cand_deltas.values(), key=lambda d: sum(x or 0.0 for x in d))
        print(f"  （对照：单个最强算子 = {sum(solo_top):+9.3f}；"
              f"互补组合增益/最强单算 = {sum(best_of_set)/sum(solo_top):.2f}×）")
        dup = sum(cand_deltas[name][j] or 0.0 for name in picked for j in range(len(cases)))
        print(f"  （对照：入选算子'单独增益'之和 = {dup:+9.3f}，若 ≈ best-of-set 则说明高度重叠、靠互补补回）")

    out = {"picked": picked, "best_of_set_total": sum(best_of_set),
           "per_candidate_total": {n: sum(v or 0.0 for v in cand_deltas[n]) for n in cand_deltas},
           "case_names": [c[0] for c in cases]}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[写盘] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
