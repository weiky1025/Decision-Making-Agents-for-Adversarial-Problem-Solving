"""验收闸门（⑤）：候选算子必须在官方用例上、以【真实求解器 P1】为基线实测通过，才准入算子库。

四条验收（对应论文 §4.3 "execution-grounded validation"，并修正基线错位）：
    1. 语法与接口：可导入、apply(P,V,assigned) 签名正确；
    2. 格式合规：返回长度 n、元素为合法目标下标；
    3. 不劣于基线：在官方用例上，apply 后 P 值 ≥ 基线解（真实 ls P1，不再是纯贪心）；
    4. 有正增益：至少一个用例严格更优（>1e-9）——挡住"零增益的同质算子"（如第三个单武器 move）。

2026-12 修订背景（审计发现）：
    旧版基线用 fast_greedy（871 级），而真实 P1 已是 ls 求解器（941 级）。
    "追平贪心"的算子会轻松过验，但放进真实链路几乎无增量（实测 +0.14%），
    且三个同质 move 算子全被收录——闸门形同虚设。现改为"打赢真实 P1 才算数"。
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.score import expected_damage

DEVTOOL_DIR = Path(__file__).resolve().parent
# 官方 10 用例（此前 BASELINE_DIR 指向 data/baseline——旧路径已废弃，会静默跑 0 个用例）
DB_DIR = Path(__file__).resolve().parents[1] / "data" / "database"
TIME_LIMIT = 1.0        # 单次 apply 耗时上限（秒）——算子必须快
MIN_IMPROVED_CASES = 1  # 至少几个用例严格更优，才不算"同质冗余算子"


def _load_apply(path: Path):
    spec = importlib.util.spec_from_file_location(f"cand_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "apply"):
        raise ValueError("缺少 apply 函数")
    return mod.apply


def _baseline_solve(P, V):
    """真实 P1：与正式提交链路同口径（ls 求解器 + 快贪心兜底）。延迟导入防循环依赖。"""
    from agent.main import solve_baseline  # noqa: E402
    return solve_baseline(P, V, time.time() + 8.0, algo="ls")


def evaluate_candidate(code_file: Path) -> dict:
    """对单个候选跑完整验收。返回验收记录 dict（passed=True 才可入库）。"""
    rec = {"file": str(code_file), "passed": False, "checks": [], "error": None,
           "cases": [], "t_max": 0.0, "improved": 0}
    try:
        apply = _load_apply(code_file)
        rec["checks"].append("ok: import")
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"import 失败: {e!r}"
        return rec

    cases = sorted(DB_DIR.glob("*.json"))
    if not cases:
        rec["error"] = f"验收数据缺失: {DB_DIR} 下无官方用例（旧版指向的 data/baseline 已废弃）"
        return rec

    for case in cases[:10]:
        data = json.loads(case.read_text(encoding="utf-8"))
        P = data.get("P") or data.get("p")
        V = data.get("v") or data.get("V")
        if P is None or V is None:
            rec["error"] = f"{case.name} 缺 P/v 字段"
            return rec
        n, m = len(P), len(V)
        base = _baseline_solve(P, V)          # ★ 真实 P1（ls，1-based），不再是纯贪心
        p_before = expected_damage(base, P, V)
        t0 = time.time()
        try:
            # 契约口径转换（与 main.apply_ops 同款）：算子按 0-based 读写，基线是 1-based
            assigned_0 = [int(x) - 1 for x in base]
            cand0 = apply(P, V, list(assigned_0))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"{case.name} 执行失败: {e!r}"
            return rec
        t = time.time() - t0
        rec["t_max"] = max(rec["t_max"], t)
        if t > TIME_LIMIT:
            rec["error"] = f"{case.name} 耗时 {t:.2f}s 超过 {TIME_LIMIT}s"
            return rec
        if not isinstance(cand0, list) or len(cand0) != n:
            rec["error"] = f"{case.name} 返回长度 {len(cand0) if isinstance(cand0, list) else type(cand0)} != {n}"
            return rec
        if any(not isinstance(j, int) or isinstance(j, bool) or not (0 <= j < m) for j in cand0):
            rec["error"] = f"{case.name} 含非法目标下标"
            return rec
        cand = [int(x) + 1 for x in cand0]
        p_after = expected_damage(cand, P, V)
        if p_after < p_before - 1e-9:
            rec["error"] = f"{case.name} 变差: {p_before:.2f} → {p_after:.2f}"
            return rec
        if p_after > p_before + 1e-9:
            rec["improved"] += 1
        rec["cases"].append({"case": case.name, "before": round(p_before, 2),
                             "after": round(p_after, 2),
                             "delta": round(p_after - p_before, 4)})
    rec["checks"].append("ok: 不劣于真实求解器 P1")

    # ★ 新增：零增益拒收（挡住与 ls 同质的算子，如第三个单武器 move）
    if rec["improved"] < MIN_IMPROVED_CASES:
        rec["error"] = f"同质/零增益：{rec['improved']}/{len(cases[:10])} 用例无严格改进（与真实求解器重复，拒收）"
        return rec
    rec["checks"].append(f"ok: 有正增益（{rec['improved']} 用例严格更优）")
    rec["passed"] = True
    return rec


if __name__ == "__main__":
    cand_dir = DEVTOOL_DIR / "candidates"
    if not cand_dir.exists():
        print("(无 candidates 目录)用法: python -m devtool.gate 对 devtool/candidates/*.py 逐个验收")
        sys.exit(0)
    for f in sorted(cand_dir.glob("*.py")):
        r = evaluate_candidate(f)
        print(f"{f.name}: {'✓ 通过' if r['passed'] else '✗ ' + str(r['error'])}  "
              f"improved={r.get('improved',0)} t_max={r.get('t_max',0):.2f}s")
