#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""离线先验工厂 prior_factory（① 离线反思生产者，2026-12-05）。

把 LLM 从"运行时决策"移到"离线生产可复用资产"：
    1. LLM 读取场景特征 + 失效案例（离线输入），提议「场景剖面 → 策略先验」规则；
    2. 每条候选在留出用例上验证："有该规则" vs "无该规则"，严格更优才保留（数据裁判）；
    3. 幸存者写 `prior_rules.json`（独立文件，**不进运行时主库**——由人工 review 后
       再用 knowledge_v2 的种子流程合入）。

与运行时零耦合：运行时不调用本模块，只消费 review 通过的规则。
用法（需要能连千问网关的 .env）：
    python devtool/prior_factory.py --holdout data/sample --n 3 --out devtool/prior_rules.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "knowledge_v2"))

_SYSTEM = (
    "你是反思式决策系统的离线先验设计师。目标：为【陌生场景】设计可复用的策略先验规则。\n"
    "你会看到：① 若干场景的统计特征（p_zero_ratio/v_gini/coverage 等）与当时的求解表现；\n"
    "② 现有规则库的动作类型（coverage_first/high_value_boost/solver_budget 等）。\n"
    "你的任务：提出「条件 → 动作」规则。条件用场景特征的比较式（如 {\"p_zero_ratio\": \">0.45\"}），\n"
    "动作是现有动作类型 + 参数。规则要**互补**（不重复现有规则）、**可验证**（条件可判真伪）。\n"
    "输出 JSON 数组：[{\"condition\": {...}, \"action\": {\"type\": \"...\", \"params\": {...}}, "
    "\"expected_effect\": \"...\", \"confidence\": 0.0, \"reason\": \"...\"}]"
)


def _extract_arr(text: str) -> list | None:
    if not text:
        return None

    def try_parse(s: str):
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, list) else None
        except json.JSONDecodeError:
            return None

    # 剥掉 ```json 围栏
    t = re.sub(r"```[a-zA-Z]*\s*", "", text).strip()
    r = try_parse(t)
    if r is not None:
        return r
    # 从最后一个 [ 开始，截到最后一个 ]
    start = t.rfind("[")
    end = t.rfind("]")
    if start < 0 or end <= start:
        return None
    inner = t[start:end + 1]
    r = try_parse(inner)
    if r is not None:
        return r
    # 截断容忍：从后往前找完整元素边界（max_tokens 截断时）
    for i in range(len(inner) - 1, 0, -1):
        if inner[i] == "}" and (i + 1 >= len(inner) or inner[i + 1] in (",", "]", "\n", " ", "\t")):
            cand = inner[:i + 1] + "]"
            r = try_parse(cand)
            if r is not None:
                return r
    return None


def _load_holdout(data_dir: Path) -> list[tuple[list, list, str]]:
    """从 data/sample（留出集）加载用例。"""
    cases = []
    for fp in sorted(data_dir.glob("*.json")):
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
            P = d.get("P") or d.get("p"); V = d.get("V") or d.get("v")
            if P is None or V is None:
                continue
            cases.append(([[float(x) for x in r] for r in P],
                          [float(x) for x in V], fp.stem))
        except (json.JSONDecodeError, ValueError):
            continue
    return cases


def _eval_with_rule(P, V, case_id, kb, rule: dict, p1_E: float, p1: list,
                    time_budget: float = 2.0) -> float:
    """在临时库副本上【加该规则】后跑知识管线，返回 P2。"""
    from knowledge_v2.bridge import run_pipeline_1based  # noqa: E402
    from eval.score import expected_damage  # noqa: E402
    import tempfile, shutil
    tmp = Path(tempfile.mktemp(suffix=".db"))
    shutil.copy(kb.path, tmp)
    from knowledge_v2.knowledge_base import KnowledgeBase  # noqa: E402
    kb2 = KnowledgeBase(db_path=tmp, read_only=False)
    try:
        rid = "PRIOR-" + rule.get("rule_id", "x")
        kb2.add_rule({**rule, "rule_id": rid, "provenance": "offline_prior",
                      "status": "active"}, reason="offline_prior")
        e2, a2, _t = run_pipeline_1based(P, V, case_id, kb2, p1_E, list(p1),
                                         time_budget=time_budget, graph_mode="on")
        return float(expected_damage(a2, P, V))
    except Exception:
        return float(p1_E)
    finally:
        kb2.close() if hasattr(kb2, "close") else None
        tmp.unlink(missing_ok=True)


def _eval_without_rule(P, V, case_id, kb, p1_E: float, p1: list,
                       time_budget: float = 2.0) -> float:
    from knowledge_v2.bridge import run_pipeline_1based  # noqa: E402
    from eval.score import expected_damage  # noqa: E402
    try:
        e2, a2, _t = run_pipeline_1based(P, V, case_id, kb, p1_E, list(p1),
                                         time_budget=time_budget, graph_mode="on")
        return float(expected_damage(a2, P, V))
    except Exception:
        return float(p1_E)


def validate_candidate(kb, rule: dict, holdout: list, max_cases: int = 4,
                       time_budget: float = 2.0) -> dict:
    """留出集回放：有规则 vs 无规则，严格更优才保留。"""
    from agent.main import solve_baseline  # noqa: E402
    from eval.score import expected_damage  # noqa: E402
    deltas = []
    for P, V, cid in holdout[:max_cases]:
        p1 = solve_baseline(P, V, time.time() + 30)
        p1_E = expected_damage(p1, P, V)
        with_r = _eval_with_rule(P, V, cid, kb, rule, p1_E, p1, time_budget)
        without_r = _eval_without_rule(P, V, cid, kb, p1_E, p1, time_budget)
        deltas.append(with_r - without_r)
    passed = all(d >= -1e-9 for d in deltas) and any(d > 1e-9 for d in deltas)
    return {"passed": passed, "deltas": [round(d, 4) for d in deltas]}


def main() -> int:
    ap = argparse.ArgumentParser(description="离线先验工厂：LLM 提议 → 留出集验证 → 幸存者落盘")
    ap.add_argument("--holdout", type=Path, default=REPO_ROOT / "data" / "sample")
    ap.add_argument("--n", type=int, default=3, help="让 LLM 提议的规则数")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "prior_rules.json")
    args = ap.parse_args()

    from knowledge_v2.knowledge_base import KnowledgeBase  # noqa: E402
    main_db = REPO_ROOT / "knowledge_v2" / "knowledge.db"
    if not main_db.exists():
        print("[错误] 主知识库不存在，先 build_knowledge_db.py --force")
        return 2
    kb = KnowledgeBase(db_path=main_db, read_only=False)
    try:
        holdout = _load_holdout(args.holdout)
        if not holdout:
            print(f"[错误] {args.holdout} 下无留出用例")
            return 2
        print(f"留出用例 {len(holdout)} 个，LLM 将提议 {args.n} 条规则")

        # 1) LLM 提议（离线）
        from llm_client import chat  # noqa: E402
        # 特征摘要：取留出用例的统计特征均值作"场景剖面"
        from knowledge_v2.features import extract_features
        feats = extract_features(holdout[0][0], holdout[0][1])
        profile = {k: round(v, 4) if isinstance(v, float) else v
                   for k, v in feats.items()
                   if k in ("p_mean", "p_zero_ratio", "v_gini", "coverage",
                            "n_over_m", "high_value_ratio")}
        prompt = (f"场景剖面（留出集第一个用例）: {json.dumps(profile, ensure_ascii=False)}\n"
                  f"现有动作类型: coverage_first / high_value_boost / target_priority / "
                  f"row_priority / solver_budget / move_only / swap_only\n"
                  f"请提出 {args.n} 条互补的「条件→动作」先验规则（JSON 数组）。")
        text = chat([{"role": "system", "content": _SYSTEM},
                     {"role": "user", "content": prompt}],
                    timeout=30, max_tokens=800, temperature=0.3)
        candidates = _extract_arr(text or "") or []
        print(f"LLM 提议 {len(candidates)} 条候选")

        # 2) 留出集验证（数据裁判）
        survivors = []
        for i, c in enumerate(candidates):
            if not isinstance(c, dict) or not c.get("condition") or not c.get("action"):
                continue
            c["rule_id"] = f"PRIOR-{i:03d}"
            verdict = validate_candidate(kb, c, holdout)
            tag = "✓ 保留" if verdict["passed"] else "✗ 淘汰"
            print(f"  {c['rule_id']}: {tag}  deltas={verdict['deltas']}")
            if verdict["passed"]:
                survivors.append({**c, "gate": verdict})

        # 3) 落盘（独立文件，不进主库）
        args.out.write_text(json.dumps(survivors, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"\n幸存 {len(survivors)}/{len(candidates)} 条 → {args.out}")
        print("注意：这是离线候选，需人工 review 后用知识库种子流程合入，不直接进运行时主库。")
        return 0
    finally:
        kb.close() if hasattr(kb, "close") else None


if __name__ == "__main__":
    raise SystemExit(main())
