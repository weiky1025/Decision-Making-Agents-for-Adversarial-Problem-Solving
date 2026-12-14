#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""数据闸门 Gate —— 规则的验证裁判。

规则变更提案（如隔离某条规则）必须先在留出用例上回放：
    「有这条规则」vs「没有这条规则」，严格更优才生效。
与知识库证据链（rule_evidence）对齐：验证结果无论通过与否都记证据。

用法：
    validate_quarantine(kb, rule_id, holdout_cases) -> {"passed": bool, "evidences": [...]}
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _evaluate_on_cases(db_path: Path, cases: list[tuple[list, list, str]],
                       rule_id: str | None, quarantined: bool) -> list[float]:
    """在给定库上跑知识管线，返回每个留出用例的 P2。
    库是副本，不污染主库。
    """
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "knowledge_v2"))
    import time  # noqa: E402
    from knowledge_v2.bridge import run_pipeline_1based  # noqa: E402
    from knowledge_v2.knowledge_base import KnowledgeBase  # noqa: E402
    from eval.score import expected_damage  # noqa: E402

    tmp = Path(tempfile.mktemp(suffix=".db"))
    shutil.copy(db_path, tmp)
    kb = KnowledgeBase(db_path=tmp, read_only=False)
    try:
        if rule_id and quarantined:
            kb.conn.execute(
                "UPDATE rules SET status='quarantined', updated_at=(SELECT CURRENT_TIMESTAMP) "
                "WHERE rule_id=?", (str(rule_id),))
            kb.conn.commit()
            kb._bump_version()
        p2s: list[float] = []
        for P, V, case_id in cases:
            from agent.main import solve_baseline  # noqa: E402
            p1 = solve_baseline(P, V, time.time() + 30)
            p1_E = expected_damage(p1, P, V)
            E2, a2, _trace = run_pipeline_1based(
                P, V, case_id, kb, p1_E, list(p1),
                time_budget=1.5, graph_mode="on",
            )
            p2s.append(float(expected_damage(a2, P, V)))
        return p2s
    finally:
        kb.close()
        tmp.unlink(missing_ok=True)


def validate_quarantine(kb: Any, rule_id: str,
                        holdout_cases: list[tuple[list, list, str]],
                        strict: bool = True) -> dict[str, Any]:
    """验证「隔离 rule_id」是否在留出用例上严格更优（或不劣）。

    holdout_cases: [(P, v, case_id), ...]，由调用方提供（推荐 data/sample 的 seashield）。
    返回 {"passed": bool, "with": [...], "without": [...], "deltas": [...]}
    """
    db_path = Path(kb.path)
    with_rule = _evaluate_on_cases(db_path, holdout_cases, rule_id, quarantined=False)
    without_rule = _evaluate_on_cases(db_path, holdout_cases, rule_id, quarantined=True)
    deltas = [w - o for w, o in zip(without_rule, with_rule)]
    if strict:
        passed = all(d >= -1e-9 for d in deltas) and any(d > 1e-9 for d in deltas)
    else:
        passed = sum(deltas) > 1e-9  # 宽松：总收益为正即可
    return {"passed": passed, "with": with_rule, "without": without_rule,
            "deltas": deltas}


def apply_verdict(kb: Any, rule_id: str, verdict: dict[str, Any]) -> dict[str, Any]:
    """把闸门裁决落库：通过 → 隔离 + 记证据；不通过 → 仅记负证据。"""
    rule_id = str(rule_id)
    rule = kb.get_rule(rule_id)
    if rule is None:
        return {"applied": "skipped", "reason": "rule_not_found"}
    if verdict.get("passed"):
        kb.conn.execute(
            "UPDATE rules SET status='quarantined', updated_at=(SELECT CURRENT_TIMESTAMP) "
            "WHERE rule_id=?", (rule_id,))
        kb.conn.commit()
        kb._bump_version()
        kb.update_confidence(rule_id, 0.0, -1)
        return {"applied": "quarantine", "rule_id": rule_id}
    # 未通过：不隔离，但给负证据（防止反复提案同一条）
    kb.update_confidence(rule_id, 0.0, -1)
    return {"applied": "negative_evidence", "rule_id": rule_id}


def make_holdout_cases(data_dir: Path | None = None,
                       limit: int = 8, prefer_small: bool = True) -> list[tuple[list, list, str]]:
    """从 data/sample（seashield）构造留出用例。失败返回 []（闸门退化为直接放行）。"""
    src = data_dir or (REPO_ROOT / "data" / "sample")
    if not src.exists():
        return []
    files = sorted(src.glob("*.json"))
    if prefer_small:
        files = [f for f in files if "small" in f.name] + [f for f in files if "small" not in f.name]
    cases = []
    for p in files[:limit]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            P = d.get("P") or d.get("damage_prob") or d.get("p")
            V = d.get("V") or d.get("value") or d.get("v")
            if P is None or V is None:
                continue
            cases.append(([[float(x) for x in row] for row in P],
                          [float(x) for x in V], p.stem))
        except (json.JSONDecodeError, ValueError, KeyError):
            continue
    return cases
