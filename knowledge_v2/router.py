#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.7 确定性记忆路由器（MIRIX Meta Memory Manager 的政策版）。

不新增 LLM：只根据场景（regime/scale）与历史 ``chosen_stats`` 选择本次
知识候选通道。默认策略与当前默认路径完全一致：

    retrieval_mode=predicate, graph_mode=off, use_llm_lite=False

只有某通道在**同一 regime+scale** 上有足够独立 case（默认 >=5）且
平均增益为正、正向率 >=0.5 时才启用它。没有统计或样本不足 → 保持默认，
因此路由器默认不会改变既有结果。
"""

from __future__ import annotations

from typing import Any

DEFAULT_POLICY: dict[str, Any] = {
    "retrieval_mode": "predicate",
    "graph_mode": "off",
    "use_llm_lite": False,
    "use_community": True,
    "use_embedding": True,
}

MIN_CASES = 5
MIN_POSITIVE_RATE = 0.5


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _good(row: dict[str, Any] | None) -> bool:
    if not row:
        return False
    n = _num(row.get("n"))
    mean = _num(row.get("mean_delta"))
    positive = _num(row.get("positive"))
    return (
        n >= MIN_CASES
        and mean > 1e-9
        and positive / max(1.0, n) >= MIN_POSITIVE_RATE
    )


def choose_policy(
    kb: Any,
    regime: str | None = None,
    scale: str | None = None,
    *,
    default: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """返回本次知识管线的确定性策略。

    ``kb`` 没有统计视图 / 为空 / 样本不足时返回默认策略；函数无随机数，
    同样输入永远得到同样输出。
    """
    policy = dict(DEFAULT_POLICY)
    if default:
        policy.update(default)
    reasons: list[str] = []
    rows: list[dict[str, Any]] = []
    if kb is not None and hasattr(kb, "chosen_stats"):
        try:
            rows = kb.chosen_stats(regime=regime, scale=scale)
        except Exception:  # noqa: BLE001  统计缺失不阻断主路径
            rows = []
    by_chosen = {str(row.get("chosen") or ""): row for row in rows}

    if _good(by_chosen.get("knowledge_hybrid")):
        policy["retrieval_mode"] = "hybrid"
        reasons.append("knowledge_hybrid:positive")
    if _good(by_chosen.get("knowledge_graph")):
        policy["graph_mode"] = "on"
        reasons.append("knowledge_graph:positive")
    if _good(by_chosen.get("knowledge_llm_lite")):
        policy["use_llm_lite"] = True
        reasons.append("knowledge_llm_lite:positive")

    policy["reasons"] = reasons
    policy["stats_n"] = len(rows)
    return policy


def normalize_policy(policy: dict[str, Any] | None) -> dict[str, Any]:
    """把外部传入的 policy 收敛到允许的枚举值；未知键忽略。"""
    out = dict(DEFAULT_POLICY)
    if not isinstance(policy, dict):
        return out
    mode = str(policy.get("retrieval_mode", out["retrieval_mode"])).lower()
    out["retrieval_mode"] = "hybrid" if mode == "hybrid" else "predicate"
    graph = str(policy.get("graph_mode", out["graph_mode"])).lower()
    out["graph_mode"] = graph if graph in {"off", "shadow", "on"} else "off"
    out["use_llm_lite"] = _as_bool(policy.get("use_llm_lite", out["use_llm_lite"]))
    out["use_community"] = _as_bool(policy.get("use_community", out["use_community"]))
    out["use_embedding"] = _as_bool(policy.get("use_embedding", out["use_embedding"]))
    for key in ("reasons", "stats_n"):
        if key in policy:
            out[key] = policy[key]
    return out
