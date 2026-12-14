#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
反思记录 / 规则 / 知识上下文 schema，以及 mock 反思生成器。

**v1.0 边界**：``make_mock_record`` 是确定性的基线诊断器，不是任务 2 的
真实反思智能体；当前所有实验必须标注 ``mock_reflection_v1``。
B 的真实 reflection 模块就绪后，只要输出同样的 ReflectionRecord，
任务 3 的知识抽取/入库/检索不需要改。
"""

from __future__ import annotations

import re
from typing import Any

LLM_PROVENANCE = "llm_extractor_v1"
LLM_VALIDATED_META = "llm_validated_rules"
# V2.7/P2：写时 consolidation 产出的原型规则；必须走独立候选，不能改 base 候选参数。
CONSOLIDATION_PROVENANCE = "consolidation_v1"

ALLOWED_ACTIONS = {
    "coverage_first",
    "high_value_boost",
    "concentration_bonus",
    "row_downweight",
    "solver_budget",
    "tie_break_high_p",
    "target_priority",
    "row_priority",
}

# 规则条件只允许这些由 P/v 计算出的特征，禁止文件名/目标编号等硬编码。
CONDITION_FIELDS = {
    "n_over_m",
    "p_mean",
    "p_nonzero_mean",
    "p_zero_ratio",
    "p_std",
    "p90",
    "row_max_mean",
    "row_max_std",
    "col_max_mean",
    "col_max_std",
    "coverage",
    "effective_weapons",
    "v_mean",
    "v_cv",
    "v_gini",
    "v_top10_share",
    "high_value_ratio",
    "high_value_mean_p",
    "low_value_mean_p",
    "high_low_p_ratio",
    "weighted_colmax",
    "weighted_top2",
    "upper_bound_ratio",
    "delta_n_over_m",
    "delta_p_mean",
    "delta_p_zero_ratio",
    "delta_v_mean",
    "delta_v_cv",
    "delta_high_value_ratio",
}

# 兼容说明：v_mean/delta_v_mean 仍允许用于旧规则，但新规则优先使用
# v_cv / v_gini / v_top10_share / high_value_ratio 等尺度无关特征。

_COND_RE = re.compile(r"^(>=|<=|>|<|==)\s*(-?\d+(?:\.\d+)?)$")
_STATUSES = {"active", "quarantined", "deprecated"}

SCOPE_ALGORITHMS = {"ls", "ga", "pso", "aco", "ga_ls", "pso_ls", "aco_ls"}
SCOPE_REGIMES = {
    "nominal", "attrition_surge", "manned_mix",
    "performance_mutation", "jamming",
}
SCOPE_SCALES = {"small", "large"}


def normalize_scope(scope: Any) -> dict[str, list[str]]:
    """规范化规则适用范围；空/None 表示全部适用。"""
    if scope is None or scope == {}:
        return {}
    if not isinstance(scope, dict):
        raise ValueError("scope 必须是 dict")
    allowed_keys = {"algorithms", "regimes", "scales"}
    unknown = set(scope) - allowed_keys
    if unknown:
        raise ValueError(f"scope 含未知维度: {sorted(unknown)}")
    out: dict[str, list[str]] = {}
    for key in allowed_keys:
        raw = scope.get(key)
        if raw is None:
            continue
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list):
            raise ValueError(f"scope.{key} 必须是 list 或 str")
        values = sorted({str(x).strip() for x in raw if str(x).strip()})
        if not values:
            continue
        allowed = {
            "algorithms": SCOPE_ALGORITHMS,
            "regimes": SCOPE_REGIMES,
            "scales": SCOPE_SCALES,
        }[key]
        bad = [x for x in values if x not in allowed]
        if bad:
            raise ValueError(f"scope.{key} 含未知值: {bad}")
        out[key] = values
    return out


def scope_matches(scope: Any, context: dict[str, Any] | None) -> bool:
    """规则 scope 是否适用于当前上下文；空 scope 永远适用。"""
    norm = normalize_scope(scope)
    if not norm:
        return True
    if not context:
        return False
    for key, values in norm.items():
        value = context.get(key)
        if value is None or str(value) not in values:
            return False
    return True


def scope_overlap(a: Any, b: Any) -> bool:
    """两个 scope 是否可能同时适用；空 scope 与任何 scope 重叠。"""
    sa = normalize_scope(a)
    sb = normalize_scope(b)
    for key in ("algorithms", "regimes", "scales"):
        va = sa.get(key)
        vb = sb.get(key)
        if va and vb and not set(va) & set(vb):
            return False
    return True




def validate_record(record: dict[str, Any]) -> None:
    required = {"case_id", "features", "baseline", "diagnosis", "candidates"}
    missing = required - set(record)
    if missing:
        raise ValueError(f"ReflectionRecord 缺少字段: {sorted(missing)}")
    if not isinstance(record["case_id"], str) or not record["case_id"].strip():
        raise ValueError("case_id 必须是非空字符串")
    if not isinstance(record["features"], dict):
        raise ValueError("features 必须是 dict")
    baseline = record["baseline"]
    if not isinstance(baseline, dict) or "E" not in baseline:
        raise ValueError("baseline 必须包含 E")
    if not isinstance(record["diagnosis"], list) or any(
        not isinstance(item, str) for item in record["diagnosis"]
    ):
        raise ValueError("diagnosis 必须是字符串列表")
    if not isinstance(record["candidates"], list):
        raise ValueError("candidates 必须是 list")
    for action in record["candidates"]:
        if action not in ALLOWED_ACTIONS:
            raise ValueError(f"candidates 含非法动作: {action!r}")
    after = record.get("after")
    if after is not None and not isinstance(after, dict):
        raise ValueError("after 必须是 dict 或 None")
    if "delta_E" in record and not isinstance(record["delta_E"], (int, float)):
        raise ValueError("delta_E 必须是数值")
    if "source" in record and not isinstance(record["source"], str):
        raise ValueError("source 必须是字符串")


def make_real_record(
    raw: dict[str, Any],
    *,
    case_id: str | None = None,
    features: dict[str, float] | None = None,
    baseline_E: float | None = None,
    baseline_assignment: list[int] | None = None,
    total_v: float | None = None,
) -> dict[str, Any]:
    """把任务 2 的真实反思输出适配成 ReflectionRecord。

    ``raw`` 可只提供 B 实际有的字段；缺失的 case_id/features/baseline
    用调用方传入的 P/v 结果补齐。校验失败抛 ValueError，由调用方回退 mock。
    """
    if not isinstance(raw, dict):
        raise ValueError("真实反思输出必须是 dict")
    record = dict(raw)
    record["case_id"] = str(case_id or record.get("case_id") or "").strip()
    if not record["case_id"]:
        raise ValueError("真实反思缺少 case_id")

    if features is not None:
        record["features"] = features
    if not isinstance(record.get("features"), dict):
        raise ValueError("真实反思缺少 features")

    baseline = record.get("baseline")
    if not isinstance(baseline, dict):
        baseline = {}
    if "E" not in baseline:
        if baseline_E is None:
            raise ValueError("真实反思缺少 baseline.E")
        baseline["E"] = float(baseline_E)
    if "E_over_total" not in baseline and total_v is not None and total_v > 0:
        baseline["E_over_total"] = float(baseline["E"]) / float(total_v)
    if "results_head" not in baseline and baseline_assignment is not None:
        baseline["results_head"] = [int(j) + 1 for j in baseline_assignment[:8]]
    record["baseline"] = baseline

    record.setdefault("diagnosis", [])
    record.setdefault("candidates", [])
    record.setdefault("after", None)
    record.setdefault("delta_E", 0.0)
    record.setdefault("source", "task2_reflection_v1")
    validate_record(record)
    return record


def _validate_action_params(action_type: str, params: dict[str, Any]) -> None:
    if action_type == "target_priority":
        factor = float(params.get("factor", 1.15))
        if not (0.5 <= factor <= 1.5):
            raise ValueError("target_priority.factor 必须在 [0.5,1.5]")
        for key in ("value_quantile", "p_quantile"):
            if key in params and not (0.0 <= float(params[key]) <= 1.0):
                raise ValueError(f"target_priority.{key} 必须在 [0,1]")
        if params.get("p_side", "low") not in {"low", "high"}:
            raise ValueError("target_priority.p_side 必须是 low/high")
        if int(params.get("max_targets", 20)) <= 0:
            raise ValueError("target_priority.max_targets 必须为正")
    elif action_type == "row_priority":
        factor = float(params.get("factor", 0.9))
        if not (0.5 <= factor <= 1.5):
            raise ValueError("row_priority.factor 必须在 [0.5,1.5]")
        if not (0.0 <= float(params.get("quantile", 0.5)) <= 1.0):
            raise ValueError("row_priority.quantile 必须在 [0,1]")
        if params.get("side", "low") not in {"low", "high"}:
            raise ValueError("row_priority.side 必须是 low/high")
        if params.get("metric", "mean") not in {"mean", "max"}:
            raise ValueError("row_priority.metric 必须是 mean/max")
        if int(params.get("max_rows", 100)) <= 0:
            raise ValueError("row_priority.max_rows 必须为正")
    elif action_type == "solver_budget":
        for key in ("restarts", "local_passes", "lite_kicks",
                    "lite_kick_size", "iterations", "population", "ants"):
            if key in params and int(params[key]) <= 0:
                raise ValueError(f"solver_budget.{key} 必须为正")
        if "time_budget" in params and float(params["time_budget"]) < 0:
            raise ValueError("solver_budget.time_budget 不能为负")


def validate_rule(rule: dict[str, Any]) -> None:
    if not isinstance(rule, dict):
        raise ValueError("rule 必须是 dict")
    rule_id = rule.get("rule_id")
    if not isinstance(rule_id, str) or not rule_id.strip():
        raise ValueError("rule_id 必须是非空字符串")
    condition = rule.get("condition")
    if not isinstance(condition, dict) or not condition:
        raise ValueError("condition 必须是非空 dict")
    for key, expr in condition.items():
        if key not in CONDITION_FIELDS:
            raise ValueError(f"不允许的条件字段: {key}")
        if not isinstance(expr, str) or not _COND_RE.match(expr.strip()):
            raise ValueError(f"条件表达式非法: {key}={expr!r}")
    action = rule.get("action")
    if not isinstance(action, dict):
        raise ValueError("action 必须是 dict")
    action_type = action.get("type")
    if action_type not in ALLOWED_ACTIONS:
        raise ValueError(f"不允许的动作类型: {action_type!r}")
    params = action.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("action.params 必须是 dict")
    _validate_action_params(action_type, params)
    confidence = rule.get("confidence", 0.5)
    if not isinstance(confidence, (int, float)) or not (0.0 <= float(confidence) <= 1.0):
        raise ValueError("confidence 必须在 [0,1]")
    status = rule.get("status", "active")
    if status not in _STATUSES:
        raise ValueError(f"非法 status: {status!r}")
    normalize_scope(rule.get("scope"))


def validate_context(context: dict[str, Any]) -> None:
    if not isinstance(context, dict):
        raise ValueError("context 必须是 dict")
    if "rules" not in context or not isinstance(context["rules"], list):
        raise ValueError("context.rules 必须是 list")
    if "solver_params" not in context or not isinstance(context["solver_params"], dict):
        raise ValueError("context.solver_params 必须是 dict")


def _high_low_indices(v: list[float]) -> tuple[list[int], list[int]]:
    m = len(v)
    if m == 0:
        return [], []
    vs = sorted(float(x) for x in v)
    q25 = vs[int(0.25 * (m - 1))]
    q75 = vs[int(0.75 * (m - 1))]
    high = [j for j, x in enumerate(v) if float(x) >= q75]
    low = [j for j, x in enumerate(v) if float(x) <= q25]
    return high or list(range(m)), low or list(range(m))


def make_mock_record(
    file_name: str,
    P: list[list[float]],
    v: list[float],
    baseline_E: float,
    baseline_assignment: list[int],
    features: dict[str, float],
    diagnosis: list[str] | None = None,
) -> dict[str, Any]:
    """用基线求解结果生成一条 mock 反思记录（B 的真实 reflection 后续替换）。"""
    total = sum(float(x) for x in v)
    high_idx, low_idx = _high_low_indices(v)
    assigned = set(int(x) for x in baseline_assignment)
    high_covered = sum(1 for j in high_idx if j in assigned)
    low_assignments = sum(1 for j in baseline_assignment if int(j) in set(low_idx))
    low_share = low_assignments / max(1, len(baseline_assignment))

    diag: list[str] = list(diagnosis or [])
    if high_covered / max(1, len(high_idx)) < 0.8:
        diag.append("高价值目标覆盖不足")
    if low_share > 0.25:
        diag.append("低价值目标占用火力通道")
    if features.get("p_zero_ratio", 0.0) > 0.5:
        diag.append("P 稀疏，需优先高价值目标")
    if features.get("high_low_p_ratio", 1.0) < 0.8:
        diag.append("高价值目标可打性偏低，需要集中火力")

    candidates: list[str] = []
    if "高价值目标覆盖不足" in diag or "P 稀疏，需优先高价值目标" in diag:
        candidates.append("coverage_first")
    if "高价值目标可打性偏低，需要集中火力" in diag:
        candidates.append("high_value_boost")
        candidates.append("concentration_bonus")
    if features.get("n_over_m", 2.5) < 2.0:
        candidates.append("high_value_boost")
    if features.get("p_mean", 0.2) < 0.18:
        candidates.append("solver_budget")
    if not candidates:
        candidates.append("solver_budget")

    record = {
        "case_id": file_name,
        "features": features,
        "baseline": {
            "E": float(baseline_E),
            "E_over_total": float(baseline_E / total) if total > 0 else 0.0,
            "results_head": [int(x) + 1 for x in baseline_assignment[:8]],
        },
        "diagnosis": diag,
        "candidates": sorted(set(candidates)),
        "after": None,
        "delta_E": 0.0,
        "source": "mock_reflection_v1",
    }
    validate_record(record)
    return record


def make_context(
    features: dict[str, float],
    regime: str,
    rules: list[dict[str, Any]],
    solver_params: dict[str, Any],
) -> dict[str, Any]:
    context = {
        "features": features,
        "regime": regime,
        "rules": rules,
        "solver_params": solver_params,
    }
    validate_context(context)
    return context
