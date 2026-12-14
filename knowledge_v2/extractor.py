#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
结构化规则抽取：模板优先 + LLM 可选。

输入 ReflectionRecord，输出可入库的 Rule 列表。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from reflection import ALLOWED_ACTIONS, CONDITION_FIELDS, LLM_PROVENANCE, validate_rule

Matrix = list[list[float]]
Vector = list[float]


def _rid(condition: dict[str, str], action: dict[str, Any]) -> str:
    payload = json.dumps(
        {"condition": condition, "action": action},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return "R-T-" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def _num(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _sanitize_llm_action(action: dict[str, Any]) -> dict[str, Any]:
    """把 LLM 动作参数收紧到可执行 schema，未知/非数值参数丢弃。

    在线 `_merge_params` 会直接 int()/float() 参数；不能让生成式输出把
    规则入库后拖成一个会在检索阶段抛异常的规则。
    """
    atype = str(action.get("type") or "")
    raw = action.get("params") if isinstance(action.get("params"), dict) else {}
    params: dict[str, Any] = {}

    if atype == "coverage_first":
        q = _num(raw.get("high_value_quantile"))
        if q is not None and 0.0 <= q <= 1.0:
            params["high_value_quantile"] = round(q, 4)
    elif atype == "high_value_boost":
        factor = _num(raw.get("factor", raw.get("boost_factor")))
        if factor is not None:
            params["factor"] = round(max(1.0, min(1.5, factor)), 4)
        else:
            params["factor"] = 1.15
    elif atype == "concentration_bonus":
        bonus = _num(raw.get("bonus"))
        if bonus is not None:
            params["bonus"] = round(max(0.0, min(0.5, bonus)), 4)
        else:
            params["bonus"] = 0.05
    elif atype == "row_downweight":
        factor = _num(raw.get("factor"))
        if factor is not None:
            params["factor"] = round(max(0.5, min(1.0, factor)), 4)
        else:
            params["factor"] = 0.9
    elif atype == "solver_budget":
        for key, lo, hi in (
            ("restarts", 1, 30),
            ("local_passes", 1, 20),
        ):
            value = _num(raw.get(key))
            if value is not None:
                params[key] = int(max(lo, min(hi, round(value))))
        budget = _num(raw.get("time_budget"))
        if budget is not None and budget > 0:
            params["time_budget"] = round(min(10.0, budget), 4)
    elif atype == "tie_break_high_p":
        params = {}
    elif atype == "target_priority":
        q = _num(raw.get("value_quantile"))
        if q is not None:
            params["value_quantile"] = round(max(0.0, min(1.0, q)), 4)
        q = _num(raw.get("p_quantile"))
        if q is not None:
            params["p_quantile"] = round(max(0.0, min(1.0, q)), 4)
        if raw.get("p_side") in {"low", "high"}:
            params["p_side"] = raw["p_side"]
        factor = _num(raw.get("factor"))
        if factor is not None:
            params["factor"] = round(max(0.5, min(1.5, factor)), 4)
        max_targets = _num(raw.get("max_targets"))
        if max_targets is not None:
            params["max_targets"] = int(max(1, min(1000, round(max_targets))))
    elif atype == "row_priority":
        quantile = _num(raw.get("quantile"))
        if quantile is not None:
            params["quantile"] = round(max(0.0, min(1.0, quantile)), 4)
        factor = _num(raw.get("factor"))
        if factor is not None:
            params["factor"] = round(max(0.5, min(1.5, factor)), 4)
        max_rows = _num(raw.get("max_rows"))
        if max_rows is not None:
            params["max_rows"] = int(max(1, min(10000, round(max_rows))))
        if raw.get("metric") in {"mean", "max"}:
            params["metric"] = raw["metric"]
        if raw.get("side") in {"low", "high"}:
            params["side"] = raw["side"]
    else:
        raise ValueError(f"不允许的 LLM 动作: {atype!r}")
    return {"type": atype, "params": params}


def _rule(
    condition: dict[str, str],
    action: dict[str, Any],
    expected_effect: str,
    confidence: float,
    case_id: str,
) -> dict[str, Any]:
    rule = {
        "rule_id": _rid(condition, action),
        "condition": condition,
        "action": action,
        "expected_effect": expected_effect,
        "confidence": confidence,
        "evidence": [case_id],
        "provenance": "mock_reflection_v1",
        "version": 1,
        "status": "active",
    }
    validate_rule(rule)
    return rule


def extract_template(record: dict[str, Any]) -> list[dict[str, Any]]:
    f = record.get("features", {})
    case_id = str(record.get("case_id", "unknown"))
    rules: list[dict[str, Any]] = []

    hv = float(f.get("high_value_ratio", 0.0))
    hl = float(f.get("high_low_p_ratio", 1.0))
    pz = float(f.get("p_zero_ratio", 0.0))
    nom = float(f.get("n_over_m", 2.5))
    vcv = float(f.get("v_cv", 0.0))
    pm = float(f.get("p_mean", 0.2))
    dpm = float(f.get("delta_p_mean", 0.0))
    p90 = float(f.get("p90", 0.0))

    if hv > 0.30 and hl < 0.90:
        rules.append(
            _rule(
                {"high_value_ratio": ">0.30", "high_low_p_ratio": "<0.90"},
                {"type": "coverage_first", "params": {"high_value_quantile": 0.75}},
                "高价值目标占比高且可打性偏低时，先保证高价值目标至少一件武器",
                0.66,
                case_id,
            )
        )
    if pz > 0.45:
        rules.append(
            _rule(
                {"p_zero_ratio": ">0.45"},
                {"type": "coverage_first", "params": {"high_value_quantile": 0.75}},
                "P 稀疏时先覆盖高价值目标，再优化边际增益",
                0.60,
                case_id,
            )
        )
    if nom < 2.0:
        rules.append(
            _rule(
                {"n_over_m": "<2.00"},
                {"type": "high_value_boost", "params": {"factor": 1.15}},
                "武器/目标比偏低时提高高价值目标权重",
                0.62,
                case_id,
            )
        )
    if vcv > 0.80:
        rules.append(
            _rule(
                {"v_cv": ">0.80"},
                {"type": "high_value_boost", "params": {"factor": 1.20}},
                "目标价值差异大时优先高价值目标",
                0.64,
                case_id,
            )
        )
    if pm < 0.18:
        rules.append(
            _rule(
                {"p_mean": "<0.18"},
                {"type": "solver_budget", "params": {"restarts": 15, "local_passes": 5}},
                "整体概率偏低时增加搜索预算",
                0.55,
                case_id,
            )
        )
    if dpm < -0.05:
        rules.append(
            _rule(
                {"delta_p_mean": "<-0.05"},
                {"type": "row_downweight", "params": {"factor": 0.90}},
                "概率整体下降时降低低效武器行的排序权重",
                0.58,
                case_id,
            )
        )
    if hv > 0.40:
        rules.append(
            _rule(
                {"high_value_ratio": ">0.40"},
                {"type": "concentration_bonus", "params": {"bonus": 0.08}},
                "高价值目标占比高时允许集中多件武器",
                0.60,
                case_id,
            )
        )
    if hl < 0.70:
        rules.append(
            _rule(
                {"high_low_p_ratio": "<0.70"},
                {"type": "high_value_boost", "params": {"factor": 1.20}},
                "高价值目标明显更难打时提高其排序权重",
                0.62,
                case_id,
            )
        )
    if p90 > 0.70:
        rules.append(
            _rule(
                {"p90": ">0.70"},
                {"type": "tie_break_high_p", "params": {}},
                "存在高概率目标时同分优先高概率",
                0.52,
                case_id,
            )
        )

    # 去重
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rules:
        if r["rule_id"] not in seen:
            out.append(r)
            seen.add(r["rule_id"])
    return out


def extract_llm(
    record: dict[str, Any],
    action_focus: str = "all",
) -> list[dict[str, Any]]:
    """可选 LLM 抽取；失败返回空列表，由调用方回退模板。

    只做离线候选规则生成：调用方必须显式 use_llm=True；在线 pipeline 默认关闭。
    LLM 置信度封顶 0.65，避免把生成式输出当成强证据。

    action_focus="target" 时只接受 target_priority/row_priority，
    用于给 knowledge_lite/hybrid 提供目标级/武器级知识，而不是只生成 solver_budget。
    """
    action_focus = "target" if str(action_focus).lower() == "target" else "all"
    try:
        from llm_client import chat  # 延迟导入，无 LLM 环境时不影响模板路径
    except Exception:
        return []
    if action_focus == "target":
        allowed_actions = ["target_priority", "row_priority"]
        task = (
            "从反思记录中抽取可复用规则。本次只抽取目标级/武器级动作，"
            "因为 solver_budget 等全局参数对大规模 knowledge_lite 帮助有限。"
            "规则必须能由 P/v 特征判断，不能使用用例名、文件路径、目标编号、"
            "武器编号或时间；诊断/候选只作为线索，不能编造因果关系。只输出 JSON。"
        )
    else:
        allowed_actions = sorted(ALLOWED_ACTIONS)
        task = (
            "从反思记录中抽取可复用规则。规则必须能由 P/v 特征判断，"
            "不能使用用例名、文件路径、目标编号、武器编号或时间。"
            "诊断/候选只作为线索，不能编造记录中不存在的因果关系。只输出 JSON。"
        )
    prompt = {
        "task": task,
        "features": record.get("features", {}),
        "diagnosis": record.get("diagnosis", []),
        "candidates": record.get("candidates", []),
        "before_after": {
            "baseline": record.get("baseline"),
            "after": record.get("after"),
            "delta_E": record.get("delta_E"),
            "chosen": record.get("chosen"),
            "rules_effective": record.get("rules_effective", []),
            "rules_harmful": record.get("rules_harmful", []),
        },
        "allowed_condition_fields": sorted(CONDITION_FIELDS),
        "allowed_actions": allowed_actions,
        "action_guidance": {
            "target_priority": {
                "purpose": "按价值分位 + 列可打性选择目标并乘权重",
                "params": {
                    "value_quantile": "0-1",
                    "p_quantile": "0-1",
                    "p_side": "low|high",
                    "factor": "0.5-1.5",
                    "max_targets": "正整数",
                },
            },
            "row_priority": {
                "purpose": "按行均值/最大值选择武器行并改变行选择顺序",
                "params": {
                    "metric": "mean|max",
                    "quantile": "0-1",
                    "side": "low|high",
                    "factor": "0.5-1.5",
                    "max_rows": "正整数",
                },
            },
        },
        "output_schema": {
            "rules": [
                {
                    "condition": {"feature": ">0.3"},
                    "action": (
                        {"type": "target_priority",
                         "params": {"value_quantile": 0.6, "p_quantile": 0.5,
                                    "p_side": "high", "factor": 1.1,
                                    "max_targets": 30}}
                        if action_focus == "target" else
                        {"type": "coverage_first", "params": {}}
                    ),
                    "expected_effect": "…",
                    "confidence": 0.6,
                    "rationale": "为什么该条件支持该动作",
                }
            ]
        },
        "constraints": [
            "condition 只能使用 allowed_condition_fields",
            "action.type 只能使用 allowed_actions",
            "condition 值必须是 '>', '>=', '<', '<=', '==' 加数字",
            "confidence 不得超过 0.65",
            "最多输出 4 条",
        ],
    }
    try:
        text = chat(
            [
                {"role": "system", "content": "你是严谨的知识抽取器，只输出合法 JSON。"},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            timeout=120.0,
            max_tokens=8000,
        )
        if not text:
            return []
        # 兼容模型偶尔包裹 markdown code fence 的情况。
        text = str(text).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].lstrip()
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end < 0:
            return []
        payload = json.loads(text[start : end + 1])
    except Exception:
        return []

    out: list[dict[str, Any]] = []
    for item in payload.get("rules", [])[:4]:
        try:
            condition = item["condition"]
            action = item["action"]
            if not isinstance(condition, dict) or not isinstance(action, dict):
                continue
            action = _sanitize_llm_action(action)
            if action_focus == "target" and action["type"] not in {
                "target_priority", "row_priority"
            }:
                continue
            confidence = max(0.05, min(0.65, float(item.get("confidence", 0.5))))
            rule = {
                "rule_id": _rid(condition, action),
                "condition": condition,
                "action": action,
                "expected_effect": str(item.get("expected_effect", "LLM 抽取规则"))[:300],
                "confidence": confidence,
                "evidence": [str(record.get("case_id", "unknown"))],
                "provenance": LLM_PROVENANCE,
                "version": 1,
                "status": "active",
            }
            validate_rule(rule)
            out.append(rule)
        except Exception:
            continue
    return out


def extract_rules(record: dict[str, Any], use_llm: bool = False) -> list[dict[str, Any]]:
    rules = extract_template(record)
    if use_llm:
        rules.extend(extract_llm(record))
    # 去重，保留先出现的
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rules:
        if r["rule_id"] not in seen:
            out.append(r)
            seen.add(r["rule_id"])
    return out
