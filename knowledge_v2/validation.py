#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨场景规则验证：matched-only、base+rule、同算法/同预算。

用于替代旧的 llm_validate 逻辑，避免把“规则应用到所有 case”误当成
“规则在命中场景上的效果”。
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import features as feat
from knowledge_base import KnowledgeBase
from reflection import LLM_PROVENANCE, scope_matches
from retrieval import retrieve
from rethink import _run_candidate, load_baseline_profile

TARGET_TYPES = {"target_priority", "row_priority"}


@dataclass
class EvalConfig:
    algorithm: str = "ls"
    time_budget_s: float = 1.0
    seeds: tuple[int, ...] = (20261116,)
    max_local: int = 5
    deterministic: bool = True
    min_matched: int = 3
    non_inferiority_margin: float = 0.0
    max_harm: float = 0.01
    bootstrap_n: int = 500
    exclude_rule_ids: tuple[str, ...] = ()


@dataclass
class CaseRef:
    case_id: str
    P: list[list[float]]
    v: list[float]
    features: dict[str, float]
    regime: str = "nominal"
    family: str = ""
    profile: str = ""
    scale: str = ""
    p1_E: float | None = None

    @classmethod
    def from_pv(
        cls, P, v, case_id="unknown", family="", profile="",
        scale="", p1_E=None,
    ) -> "CaseRef":
        profile_data = load_baseline_profile()
        feats = feat.extract_features(P, v, profile_data)
        regime = feat.classify_regime(feats, profile_data)
        if not scale:
            scale = "small" if len(P) <= 100 else "large"
        return cls(
            case_id=case_id, P=P, v=v, features=feats, regime=regime,
            family=family, profile=profile, scale=scale, p1_E=p1_E,
        )


@dataclass
class RuleEval:
    rule_id: str
    verdict: str
    matched: int
    total: int
    mean_gain: float | None = None
    median_gain: float | None = None
    min_gain: float | None = None
    max_gain: float | None = None
    positive_rate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    gains: list[float] = field(default_factory=list)
    case_gains: dict[str, float] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "verdict": self.verdict,
            "matched": self.matched,
            "total": self.total,
            "mean_gain": None if self.mean_gain is None else round(self.mean_gain, 6),
            "median_gain": None if self.median_gain is None else round(self.median_gain, 6),
            "min_gain": None if self.min_gain is None else round(self.min_gain, 6),
            "max_gain": None if self.max_gain is None else round(self.max_gain, 6),
            "positive_rate": None if self.positive_rate is None else round(self.positive_rate, 4),
            "ci_low": None if self.ci_low is None else round(self.ci_low, 6),
            "ci_high": None if self.ci_high is None else round(self.ci_high, 6),
            "case_gains": {k: round(v, 6) for k, v in self.case_gains.items()},
            "error": self.error,
        }


def rule_matches(rule: dict[str, Any], features: dict[str, float]) -> bool:
    condition = rule.get("condition") or {}
    return bool(condition) and KnowledgeBase._matches(condition, features)


def base_rules_for_case(
    kb: KnowledgeBase,
    case: CaseRef,
    *,
    top_k: int = 12,
    reserved_non_llm: int = 8,
    scope_context: dict[str, Any] | None = None,
    exclude_rule_ids: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """按运行时同一检索路径取基础规则；排除 LLM 规则。

    与 rethink_solve 对齐：scalar 最多 8 条，target/row 全部保留。
    """
    context = retrieve(
        kb, case.features, top_k=top_k, regime=case.regime,
        reserved_non_llm=reserved_non_llm,
        scope_context=scope_context,
    )
    all_rules = context.get("rules", []) or []
    excluded = {str(x) for x in exclude_rule_ids}
    base = [
        r for r in all_rules
        if str(r.get("provenance") or "") != LLM_PROVENANCE
        and str(r.get("rule_id") or "") not in excluded
    ]
    target = [
        r for r in base
        if (r.get("action") or {}).get("type") in TARGET_TYPES
    ]
    scalar = [
        r for r in base
        if (r.get("action") or {}).get("type") not in TARGET_TYPES
    ]
    return scalar[:8] + target


def base_params_for_case(
    kb: KnowledgeBase, case: CaseRef, *, top_k: int = 12,
    scope_context: dict[str, Any] | None = None,
    exclude_rule_ids: tuple[str, ...] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rules = base_rules_for_case(
        kb, case, top_k=top_k, scope_context=scope_context,
        exclude_rule_ids=exclude_rule_ids,
    )
    return KnowledgeBase._merge_params(rules), rules


def _bootstrap_ci(values: Sequence[float], n: int = 500, seed: int = 20261116) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = []
    length = len(values)
    for _ in range(max(1, int(n))):
        means.append(statistics.fmean(rng.choices(values, k=length)))
    means.sort()
    lo = means[int(0.025 * (len(means) - 1))]
    hi = means[int(0.975 * (len(means) - 1))]
    return float(lo), float(hi)


def evaluate_rule(
    kb: KnowledgeBase,
    rule: dict[str, Any],
    cases: Sequence[CaseRef],
    config: EvalConfig | None = None,
) -> RuleEval:
    cfg = config or EvalConfig()
    total = len(cases)
    matched_cases = []
    for case in cases:
        if not rule_matches(rule, case.features):
            continue
        case_ctx = {
            "algorithms": cfg.algorithm,
            "regimes": case.regime,
            "scales": case.scale,
        }
        if scope_matches(rule.get("scope"), case_ctx):
            matched_cases.append(case)
    if not matched_cases:
        return RuleEval(
            rule_id=str(rule.get("rule_id") or ""),
            verdict="not_applicable", matched=0, total=total,
        )
    if len(matched_cases) < max(1, int(cfg.min_matched)):
        return RuleEval(
            rule_id=str(rule.get("rule_id") or ""),
            verdict="insufficient_evidence",
            matched=len(matched_cases), total=total,
        )

    gains: list[float] = []
    case_gains: dict[str, float] = {}
    errors: list[str] = []
    try:
        for case in matched_cases:
            case_ctx = {
                "algorithms": cfg.algorithm,
                "regimes": case.regime,
                "scales": case.scale,
            }
            base_params, base_rules = base_params_for_case(
                kb, case, scope_context=case_ctx,
                exclude_rule_ids=cfg.exclude_rule_ids,
            )
            # 两侧使用同一预算；_run_candidate 读取 params.time_budget。
            base_params = dict(base_params)
            base_params["time_budget"] = float(cfg.time_budget_s)
            cand_params = dict(KnowledgeBase._merge_params(base_rules + [rule]))
            cand_params["time_budget"] = float(cfg.time_budget_s)
            case_gain = 0.0
            for seed in cfg.seeds:
                E_base, _ = _run_candidate(
                    case.P, case.v, base_params, seed=seed,
                    max_local=cfg.max_local, do_local=True,
                    algorithm=cfg.algorithm,
                )
                E_cand, _ = _run_candidate(
                    case.P, case.v, cand_params, seed=seed,
                    max_local=cfg.max_local, do_local=True,
                    algorithm=cfg.algorithm,
                )
                case_gain += float(E_cand) - float(E_base)
            case_gain /= max(1, len(cfg.seeds))
            gains.append(case_gain)
            case_gains[case.case_id] = case_gain
    except Exception as exc:  # noqa: BLE001
        errors.append(repr(exc))
        return RuleEval(
            rule_id=str(rule.get("rule_id") or ""),
            verdict="error", matched=len(matched_cases), total=total,
            error="; ".join(errors),
        )

    mean_gain = statistics.fmean(gains)
    ci_low, ci_high = _bootstrap_ci(gains, cfg.bootstrap_n)
    positive_rate = sum(1 for x in gains if x > 1e-9) / len(gains)
    worst = min(gains)
    if (
        mean_gain >= 0.0
        and ci_low >= -float(cfg.non_inferiority_margin)
        and positive_rate >= 0.5
        and worst >= -float(cfg.max_harm)
    ):
        verdict = "pass"
    elif mean_gain < 0.0 and ci_high <= -float(cfg.non_inferiority_margin):
        verdict = "harmful"
    else:
        verdict = "inconclusive"
    return RuleEval(
        rule_id=str(rule.get("rule_id") or ""),
        verdict=verdict,
        matched=len(matched_cases),
        total=total,
        mean_gain=mean_gain,
        median_gain=statistics.median(gains),
        min_gain=worst,
        max_gain=max(gains),
        positive_rate=positive_rate,
        ci_low=ci_low,
        ci_high=ci_high,
        gains=gains,
        case_gains=case_gains,
    )


def split_cases(
    cases: Sequence[CaseRef], mode: str = "holdout", group_key: str = "profile",
) -> list[tuple[list[CaseRef], list[CaseRef]]]:
    """简单 split：holdout 按组留出 1 组；lopo 每组一次；loso 按 scale。"""
    groups: dict[str, list[CaseRef]] = {}
    for case in cases:
        key = str(getattr(case, group_key, "") or case.scale or case.regime)
        groups.setdefault(key, []).append(case)
    keys = sorted(groups)
    if len(keys) < 2:
        return [(list(cases), list(cases))]
    if mode == "holdout":
        test_key = keys[-1]
        train = [c for k in keys if k != test_key for c in groups[k]]
        return [(train, list(groups[test_key]))]
    if mode in {"lopo", "loso"}:
        out = []
        for key in keys:
            train = [c for k in keys if k != key for c in groups[k]]
            out.append((train, list(groups[key])))
        return out
    return [(list(cases), list(cases))]
