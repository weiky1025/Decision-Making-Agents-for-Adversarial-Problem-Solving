#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知识检索：条件谓词匹配 + 置信度/证据排序；可选 FTS 文本补充。

一次用例只调用一次，top-k 5—10；不调用 LLM。
"""

from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Any

from features import feature_fingerprint
from knowledge_base import KnowledgeBase

_CACHE: "OrderedDict[tuple, dict[str, Any]]" = OrderedDict()
_CACHE_MAX = 128
_STATS = {"hit": 0, "miss": 0}


def _cache_key(
    kb: KnowledgeBase,
    features: dict[str, float],
    top_k: int,
    regime: str,
    reserved_non_llm: int = 0,
    scope_context: dict[str, Any] | None = None,
    exclude_provenance: set[str] | None = None,
) -> tuple:
    feature_key = tuple(sorted((k, round(float(v), 6)) for k, v in features.items()))
    scope_key = tuple(sorted((str(k), str(v)) for k, v in (scope_context or {}).items()))
    return (
        str(kb.path),
        int(getattr(kb, "version", 0)),
        int(top_k),
        int(reserved_non_llm),
        regime,
        scope_key,
        tuple(sorted(str(x) for x in (exclude_provenance or ()))),
        feature_key,
    )


def clear_cache() -> None:
    _CACHE.clear()
    _STATS["hit"] = 0
    _STATS["miss"] = 0


def cache_stats() -> dict[str, int]:
    return {"size": len(_CACHE), **_STATS}


def retrieve(
    kb: KnowledgeBase,
    features: dict[str, float],
    top_k: int = 8,
    regime: str = "nominal",
    reserved_non_llm: int = 0,
    scope_context: dict[str, Any] | None = None,
    exclude_provenance: set[str] | None = None,
) -> dict[str, Any]:
    """返回 KnowledgeContext；带 KB 版本感知的进程内 LRU 缓存。

    reserved_non_llm > 0 时，按来源保留非 LLM 规则槽位，默认行为不变。
    scope_context 用于按算法/剖面/规模过滤规则。
    exclude_provenance 在截断前排除指定来源；用于把 consolidation 规则
    从 base 候选中隔离，避免新规则挤占旧规则槽位。
    """
    key = _cache_key(
        kb, features, top_k, regime, reserved_non_llm, scope_context,
        exclude_provenance,
    )
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        _STATS["hit"] += 1
        return copy.deepcopy(cached)

    _STATS["miss"] += 1
    context = kb.query(
        features, top_k=top_k, regime=regime,
        reserved_non_llm=reserved_non_llm,
        scope_context=scope_context,
        exclude_provenance=exclude_provenance,
    )
    # 条件匹配为空时，用态势词做一次轻量文本补充检索；不改变已有规则。
    if not context.get("rules"):
        try:
            ids = kb.search_text(regime, top_k=top_k)
        except Exception:
            ids = []
        if ids:
            # 直接按 id 取规则并合并参数；保持简单、可解释。
            rules = []
            from reflection import scope_matches  # 延迟导入避免循环

            for rid in ids:
                rule = kb.get_rule(rid)
                if (rule and rule.get("status") == "active"
                        and scope_matches(rule.get("scope"), scope_context)):
                    rule["score"] = 0.4
                    rules.append(rule)
            if rules:
                from reflection import make_context  # 延迟导入避免循环

                context = make_context(
                    features,
                    regime,
                    rules,
                    kb._merge_params(rules),  # 与 query 使用同一合并逻辑
                )
    context["feature_fingerprint"] = feature_fingerprint(features)
    _CACHE[key] = copy.deepcopy(context)
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return context
