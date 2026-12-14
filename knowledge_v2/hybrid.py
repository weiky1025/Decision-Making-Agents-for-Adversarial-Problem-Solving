#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V2.3 混合检索：谓词 + 相似案例 + 规则图 三路召回，RRF 融合，预算化上下文。

默认不启用；`rethink_solve(retrieval_mode="hybrid")` 时才走本模块。
最终仍由 WTA 求解器的真实 E 选优，混合检索只改变候选集合。
"""

from __future__ import annotations

import copy
import json
import math
from collections import OrderedDict
from typing import Any

import kg
try:  # V2.5 embedding 可选；缺表/缺文件时该通道为空。
    import embedding as embedding_mod
except Exception:  # pragma: no cover
    embedding_mod = None
from reflection import LLM_PROVENANCE, make_context, scope_matches
from retrieval import retrieve

_CACHE: "OrderedDict[tuple, dict[str, Any]]" = OrderedDict()
_CACHE_MAX = 128
_CACHE_STATS = {"hit": 0, "miss": 0}

# 相似案例只看尺度无关/比例型特征，避免 v_mean 等绝对量漂移。
_SIM_KEYS = (
    ("n_over_m", 2.5),
    ("p_mean", 0.217),
    ("p_zero_ratio", 0.47),
    ("v_cv", 0.57),
    ("high_value_ratio", 0.28),
    ("high_low_p_ratio", 0.75),
    ("delta_p_mean", 0.05),
)


def clear_cache() -> None:
    _CACHE.clear()
    _CACHE_STATS["hit"] = 0
    _CACHE_STATS["miss"] = 0


def cache_stats() -> dict[str, int]:
    return {"size": len(_CACHE), **_CACHE_STATS}


def _scaled_distance(a: dict[str, float], b: dict[str, float]) -> float:
    total = 0.0
    used = 0
    for key, scale in _SIM_KEYS:
        if key not in a or key not in b:
            continue
        denom = abs(float(scale)) or 1.0
        total += ((float(a[key]) - float(b[key])) / denom) ** 2
        used += 1
    if not used:
        return float("inf")
    return math.sqrt(total / used)


def _similarity(a: dict[str, float], b: dict[str, float]) -> float:
    dist = _scaled_distance(a, b)
    if math.isinf(dist):
        return 0.0
    return 1.0 / (1.0 + dist)


def similar_case_rules(
    kb: Any,
    features: dict[str, float],
    *,
    max_cases: int = 3,
    limit: int = 8,
    scope_context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """按特征相似度找历史案例，汇总这些案例里有效/使用过的规则。"""
    rows = kb.conn.execute(
        "SELECT * FROM experiences ORDER BY created_at DESC LIMIT 200"
    ).fetchall()
    cases: list[tuple[float, str, dict[str, Any]]] = []
    seen_cases: set[str] = set()
    for row in rows:
        # V2.7：同一 case 的重复评测只保留最新一条，避免相似案例被同一场景刷屏。
        keys = row.keys()
        case_key = str(row["case_hash"]) if (
            "case_hash" in keys and row["case_hash"]
        ) else str(row["case_id"] or row["exp_id"])
        if case_key in seen_cases:
            continue
        seen_cases.add(case_key)
        try:
            past = json.loads(row["features_json"] or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(past, dict) or not past:
            continue
        sim = _similarity(features, past)
        if sim <= 0:
            continue
        cases.append((sim, str(row["exp_id"]), row))
    cases.sort(key=lambda x: (-x[0], x[1]))
    cases = cases[: max(0, int(max_cases))]

    scores: dict[str, float] = {}
    provenance: dict[str, list[str]] = {}
    for sim, exp_id, row in cases:
        weight_by_rule: dict[str, float] = {}
        for ev in kb.conn.execute(
            "SELECT rule_id, supports FROM rule_evidence WHERE exp_id=?", (exp_id,)
        ).fetchall():
            support = int(ev["supports"] or 0)
            if support > 0:
                weight_by_rule[str(ev["rule_id"])] = 1.0
            elif support == 0:
                weight_by_rule[str(ev["rule_id"])] = 0.35
        try:
            record = json.loads(row["reflection_json"] or "{}")
        except (TypeError, ValueError):
            record = {}
        for rid in record.get("rules_used") or []:
            weight_by_rule.setdefault(str(rid), 0.35)
        for rid, w in weight_by_rule.items():
            scores[rid] = scores.get(rid, 0.0) + sim * w
            provenance.setdefault(rid, []).append(exp_id)

    out: list[dict[str, Any]] = []
    for rid, score in scores.items():
        rule = kb.get_rule(rid)
        if not rule or rule.get("status") != "active" or not rule.get("is_latest"):
            continue
        if not scope_matches(rule.get("scope"), scope_context):
            continue
        rule["case_score"] = round(score, 6)
        rule["case_exp_ids"] = provenance.get(rid, [])
        out.append(rule)
    out.sort(key=lambda r: (-float(r["case_score"]), str(r["rule_id"])))
    return out[: max(0, int(limit))]


def similar_experiences(
    kb: Any,
    features: dict[str, float],
    *,
    limit: int = 3,
    max_scan: int = 200,
) -> list[dict[str, Any]]:
    """V2.7：检索相似历史 case 的 outcome（MIRIX episodic retrieval 的只读版）。

    按尺度无关特征相似度排序；同一 ``case_hash`` 的重复评测只保留最新一条。
    只返回事实字段，供 Agent 判断「继续探索 vs 收尾」。
    """
    rows = kb.conn.execute(
        "SELECT * FROM experiences ORDER BY created_at DESC LIMIT ?",
        (max(1, int(max_scan)),),
    ).fetchall()
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        keys = row.keys()
        case_hash = str(row["case_hash"]) if (
            "case_hash" in keys and row["case_hash"]
        ) else ""
        case_key = case_hash or str(row["case_id"] or row["exp_id"])
        if case_key in seen:
            continue
        seen.add(case_key)
        try:
            past = json.loads(row["features_json"] or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(past, dict) or not past:
            continue
        sim = _similarity(features, past)
        if sim <= 0:
            continue
        try:
            record = json.loads(row["reflection_json"] or "{}")
        except (TypeError, ValueError):
            record = {}
        if not isinstance(record, dict):
            record = {}
        try:
            delta = float(row["delta_E"] or 0.0)
        except (TypeError, ValueError):
            delta = 0.0
        out.append({
            "exp_id": str(row["exp_id"]),
            "case_id": str(row["case_id"] or ""),
            "case_hash": case_hash,
            "similarity": round(float(sim), 4),
            "delta_E": round(delta, 6),
            "chosen": str(record.get("chosen") or ""),
            "regime": (str(row["regime"]) if "regime" in keys and row["regime"] else ""),
            "scale": (str(row["scale"]) if "scale" in keys and row["scale"] else ""),
            "rules_effective": list(record.get("rules_effective") or []),
        })
    out.sort(key=lambda r: (-float(r["similarity"]), -float(r["delta_E"]),
                            str(r["exp_id"])))
    return out[: max(0, int(limit))]


def _rrf(channels: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for channel in channels:
        seen: set[str] = set()
        for rank, rid in enumerate(channel, start=1):
            if rid in seen:
                continue
            seen.add(rid)
            scores[rid] = scores.get(rid, 0.0) + 1.0 / (k + rank)
    return scores


def retrieve_hybrid(
    kb: Any,
    features: dict[str, float],
    regime: str = "nominal",
    *,
    top_k: int = 8,
    max_cases: int = 3,
    graph_limit: int = 8,
    community_limit: int = 12,
    use_graph: bool = True,
    use_cases: bool = True,
    use_community: bool = True,
    use_embedding: bool = True,
    include_llm: bool = False,
    scope_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """谓词 + 图 + 相似案例 + 社区 + embedding 五路召回 + RRF。

    ``include_llm=False``（默认）时所有通道在截断前排除
    ``llm_extractor_v1``，避免离线 LLM 规则污染基础图/案例/社区/embedding
    候选；需要做 LLM 规则消融时显式传 True。
    """
    emb_version = (
        embedding_mod.embedding_version(kb)
        if embedding_mod is not None and use_embedding else 0
    )
    key = (
        str(getattr(kb, "path", "")),
        int(getattr(kb, "version", 0)),
        int(kg.graph_version(kb)),
        int(emb_version),
        top_k,
        max_cases,
        int(community_limit),
        bool(use_graph),
        bool(use_cases),
        bool(use_community),
        bool(use_embedding),
        bool(include_llm),
        regime,
        tuple(sorted((str(k), str(v)) for k, v in (scope_context or {}).items())),
        tuple(sorted((k, round(float(v), 6)) for k, v in features.items())),
    )
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        _CACHE_STATS["hit"] += 1
        return copy.deepcopy(cached)
    _CACHE_STATS["miss"] += 1

    base = retrieve(
        kb, features, top_k=top_k, regime=regime,
        reserved_non_llm=0 if include_llm else top_k,
        scope_context=scope_context,
    )
    base_rules = base.get("rules", []) or []
    if not include_llm:
        base_rules = [
            r for r in base_rules
            if str(r.get("provenance") or "") != LLM_PROVENANCE
        ]
    base_ids = [str(r.get("rule_id")) for r in base_rules]
    graph_rules = (
        kg.expand_rules(
            kb, base_ids, regime=regime, max_hops=2, limit=graph_limit,
            exclude_provenance=() if include_llm else (LLM_PROVENANCE,),
        )
        if use_graph and base_ids else []
    )
    graph_ids = [str(r.get("rule_id")) for r in graph_rules]
    case_rules = (
        similar_case_rules(
            kb, features, max_cases=max_cases,
            limit=graph_limit * 3 if not include_llm else graph_limit,
            scope_context=scope_context,
        )
        if use_cases else []
    )
    if not include_llm:
        case_rules = [
            r for r in case_rules
            if str(r.get("provenance") or "") != LLM_PROVENANCE
        ][:graph_limit]
    case_ids = [str(r.get("rule_id")) for r in case_rules]
    community_rules = (
        kg.expand_communities(
            kb, base_ids,
            limit=community_limit * 2 if not include_llm else community_limit,
            scope_context=scope_context,
        )
        if use_community and base_ids else []
    )
    if not include_llm:
        community_rules = [
            r for r in community_rules
            if str(r.get("provenance") or "") != LLM_PROVENANCE
        ][:community_limit]
    community_ids = [str(r.get("rule_id")) for r in community_rules]
    community_summaries = (
        kg.community_summaries(kb, base_ids, limit=4)
        if use_community and base_ids else []
    )
    embedding_rules = (
        embedding_mod.similar_rules(
            kb, base_ids,
            limit=graph_limit * 3 if not include_llm else graph_limit,
        )
        if use_embedding and embedding_mod is not None and base_ids else []
    )
    embedding_rules = [
        r for r in embedding_rules
        if scope_matches(r.get("scope"), scope_context)
    ]
    if not include_llm:
        embedding_rules = [
            r for r in embedding_rules
            if str(r.get("provenance") or "") != LLM_PROVENANCE
        ][:graph_limit]
    embedding_ids = [str(r.get("rule_id")) for r in embedding_rules]

    rrf = _rrf([base_ids, graph_ids, case_ids, community_ids, embedding_ids])
    rule_map: dict[str, dict[str, Any]] = {}
    for rule in base_rules + graph_rules + case_rules + community_rules + embedding_rules:
        rid = str(rule.get("rule_id"))
        rule_map.setdefault(rid, rule)
    for rid, rule in rule_map.items():
        success = kg._rule_success(kb.conn, rid)
        rule["hybrid_score"] = round(
            float(rrf.get(rid, 0.0))
            + 0.05 * float(rule.get("confidence") or 0.0)
            + 0.02 * float(success),
            6,
        )
    ranked = sorted(
        rule_map.values(),
        key=lambda r: (-float(r["hybrid_score"]), str(r["rule_id"])),
    )
    chosen = ranked[: max(0, int(top_k))]
    context = make_context(features, regime, chosen, kb._merge_params(chosen))
    known_base = set(base_ids)
    known_graph = set(graph_ids)
    known_case = set(case_ids)
    context["hybrid"] = {
        "channels": {
            "predicate": len(base_ids),
            "graph": len(graph_ids),
            "case": len(case_ids),
            "community": len(community_ids),
            "embedding": len(embedding_ids),
        },
        "predicate_rules": base_ids,
        "graph_rules": graph_ids,
        "case_rules": case_ids,
        "community_rules": community_ids,
        "community_summaries": community_summaries,
        "embedding_rules": embedding_ids,
        "graph_only_rules": [rid for rid in graph_ids if rid not in known_base],
        "case_only_rules": [
            rid for rid in case_ids if rid not in known_base and rid not in known_graph
        ],
        "community_only_rules": [
            rid for rid in community_ids
            if rid not in known_base and rid not in known_graph and rid not in known_case
        ],
        "embedding_only_rules": [
            rid for rid in embedding_ids
            if rid not in known_base and rid not in known_graph and rid not in known_case
            and rid not in set(community_ids)
        ],
        "selected": [str(r.get("rule_id")) for r in chosen],
        "rrf": {rid: round(v, 6) for rid, v in sorted(rrf.items())},
    }
    _CACHE[key] = copy.deepcopy(context)
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return context
