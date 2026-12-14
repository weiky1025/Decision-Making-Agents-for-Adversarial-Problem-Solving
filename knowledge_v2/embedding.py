#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2.5 轻量 embedding：确定性特征哈希，不依赖外部模型/向量库。

用途：
- 把规则文本（条件、动作、参数、预期效果）编码成稀疏哈希向量；
- 从谓词/图召回的种子规则出发，找语义相近规则，作为混合检索的一路；
- 结果只扩展候选，最终仍由真实 E 选优。

约束：
- 只用标准库；
- 哈希使用 hashlib，跨进程稳定；
- 不把 P/v 原始矩阵写入 embedding 表。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from typing import Any

MODEL = "hash-token-v1"
DIM = 128
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[一-鿿]+|\d+(?:\.\d+)?")
_CJK_RE = re.compile(r"^[一-鿿]+$")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for raw in _TOKEN_RE.findall(str(text or "")):
        if _CJK_RE.match(raw):
            # 中文用单字 + 二元组，避免依赖分词库。
            out.extend(raw)
            out.extend(raw[i:i + 2] for i in range(len(raw) - 1))
        else:
            out.append(raw.lower())
    return out


def embed_text(text: str, dim: int = DIM) -> list[float]:
    """带符号特征哈希；返回 L2 归一化向量。"""
    dim = max(8, int(dim))
    vec = [0.0] * dim
    for token in _tokens(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [x / norm for x in vec]
    return vec


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


def rule_text(rule: dict[str, Any]) -> str:
    """规则的可检索文本；不包含 rule_id/文件名/目标编号。"""
    condition = rule.get("condition") or {}
    action = rule.get("action") or {}
    params = action.get("params") or {}
    parts = [
        f"condition_{key}_{value}"
        for key, value in sorted(condition.items())
    ]
    parts.append(f"action_{action.get('type', 'unknown')}")
    parts.extend(
        f"param_{key}_{value}" for key, value in sorted(params.items())
    )
    parts.append(str(rule.get("expected_effect") or ""))
    return " ".join(parts)


def embed_rule(rule: dict[str, Any], dim: int = DIM) -> list[float]:
    return embed_text(rule_text(rule), dim=dim)


def _vector_version(kb: Any) -> int:
    try:
        row = kb.conn.execute(
            "SELECT value FROM kg_meta WHERE key='embedding_version'"
        ).fetchone()
        return int(row[0]) if row else 0
    except Exception:
        return 0


def embedding_version(kb: Any) -> int:
    return _vector_version(kb)


def _bump_version(kb: Any) -> int:
    value = _vector_version(kb) + 1
    kb.conn.execute(
        "INSERT INTO kg_meta(key, value) VALUES('embedding_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(value),),
    )
    return value


def build_rule_embeddings(kb: Any, reset: bool = True) -> dict[str, Any]:
    """为 active/latest 规则建立哈希向量；幂等。"""
    if getattr(kb, "read_only", False):
        return {"built": 0, "reason": "read_only"}
    rows = kb.conn.execute(
        "SELECT rule_id, condition_json, action_json, expected_effect "
        "FROM rules WHERE status='active' AND is_latest=1 ORDER BY rule_id"
    ).fetchall()
    if reset:
        kb.conn.execute(
            "DELETE FROM kg_embedding WHERE obj_type='rule' AND model=?", (MODEL,)
        )
    built = 0
    for row in rows:
        try:
            condition = json.loads(row["condition_json"] or "{}")
            action = json.loads(row["action_json"] or "{}")
        except (TypeError, ValueError):
            continue
        rule = {
            "condition": condition,
            "action": action,
            "expected_effect": row["expected_effect"] or "",
        }
        text = rule_text(rule)
        vec = embed_rule(rule)
        kb.conn.execute(
            "INSERT OR REPLACE INTO kg_embedding"
            "(obj_type, obj_id, model, dim, vector_json, text_hash, updated_at) "
            "VALUES('rule', ?, ?, ?, ?, ?, ?)",
            (
                str(row["rule_id"]),
                MODEL,
                DIM,
                json.dumps([round(x, 8) for x in vec], separators=(",", ":")),
                hashlib.sha1(text.encode("utf-8")).hexdigest(),
                _now(),
            ),
        )
        built += 1
    version = _bump_version(kb)
    kb.conn.commit()
    return {"built": built, "embedding_version": version, "model": MODEL, "dim": DIM}


def upsert_rule_embeddings(kb: Any, rule_ids: list[str]) -> int:
    """增量补齐指定规则的 embedding（规则新增/版本变化后调用）。"""
    if getattr(kb, "read_only", False) or not rule_ids:
        return 0
    built = 0
    for rid in sorted({str(x) for x in rule_ids if x}):
        row = kb.conn.execute(
            "SELECT rule_id, condition_json, action_json, expected_effect "
            "FROM rules WHERE rule_id=? AND status='active' AND is_latest=1",
            (rid,),
        ).fetchone()
        if row is None:
            continue
        try:
            rule = {
                "condition": json.loads(row["condition_json"] or "{}"),
                "action": json.loads(row["action_json"] or "{}"),
                "scope": json.loads(row["scope_json"] or "{}"),
                "expected_effect": row["expected_effect"] or "",
            }
        except (TypeError, ValueError):
            continue
        text = rule_text(rule)
        vec = embed_rule(rule)
        kb.conn.execute(
            "INSERT OR REPLACE INTO kg_embedding"
            "(obj_type, obj_id, model, dim, vector_json, text_hash, updated_at) "
            "VALUES('rule', ?, ?, ?, ?, ?, ?)",
            (
                rid,
                MODEL,
                DIM,
                json.dumps([round(x, 8) for x in vec], separators=(",", ":")),
                hashlib.sha1(text.encode("utf-8")).hexdigest(),
                _now(),
            ),
        )
        built += 1
    if built:
        _bump_version(kb)
        kb.conn.commit()
    return built


def _load_vectors(kb: Any) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    try:
        rows = kb.conn.execute(
            "SELECT obj_id, vector_json, dim FROM kg_embedding "
            "WHERE obj_type='rule' AND model=?",
            (MODEL,),
        ).fetchall()
    except Exception:
        return out
    for row in rows:
        try:
            vec = json.loads(row["vector_json"])
            if len(vec) == int(row["dim"]):
                out[str(row["obj_id"])] = [float(x) for x in vec]
        except (TypeError, ValueError):
            continue
    return out


def similar_rules(
    kb: Any,
    seed_rule_ids: list[str],
    *,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """从种子规则出发找 embedding 最近规则（排除种子/非 active）。"""
    seeds = [str(x) for x in seed_rule_ids if x]
    if not seeds or limit <= 0:
        return []
    vectors = _load_vectors(kb)
    if not vectors:
        return []
    seed_vecs = [vectors[rid] for rid in seeds if rid in vectors]
    if not seed_vecs:
        return []
    seed_set = set(seeds)
    scored: list[tuple[float, str]] = []
    for rid, vec in vectors.items():
        if rid in seed_set:
            continue
        score = max(cosine(seed, vec) for seed in seed_vecs)
        if score > 0.0:
            scored.append((score, rid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out: list[dict[str, Any]] = []
    for score, rid in scored[: max(0, int(limit))]:
        row = kb.conn.execute(
            "SELECT rule_id, condition_json, action_json, scope_json, expected_effect, "
            "confidence, evidence_count, provenance, status, is_latest "
            "FROM rules WHERE rule_id=?",
            (rid,),
        ).fetchone()
        if row is None or row["status"] != "active" or not row["is_latest"]:
            continue
        try:
            rule = {
                "rule_id": row["rule_id"],
                "condition": json.loads(row["condition_json"] or "{}"),
                "action": json.loads(row["action_json"] or "{}"),
                "scope": json.loads(row["scope_json"] or "{}"),
                "expected_effect": row["expected_effect"] or "",
                "confidence": float(row["confidence"] or 0.5),
                "evidence_count": int(row["evidence_count"] or 0),
                "provenance": str(row["provenance"] or ""),
                "status": row["status"],
                "is_latest": int(row["is_latest"]),
            }
        except (TypeError, ValueError):
            continue
        rule["embedding_score"] = round(float(score), 6)
        out.append(rule)
    return out


def stats(kb: Any) -> dict[str, Any]:
    try:
        row = kb.conn.execute(
            "SELECT COUNT(*) AS n, MIN(dim) AS dim FROM kg_embedding "
            "WHERE obj_type='rule' AND model=?",
            (MODEL,),
        ).fetchone()
        return {
            "rules": int(row["n"] or 0),
            "dim": int(row["dim"] or DIM),
            "model": MODEL,
            "version": _vector_version(kb),
        }
    except Exception:
        return {"rules": 0, "dim": DIM, "model": MODEL, "version": 0}
