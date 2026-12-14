#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
V2.1 KG-lite：确定性规则图（SQLite，同库，无 LLM、无 Neo4j）。

图只做两件事：
1. 把规则/动作/条件/场景/案例组织成可追溯的实体-关系视图；
2. 从谓词召回的种子规则出发，扩展出“同动作/同条件/同场景/曾共现”的候选规则。

最终是否采用仍由 WTA 求解器的真实 E 决定；图不直接产出答案。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sqlite3
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Iterable

from reflection import scope_matches

MODES = ("off", "shadow", "on")
_CACHE: "OrderedDict[tuple, list[dict[str, Any]]]" = OrderedDict()
_CACHE_MAX = 128
_STATS = {"hit": 0, "miss": 0}

# 允许从规则出发走到中间实体、再走回规则的边。
_ENTITY_RELS = ("HAS_ACTION", "REQUIRES", "APPLIES_TO", "MEMBER_OF")
# 关系权重：场景/共现比“同动作”更强，条件次之。
_REL_WEIGHT = {
    "CO_OCCURS_WITH": 1.0,
    "APPLIES_TO": 0.9,
    "REQUIRES": 0.7,
    "HAS_ACTION": 0.55,
    "MEMBER_OF": 0.6,
}


def normalize_mode(mode: str | None) -> str:
    value = str(mode or "off").strip().lower()
    return value if value in MODES else "off"


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _entity_id(etype: str, ekey: str) -> str:
    return f"{etype}:{ekey}"


def _edge_id(src: str, rel: str, dst: str, episode_id: str) -> str:
    raw = f"{src}|{rel}|{dst}|{episode_id}".encode("utf-8")
    return "E-" + hashlib.sha1(raw).hexdigest()[:16]


def clear_cache() -> None:
    _CACHE.clear()
    _STATS["hit"] = 0
    _STATS["miss"] = 0


def cache_stats() -> dict[str, int]:
    return {"size": len(_CACHE), **_STATS}


def _rows(conn: sqlite3.Connection, sql: str, params: Iterable[Any] = ()) -> list[dict[str, Any]]:
    cur = conn.execute(sql, tuple(params))
    cols = [d[0] for d in cur.description] if cur.description else []
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


def graph_version(kb: Any) -> int:
    try:
        row = kb.conn.execute("SELECT value FROM kg_meta WHERE key='kg_version'").fetchone()
        return int(row[0]) if row else 0
    except (sqlite3.OperationalError, TypeError, ValueError):
        return 0


def _set_graph_version(conn: sqlite3.Connection, value: int) -> None:
    conn.execute(
        "INSERT INTO kg_meta(key, value) VALUES('kg_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(int(value)),),
    )


def _bump_graph_version(conn: sqlite3.Connection) -> int:
    value = 0
    row = conn.execute("SELECT value FROM kg_meta WHERE key='kg_version'").fetchone()
    if row:
        try:
            value = int(row[0])
        except (TypeError, ValueError):
            value = 0
    value += 1
    _set_graph_version(conn, value)
    return value


def _upsert_entity(
    conn: sqlite3.Connection,
    etype: str,
    ekey: str,
    *,
    name: str | None = None,
    summary: str | None = None,
    meta: dict[str, Any] | None = None,
) -> str:
    entity_id = _entity_id(etype, ekey)
    now = _now()
    conn.execute(
        "INSERT INTO kg_entity(entity_id, etype, ekey, name, summary, meta_json, "
        "first_seen, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(entity_id) DO UPDATE SET "
        "name=COALESCE(excluded.name, kg_entity.name), "
        "summary=COALESCE(excluded.summary, kg_entity.summary), "
        "meta_json=excluded.meta_json, last_seen=excluded.last_seen",
        (
            entity_id,
            etype,
            ekey,
            name,
            summary,
            _canonical(meta or {}),
            now,
            now,
        ),
    )
    return entity_id


def _upsert_edge(
    conn: sqlite3.Connection,
    src: str,
    rel: str,
    dst: str,
    *,
    weight: float = 1.0,
    confidence: float = 0.5,
    evidence_count: int = 0,
    episode_id: str = "",
    meta: dict[str, Any] | None = None,
    t_valid: str | None = None,
) -> str:
    edge_id = _edge_id(src, rel, dst, episode_id)
    now = _now()
    conn.execute(
        "INSERT INTO kg_edge(edge_id, src_id, dst_id, rel, weight, confidence, "
        "evidence_count, t_valid, t_invalid, t_created, t_expired, episode_id, meta_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL, ?, ?) "
        "ON CONFLICT(edge_id) DO UPDATE SET "
        "weight=excluded.weight, confidence=excluded.confidence, "
        "evidence_count=excluded.evidence_count, "
        "t_valid=COALESCE(kg_edge.t_valid, excluded.t_valid), "
        "meta_json=excluded.meta_json",
        (
            edge_id,
            src,
            dst,
            rel,
            float(weight),
            float(confidence),
            int(evidence_count),
            str(t_valid or now),
            now,
            str(episode_id or ""),
            _canonical(meta or {}),
        ),
    )
    return edge_id


def _ensure_rule_entity(conn: sqlite3.Connection, rule_id: str) -> str:
    row = conn.execute(
        "SELECT rule_id, rule_uid, action_json, expected_effect, version, status, "
        "is_latest, confidence, evidence_count FROM rules WHERE rule_id=?",
        (rule_id,),
    ).fetchone()
    if row is None:
        return _upsert_entity(
            conn, "rule", rule_id, name=rule_id, summary="missing rule",
            meta={"rule_id": rule_id, "missing": True},
        )
    try:
        action = json.loads(row[2] or "{}")
    except (TypeError, ValueError):
        action = {}
    return _upsert_entity(
        conn,
        "rule",
        rule_id,
        name=row[3] or rule_id,
        summary=row[3] or rule_id,
        meta={
            "rule_id": rule_id,
            "rule_uid": row[1],
            "action_type": action.get("type"),
            "version": row[4],
            "status": row[5],
            "is_latest": row[6],
            "confidence": row[7],
            "evidence_count": row[8],
        },
    )


def _action_of(rule_row: dict[str, Any]) -> str:
    try:
        action = json.loads(rule_row.get("action_json") or "{}")
    except (TypeError, ValueError):
        action = {}
    return str(action.get("type") or "unknown")


def _condition_keys(rule_row: dict[str, Any]) -> list[str]:
    try:
        condition = json.loads(rule_row.get("condition_json") or "{}")
    except (TypeError, ValueError):
        condition = {}
    return sorted(str(k) for k in condition)


def _rule_success(conn: sqlite3.Connection, rule_id: str) -> float:
    row = conn.execute(
        "SELECT "
        "SUM(CASE WHEN supports=1 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN supports=-1 THEN 1 ELSE 0 END), COUNT(*) "
        "FROM rule_evidence WHERE rule_id=?",
        (rule_id,),
    ).fetchone()
    if not row or not row[2]:
        return 0.5
    pos = int(row[0] or 0)
    neg = int(row[1] or 0)
    return (pos + 0.5) / (pos + neg + 1.0)


def _rule_confidence(conn: sqlite3.Connection, rule_id: str) -> float:
    row = conn.execute("SELECT confidence FROM rules WHERE rule_id=?", (rule_id,)).fetchone()
    try:
        return max(0.0, min(1.0, float(row[0]))) if row else 0.5
    except (TypeError, ValueError):
        return 0.5


def _add_conflict_edges(conn: sqlite3.Connection, rule_ids: Iterable[str]) -> None:
    ids = sorted({str(x) for x in rule_ids if x})
    if not ids:
        return
    placeholders = ",".join("?" for _ in ids)
    rows = _rows(
        conn,
        f"SELECT rule_a, rule_b FROM conflicts "
        f"WHERE rule_a IN ({placeholders}) OR rule_b IN ({placeholders})",
        ids + ids,
    )
    for row in rows:
        a = f"rule:{row['rule_a']}"
        b = f"rule:{row['rule_b']}"
        _ensure_rule_entity(conn, row["rule_a"])
        _ensure_rule_entity(conn, row["rule_b"])
        _upsert_edge(conn, a, "CONFLICTS_WITH", b, weight=1.0, confidence=1.0)


def _add_supersedes_edges(conn: sqlite3.Connection, rule_ids: Iterable[str]) -> None:
    ids = sorted({str(x) for x in rule_ids if x})
    if not ids:
        return
    placeholders = ",".join("?" for _ in ids)
    rows = _rows(
        conn,
        f"SELECT rule_id, supersedes FROM rules "
        f"WHERE supersedes IS NOT NULL AND rule_id IN ({placeholders})",
        ids,
    )
    for row in rows:
        old = str(row["supersedes"])
        _ensure_rule_entity(conn, row["rule_id"])
        _ensure_rule_entity(conn, old)
        _upsert_edge(
            conn, f"rule:{row['rule_id']}", "SUPERSEDES", f"rule:{old}",
            weight=1.0, confidence=1.0,
        )


def _update_from_record(
    conn: sqlite3.Connection,
    exp_id: str,
    record: dict[str, Any],
    *,
    bump: bool = False,
) -> None:
    """把一条反思记录写进图；record 需含 features/rules_used 等字段。"""
    from features import classify_regime  # 延迟导入，避免模块循环

    features = record.get("features") or {}
    try:
        regime = classify_regime({k: float(v) for k, v in features.items()})
    except (TypeError, ValueError):
        regime = "nominal"

    baseline = record.get("baseline") or {}
    after = record.get("after") or {}
    episode = _upsert_entity(
        conn,
        "episode",
        exp_id,
        name=str(record.get("case_id") or exp_id),
        summary=f"E1={baseline.get('E', 0.0)} E2={after.get('E', 0.0)}",
        meta={"exp_id": exp_id, "delta_E": record.get("delta_E", 0.0)},
    )
    regime_entity = _upsert_entity(conn, "regime", regime, name=regime)
    _upsert_edge(conn, episode, "HAS_REGIME", regime_entity, weight=1.0, confidence=1.0,
                 episode_id=exp_id)

    used = [str(x) for x in (record.get("rules_used") or [])]
    evidence = {
        str(row["rule_id"]): int(row["supports"] if row["supports"] is not None else 0)
        for row in _rows(conn, "SELECT rule_id, supports FROM rule_evidence WHERE exp_id=?", (exp_id,))
    }
    involved = sorted(set(used) | set(evidence))
    for rid in involved:
        rule_entity = _ensure_rule_entity(conn, rid)
        _upsert_edge(conn, rule_entity, "APPLIES_TO", regime_entity,
                     weight=1.0, confidence=_rule_success(conn, rid))
        _upsert_edge(conn, rule_entity, "DERIVED_FROM", episode,
                     weight=1.0, confidence=1.0, episode_id=exp_id)
        support = evidence.get(rid, 0)
        if support > 0:
            _upsert_edge(conn, rule_entity, "IMPROVES_ON", episode,
                         weight=abs(float(record.get("delta_E", 0.0))) or 1.0,
                         confidence=1.0, episode_id=exp_id)
        elif support < 0:
            _upsert_edge(conn, rule_entity, "HARMS", episode,
                         weight=abs(float(record.get("delta_E", 0.0))) or 1.0,
                         confidence=1.0, episode_id=exp_id)

    # 同一次胜出候选里的规则组合：记录共现，供后续扩展。
    for i in range(len(used)):
        for j in range(i + 1, len(used)):
            a, b = sorted((used[i], used[j]))
            if a == b:
                continue
            _ensure_rule_entity(conn, a)
            _ensure_rule_entity(conn, b)
            _upsert_edge(
                conn, f"rule:{a}", "CO_OCCURS_WITH", f"rule:{b}",
                weight=1.0,
                confidence=1.0 if float(record.get("delta_E", 0.0)) > 0 else 0.3,
                episode_id=exp_id,
            )

    _add_conflict_edges(conn, involved)
    _add_supersedes_edges(conn, involved)
    if bump:
        _bump_graph_version(conn)


def build_graph(kb: Any, reset: bool = True) -> dict[str, Any]:
    """从现有规则/证据/冲突构建确定性图；幂等，可重复执行。"""
    if getattr(kb, "read_only", False):
        raise RuntimeError("read-only KB cannot build graph")
    conn = kb.conn
    if not _table_exists(conn, "kg_entity") or not _table_exists(conn, "kg_edge"):
        raise RuntimeError("KG tables missing; reopen KB writable to apply schema.sql")

    if reset:
        conn.execute("DELETE FROM kg_edge")
        conn.execute("DELETE FROM kg_entity")

    rule_rows = _rows(
        conn,
        "SELECT rule_id, rule_uid, condition_json, action_json, expected_effect, "
        "confidence, version, status, supersedes, is_latest, evidence_count FROM rules",
    )
    for rule in rule_rows:
        rid = str(rule["rule_id"])
        rule_entity = _ensure_rule_entity(conn, rid)
        action = _action_of(rule)
        action_entity = _upsert_entity(conn, "action", action, name=action)
        _upsert_edge(conn, rule_entity, "HAS_ACTION", action_entity,
                     weight=1.0, confidence=1.0)
        for key in _condition_keys(rule):
            feature_entity = _upsert_entity(conn, "feature", key, name=key)
            _upsert_edge(conn, rule_entity, "REQUIRES", feature_entity,
                         weight=1.0, confidence=1.0)

    # 规则级关系：冲突与版本替代。
    for row in _rows(conn, "SELECT rule_a, rule_b FROM conflicts"):
        _add_conflict_edges(conn, [row["rule_a"], row["rule_b"]])
    for row in _rows(conn, "SELECT rule_id FROM rules WHERE supersedes IS NOT NULL"):
        _add_supersedes_edges(conn, [row["rule_id"]])

    # 经验回填：episode/regime/证据边/共现边。
    exp_rows = _rows(
        conn,
        "SELECT exp_id, case_id, features_json, reflection_json, baseline_E, "
        "after_E, delta_E FROM experiences",
    )
    for exp in exp_rows:
        try:
            record = json.loads(exp.get("reflection_json") or "{}")
        except (TypeError, ValueError):
            record = {}
        if not record:
            record = {
                "case_id": exp.get("case_id"),
                "features": json.loads(exp.get("features_json") or "{}"),
                "baseline": {"E": exp.get("baseline_E") or 0.0},
                "after": {"E": exp.get("after_E") or 0.0},
                "delta_E": exp.get("delta_E") or 0.0,
                "rules_used": [],
            }
        _update_from_record(conn, str(exp["exp_id"]), record, bump=False)

    _bump_graph_version(conn)
    conn.commit()
    # V2.5：图构建完成后同步社区层与规则 embedding；失败不影响主图。
    try:
        build_communities(kb, reset=True)
    except Exception:
        pass
    try:
        import embedding  # 延迟导入，避免与 KG 模块循环
        embedding.build_rule_embeddings(kb, reset=True)
    except Exception:
        pass
    clear_cache()
    return graph_stats(kb)


def update_from_experience(kb: Any, exp_id: str, record: dict[str, Any]) -> dict[str, Any]:
    """运行时增量更新图；只写增量边，不重建全图。"""
    if getattr(kb, "read_only", False):
        return {"updated": False, "reason": "read_only"}
    conn = kb.conn
    if not _table_exists(conn, "kg_entity") or not _table_exists(conn, "kg_edge"):
        return {"updated": False, "reason": "kg_tables_missing"}
    _update_from_record(conn, str(exp_id), record, bump=True)
    conn.commit()
    # V2.5：把本次涉及的规则补进 embedding；社区层由离线 build 重建。
    try:
        import embedding
        involved = set(str(x) for x in (record.get("rules_used") or []))
        trace = record.get("trace") or {}
        involved.update(str(x) for x in (trace.get("new_rules") or []))
        if involved:
            embedding.upsert_rule_embeddings(kb, sorted(involved))
    except Exception:
        pass
    clear_cache()
    return {"updated": True, "kg_version": graph_version(kb)}


def graph_stats(kb: Any) -> dict[str, Any]:
    conn = kb.conn
    try:
        entities = _rows(conn, "SELECT etype, COUNT(*) AS n FROM kg_entity GROUP BY etype")
        edges = _rows(conn, "SELECT rel, COUNT(*) AS n FROM kg_edge GROUP BY rel")
        return {
            "entities": {row["etype"]: int(row["n"]) for row in entities},
            "edges": {row["rel"]: int(row["n"]) for row in edges},
            "entity_total": sum(int(row["n"]) for row in entities),
            "edge_total": sum(int(row["n"]) for row in edges),
            "kg_version": graph_version(kb),
        }
    except sqlite3.OperationalError:
        return {"entities": {}, "edges": {}, "entity_total": 0, "edge_total": 0, "kg_version": 0}


# ---------------------------------------------------------------------------
# V2.5：Zep 风格社区层（规则图上的确定性社区，不引入图数据库）
# ---------------------------------------------------------------------------

def _add_pair(
    weights: dict[tuple[str, str], float],
    a: str,
    b: str,
    weight: float,
    cap: float = 2.0,
) -> None:
    if not a or not b or a == b:
        return
    pair = tuple(sorted((str(a), str(b))))
    weights[pair] = min(cap, weights.get(pair, 0.0) + float(weight))


def _community_adjacency(conn: sqlite3.Connection) -> tuple[list[str], dict[str, dict[str, float]]]:
    """从静态图/规则属性构造规则-规则带权邻接；确定性、无随机。"""
    rule_rows = _rows(
        conn,
        "SELECT rule_id, condition_json, action_json, confidence "
        "FROM rules WHERE status='active' AND is_latest=1 ORDER BY rule_id",
    )
    rule_ids = [str(r["rule_id"]) for r in rule_rows]
    weights: dict[tuple[str, str], float] = {}

    # 1) 运行时共现（同一候选里一起胜出），按置信度聚合。
    try:
        for row in _rows(
            conn,
            "SELECT src_id, dst_id, confidence FROM kg_edge "
            "WHERE rel='CO_OCCURS_WITH' AND (t_invalid IS NULL OR t_invalid='')",
        ):
            a = str(row["src_id"])
            b = str(row["dst_id"])
            if a.startswith("rule:") and b.startswith("rule:"):
                _add_pair(weights, a.split(":", 1)[1], b.split(":", 1)[1],
                          max(0.3, float(row["confidence"] or 0.5)), cap=1.0)
    except sqlite3.OperationalError:
        pass

    # 2) 同动作 / 同条件特征：规则语义块的静态连接。
    action_groups: dict[str, list[str]] = {}
    feature_groups: dict[str, list[str]] = {}
    for row in rule_rows:
        rid = str(row["rule_id"])
        try:
            action = json.loads(row["action_json"] or "{}")
            condition = json.loads(row["condition_json"] or "{}")
        except (TypeError, ValueError):
            continue
        action_groups.setdefault(str(action.get("type") or "unknown"), []).append(rid)
        for key in condition:
            feature_groups.setdefault(str(key), []).append(rid)
    for members in action_groups.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                _add_pair(weights, members[i], members[j], 0.55)
    for members in feature_groups.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                _add_pair(weights, members[i], members[j], 0.70)

    # 3) 同态势（需要经验回填后的 APPLIES_TO 边）。
    try:
        regime_groups: dict[str, list[str]] = {}
        for row in _rows(
            conn,
            "SELECT src_id, dst_id FROM kg_edge WHERE rel='APPLIES_TO' "
            "AND src_id LIKE 'rule:%' AND dst_id LIKE 'regime:%' "
            "AND (t_invalid IS NULL OR t_invalid='')",
        ):
            rid = str(row["src_id"]).split(":", 1)[1]
            regime_groups.setdefault(str(row["dst_id"]), []).append(rid)
        for members in regime_groups.values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    _add_pair(weights, members[i], members[j], 0.90)
    except sqlite3.OperationalError:
        pass

    adj: dict[str, dict[str, float]] = {rid: {} for rid in rule_ids}
    for (a, b), w in weights.items():
        if a in adj and b in adj and w > 0:
            adj[a][b] = w
            adj[b][a] = w
    return rule_ids, adj


def _label_propagation(
    nodes: list[str],
    adj: dict[str, dict[str, float]],
    max_iter: int = 8,
) -> dict[str, str]:
    """确定性异步标签传播；按 rule_id 排序，避免 Python 哈希顺序漂移。"""
    labels = {node: node for node in nodes}
    for _ in range(max(1, int(max_iter))):
        changed = False
        for node in sorted(nodes):
            scores: dict[str, float] = {}
            for neighbor, weight in adj.get(node, {}).items():
                label = labels.get(neighbor, neighbor)
                scores[label] = scores.get(label, 0.0) + float(weight)
            if not scores:
                continue
            best = max(scores.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if best != labels[node]:
                labels[node] = best
                changed = True
        if not changed:
            break
    return labels


def build_communities(kb: Any, reset: bool = True) -> dict[str, Any]:
    """构建确定性规则社区：rule --MEMBER_OF--> community。

    社区是同一动作/条件/态势/共现关系上的连通块，用于候选扩展与解释；
    不改变规则本身，也不直接参与打分。
    """
    if getattr(kb, "read_only", False):
        return {"communities": 0, "members": 0, "reason": "read_only"}
    conn = kb.conn
    if not _table_exists(conn, "kg_entity") or not _table_exists(conn, "kg_edge"):
        return {"communities": 0, "members": 0, "reason": "kg_tables_missing"}
    if reset:
        conn.execute(
            "DELETE FROM kg_edge WHERE src_id LIKE 'community:%' OR dst_id LIKE 'community:%'"
        )
        conn.execute("DELETE FROM kg_entity WHERE etype='community'")
    nodes, adj = _community_adjacency(conn)
    if not nodes:
        conn.commit()
        return {"communities": 0, "members": 0, "kg_version": graph_version(kb)}
    labels = _label_propagation(nodes, adj)
    groups: dict[str, list[str]] = {}
    for rid, label in labels.items():
        groups.setdefault(label, []).append(rid)

    rule_meta: dict[str, dict[str, Any]] = {}
    for row in _rows(
        conn,
        "SELECT rule_id, action_json, condition_json, confidence FROM rules "
        "WHERE status='active' AND is_latest=1",
    ):
        try:
            action = json.loads(row["action_json"] or "{}")
            condition = json.loads(row["condition_json"] or "{}")
        except (TypeError, ValueError):
            action, condition = {}, {}
        rule_meta[str(row["rule_id"])] = {
            "action": str(action.get("type") or "unknown"),
            "features": sorted(str(k) for k in condition),
            "confidence": float(row["confidence"] or 0.5),
        }

    communities = 0
    members_total = 0
    for members in groups.values():
        members = sorted(members)
        digest = hashlib.sha1(",".join(members).encode("utf-8")).hexdigest()[:10]
        cid = f"C-{digest}"
        actions: dict[str, int] = {}
        features: dict[str, int] = {}
        confs: list[float] = []
        for rid in members:
            meta = rule_meta.get(rid, {})
            actions[meta.get("action", "unknown")] = actions.get(meta.get("action", "unknown"), 0) + 1
            for key in meta.get("features", []):
                features[key] = features.get(key, 0) + 1
            confs.append(float(meta.get("confidence", 0.5)))
        summary = (
            f"size={len(members)}; "
            f"actions={','.join(f'{k}:{v}' for k, v in sorted(actions.items()))}; "
            f"features={','.join(f'{k}:{v}' for k, v in sorted(features.items())[:8])}"
        )
        community = _upsert_entity(
            conn,
            "community",
            cid,
            name=cid,
            summary=summary,
            meta={
                "size": len(members),
                "actions": actions,
                "features": features,
                "avg_confidence": round(sum(confs) / max(1, len(confs)), 6),
                "members": members,
            },
        )
        for rid in members:
            _upsert_edge(
                conn,
                f"rule:{rid}",
                "MEMBER_OF",
                community,
                weight=1.0,
                confidence=1.0,
                meta={"community_id": cid},
            )
            members_total += 1
        communities += 1
    _bump_graph_version(conn)
    conn.commit()
    clear_cache()
    return {"communities": communities, "members": members_total, "kg_version": graph_version(kb)}


def community_stats(kb: Any) -> dict[str, Any]:
    conn = kb.conn
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM kg_entity WHERE etype='community'"
        ).fetchone()[0]
        members = conn.execute(
            "SELECT COUNT(*) FROM kg_edge WHERE rel='MEMBER_OF' "
            "AND (t_invalid IS NULL OR t_invalid='')"
        ).fetchone()[0]
        rows = _rows(
            conn,
            "SELECT entity_id, summary, meta_json FROM kg_entity "
            "WHERE etype='community' ORDER BY entity_id",
        )
        sizes = []
        for row in rows:
            try:
                sizes.append(int(json.loads(row["meta_json"] or "{}").get("size", 0)))
            except (TypeError, ValueError):
                sizes.append(0)
        return {
            "communities": int(total),
            "members": int(members),
            "avg_size": round(sum(sizes) / max(1, len(sizes)), 3),
            "max_size": max(sizes) if sizes else 0,
        }
    except sqlite3.OperationalError:
        return {"communities": 0, "members": 0, "avg_size": 0, "max_size": 0}


def communities_for_rule(kb: Any, rule_id: str) -> list[dict[str, Any]]:
    conn = kb.conn
    try:
        rows = _rows(
            conn,
            "SELECT dst_id FROM kg_edge WHERE src_id=? AND rel='MEMBER_OF' "
            "AND (t_invalid IS NULL OR t_invalid='')",
            (f"rule:{rule_id}",),
        )
        out = []
        for row in rows:
            ent = conn.execute(
                "SELECT entity_id, summary, meta_json FROM kg_entity WHERE entity_id=?",
                (row["dst_id"],),
            ).fetchone()
            if ent:
                out.append({
                    "community_id": str(ent["entity_id"]).split(":", 1)[1],
                    "summary": ent["summary"],
                    "meta": json.loads(ent["meta_json"] or "{}"),
                })
        return out
    except sqlite3.OperationalError:
        return []


def community_summaries(
    kb: Any,
    seed_rule_ids: Iterable[str],
    limit: int = 4,
) -> list[dict[str, Any]]:
    """返回种子规则所在社区的摘要（Zep 风格社区摘要的可解释视图）。"""
    seeds = [str(x) for x in seed_rule_ids if x]
    if not seeds or limit <= 0:
        return []
    conn = kb.conn
    try:
        placeholders = ",".join("?" for _ in seeds)
        rows = _rows(
            conn,
            f"SELECT DISTINCT dst_id FROM kg_edge WHERE rel='MEMBER_OF' "
            f"AND src_id IN ({placeholders}) AND (t_invalid IS NULL OR t_invalid='') "
            f"ORDER BY dst_id",
            [f"rule:{x}" for x in seeds],
        )
        out = []
        for row in rows[: max(0, int(limit))]:
            ent = conn.execute(
                "SELECT entity_id, name, summary, meta_json FROM kg_entity WHERE entity_id=?",
                (row["dst_id"],),
            ).fetchone()
            if ent is None:
                continue
            try:
                meta = json.loads(ent["meta_json"] or "{}")
            except (TypeError, ValueError):
                meta = {}
            out.append({
                "community_id": str(ent["entity_id"]).split(":", 1)[1],
                "name": ent["name"],
                "summary": ent["summary"],
                "meta": meta,
            })
        return out
    except sqlite3.OperationalError:
        return []


def expand_communities(
    kb: Any,
    seed_rule_ids: Iterable[str],
    limit: int = 8,
    scope_context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """从种子规则所在社区召回其他规则；用于混合检索的社区通道。"""
    seeds = [str(x) for x in seed_rule_ids if x]
    if not seeds or limit <= 0:
        return []
    conn = kb.conn
    seed_set = set(seeds)
    try:
        placeholders = ",".join("?" for _ in seeds)
        communities = {
            str(r["dst_id"])
            for r in _rows(
                conn,
                f"SELECT dst_id FROM kg_edge WHERE rel='MEMBER_OF' "
                f"AND src_id IN ({placeholders}) AND (t_invalid IS NULL OR t_invalid='')",
                [f"rule:{x}" for x in seeds],
            )
        }
        if not communities:
            return []
        cp = ",".join("?" for _ in communities)
        member_rows = _rows(
            conn,
            f"SELECT src_id, dst_id FROM kg_edge WHERE rel='MEMBER_OF' "
            f"AND dst_id IN ({cp}) AND (t_invalid IS NULL OR t_invalid='')",
            sorted(communities),
        )
        scores: dict[str, float] = {}
        community_of: dict[str, str] = {}
        for row in member_rows:
            rid = str(row["src_id"]).split(":", 1)[1]
            if rid in seed_set:
                continue
            cid = str(row["dst_id"])
            size_row = conn.execute(
                "SELECT meta_json FROM kg_entity WHERE entity_id=?", (cid,)
            ).fetchone()
            try:
                size = max(1, int(json.loads(size_row["meta_json"] or "{}").get("size", 1)))
            except (TypeError, ValueError):
                size = 1
            scores[rid] = scores.get(rid, 0.0) + 1.0 / math.sqrt(size)
            community_of.setdefault(rid, cid)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: max(limit * 4, limit)]
        out = []
        for rid, score in ranked:
            rule = _active_rule(conn, rid)
            if rule is None:
                continue
            if not scope_matches(rule.get("scope"), scope_context):
                continue
            rule["community_score"] = round(float(score), 6)
            rule["community_id"] = community_of.get(rid, "")
            out.append(rule)
        out.sort(key=lambda r: (-float(r["community_score"]), str(r["rule_id"])))
        return out[: int(limit)]
    except sqlite3.OperationalError:
        return []


def _active_rule(conn: sqlite3.Connection, rule_id: str) -> dict[str, Any] | None:
    rows = _rows(
        conn,
        "SELECT rule_id, rule_uid, condition_json, action_json, scope_json, "
        "expected_effect, confidence, provenance, version, status, supersedes, "
        "is_latest, evidence_count, created_at, updated_at FROM rules "
        "WHERE rule_id=? AND status='active' AND is_latest=1",
        (rule_id,),
    )
    if not rows:
        return None
    rule = rows[0]
    try:
        rule["condition"] = json.loads(rule.get("condition_json") or "{}")
    except (TypeError, ValueError):
        rule["condition"] = {}
    try:
        rule["action"] = json.loads(rule.get("action_json") or "{}")
    except (TypeError, ValueError):
        rule["action"] = {}
    try:
        rule["scope"] = json.loads(rule.get("scope_json") or "{}")
    except (TypeError, ValueError):
        rule["scope"] = {}
    rule["score"] = float(rule.get("confidence") or 0.0)
    return rule


def _degree(conn: sqlite3.Connection, entity_id: str, rel: str) -> int:
    row = conn.execute(
        "SELECT COUNT(*) FROM kg_edge WHERE rel=? AND (src_id=? OR dst_id=?) "
        "AND (t_invalid IS NULL OR t_invalid='')",
        (rel, entity_id, entity_id),
    ).fetchone()
    return int(row[0]) if row else 1


def _conflicts_with(conn: sqlite3.Connection, seed_ids: set[str], candidate: str) -> bool:
    if not seed_ids:
        return False
    placeholders = ",".join("?" for _ in seed_ids)
    seeds = [f"rule:{x}" for x in sorted(seed_ids)]
    row = conn.execute(
        f"SELECT 1 FROM kg_edge WHERE rel='CONFLICTS_WITH' "
        f"AND (t_invalid IS NULL OR t_invalid='') AND "
        f"((src_id=? AND dst_id IN ({placeholders})) OR "
        f"(dst_id=? AND src_id IN ({placeholders}))) LIMIT 1",
        [candidate] + seeds + [candidate] + seeds,
    ).fetchone()
    return row is not None


def _cache_key(
    kb: Any,
    version: int,
    regime: str,
    seed_ids: list[str],
    max_hops: int,
    limit: int,
    exclude_provenance: tuple[str, ...] = (),
    scope_context: tuple[tuple[str, str], ...] = (),
) -> tuple:
    return (
        str(getattr(kb, "path", "")),
        int(version),
        str(regime),
        tuple(sorted(seed_ids)),
        int(max_hops),
        int(limit),
        tuple(sorted(exclude_provenance)),
        scope_context,
    )


def expand_rules(
    kb: Any,
    seed_rule_ids: Iterable[str],
    regime: str = "nominal",
    max_hops: int = 2,
    limit: int = 8,
    exclude_provenance: Iterable[str] = (),
    scope_context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """从种子规则出发做 1—2 跳扩展；返回 active/latest 的规则字典。

    ``exclude_provenance`` 在**截断之前**过滤指定来源的规则（例如
    ``llm_extractor_v1``），避免离线 LLM 规则挤掉基础 seed。默认空集合，
    保持原有图扩展行为不变。
    """
    seeds = [str(x) for x in seed_rule_ids if x]
    if not seeds or limit <= 0:
        return []
    excluded = {
        str(x).strip() for x in exclude_provenance
        if str(x).strip()
    }
    version = graph_version(kb)
    scope_key = tuple(
        sorted((str(k), str(v)) for k, v in (scope_context or {}).items())
    )
    key = _cache_key(
        kb, version, regime, seeds, max_hops, limit,
        tuple(sorted(excluded)), scope_key,
    )
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        _STATS["hit"] += 1
        return copy.deepcopy(cached)
    _STATS["miss"] += 1

    conn = kb.conn
    try:
        if not _table_exists(conn, "kg_edge"):
            return []
        seed_set = set(seeds)
        seed_nodes = {f"rule:{x}" for x in seed_set}
        scores: dict[str, float] = {}
        hops: dict[str, int] = {}

        # 1 跳：共现规则。
        placeholders = ",".join("?" for _ in seeds)
        seed_node_list = sorted(seed_nodes)
        for row in _rows(
            conn,
            f"SELECT src_id, dst_id, weight, confidence FROM kg_edge "
            f"WHERE rel='CO_OCCURS_WITH' AND (t_invalid IS NULL OR t_invalid='') "
            f"AND (src_id IN ({placeholders}) OR dst_id IN ({placeholders}))",
            seed_node_list + seed_node_list,
        ):
            for src, dst in ((row["src_id"], row["dst_id"]), (row["dst_id"], row["src_id"])):
                if src in seed_nodes and str(dst).startswith("rule:"):
                    rid = str(dst).split(":", 1)[1]
                    if rid not in seed_set:
                        scores[rid] = scores.get(rid, 0.0) + float(row["weight"]) * float(row["confidence"])
                        hops[rid] = 1

        # 2 跳：种子 -> 动作/条件/场景/家族 -> 其他规则。
        if max_hops >= 2:
            seed_entities = [f"rule:{x}" for x in seeds]
            placeholders = ",".join("?" for _ in seed_entities)
            mid_rows = _rows(
                conn,
                f"SELECT dst_id, rel FROM kg_edge WHERE src_id IN ({placeholders}) "
                f"AND (t_invalid IS NULL OR t_invalid='') "
                f"AND rel IN ({','.join('?' for _ in _ENTITY_RELS)})",
                seed_entities + list(_ENTITY_RELS),
            )
            mids = sorted({row["dst_id"] for row in mid_rows if row["dst_id"]})
            if mids:
                mid_placeholders = ",".join("?" for _ in mids)
                rel_placeholders = ",".join("?" for _ in _ENTITY_RELS)
                back_rows = _rows(
                    conn,
                    f"SELECT src_id, dst_id, rel FROM kg_edge "
                    f"WHERE dst_id IN ({mid_placeholders}) "
                    f"AND (t_invalid IS NULL OR t_invalid='') "
                    f"AND rel IN ({rel_placeholders}) AND src_id LIKE 'rule:%'",
                    mids + list(_ENTITY_RELS),
                )
                for row in back_rows:
                    rid = str(row["src_id"]).split(":", 1)[1]
                    if rid in seed_set:
                        continue
                    rel = str(row["rel"])
                    mid = str(row["dst_id"])
                    degree = max(1, _degree(conn, mid, rel))
                    gain = _REL_WEIGHT.get(rel, 0.5) / math.sqrt(1.0 + degree)
                    scores[rid] = scores.get(rid, 0.0) + gain
                    hops[rid] = min(hops.get(rid, 2), 2)

        results: list[dict[str, Any]] = []
        # 先按路径分截断候选池，避免 1000+ 规则时逐条查 rules/证据。
        pool = max(limit * 8, limit)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        if excluded or scope_context:
            # 关键：在 [:pool] / [:limit] 截断之前过滤来源/scope，否则不适用
            # 的规则会先占满候选池，把基础 seed 挤掉。
            filtered: list[tuple[str, float, dict[str, Any]]] = []
            for rid, base in ranked:
                rule = _active_rule(conn, rid)
                if rule is None:
                    continue
                if not scope_matches(rule.get("scope"), scope_context):
                    continue
                if str(rule.get("provenance") or "") in excluded:
                    continue
                filtered.append((rid, base, rule))
                if len(filtered) >= pool:
                    break
            ranked_rules = filtered
        else:
            ranked_rules = [
                (rid, base, None) for rid, base in ranked[:pool]
            ]
        for rid, base, preloaded in ranked_rules:
            if _conflicts_with(conn, seed_set, f"rule:{rid}"):
                continue
            rule = preloaded if preloaded is not None else _active_rule(conn, rid)
            if rule is None:
                continue
            if not scope_matches(rule.get("scope"), scope_context):
                continue
            success = _rule_success(conn, rid)
            confidence = _rule_confidence(conn, rid)
            rule["graph_score"] = round(base * (0.5 + 0.5 * success) * (0.5 + 0.5 * confidence), 6)
            rule["graph_hops"] = int(hops.get(rid, 2))
            results.append(rule)
        results.sort(key=lambda r: (-float(r["graph_score"]), str(r["rule_id"])))
        results = results[: int(limit)]
    except sqlite3.OperationalError:
        results = []

    _CACHE[key] = copy.deepcopy(results)
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return results


# ---------------------------------------------------------------------------
# V2.2：时序失效、溯源、规则家族先验
# ---------------------------------------------------------------------------

def invalidate_rule_edges(
    kb: Any,
    rule_id: str,
    reason: str = "",
    when: str | None = None,
) -> dict[str, Any]:
    """规则被隔离/替代时，把相关图边标记失效（保留历史，不物理删除）。"""
    if getattr(kb, "read_only", False):
        return {"invalidated": 0, "reason": "read_only"}
    conn = kb.conn
    if not _table_exists(conn, "kg_edge"):
        return {"invalidated": 0, "reason": "kg_tables_missing"}
    node = f"rule:{rule_id}"
    rows = _rows(
        conn,
        "SELECT edge_id, meta_json FROM kg_edge "
        "WHERE (src_id=? OR dst_id=?) AND rel <> 'SUPERSEDES' "
        "AND (t_invalid IS NULL OR t_invalid='')",
        (node, node),
    )
    ts = when or _now()
    for row in rows:
        try:
            meta = json.loads(row.get("meta_json") or "{}")
        except (TypeError, ValueError):
            meta = {}
        meta.update({"invalidated_by": reason or "status_change", "invalidated_at": ts})
        conn.execute(
            "UPDATE kg_edge SET t_invalid=?, t_expired=?, meta_json=? WHERE edge_id=?",
            (ts, ts, _canonical(meta), row["edge_id"]),
        )
    if rows:
        conn.commit()
        _bump_graph_version(conn)
        clear_cache()
    return {"invalidated": len(rows), "rule_id": rule_id, "invalidated_at": ts}


def provenance(kb: Any, rule_id: str, limit: int = 20) -> dict[str, Any]:
    """规则溯源：规则版本 → 证据 → 案例，以及相关冲突/图边。"""
    conn = kb.conn
    rules = _rows(conn, "SELECT * FROM rules WHERE rule_id=?", (rule_id,))
    if not rules:
        return {"rule_id": rule_id, "found": False, "evidence": [], "episodes": [],
                "conflicts": [], "edges": [], "versions": []}
    rule = rules[0]
    evidence = _rows(
        conn,
        "SELECT re.rule_id, re.exp_id, re.delta_E, re.supports, re.weight, "
        "e.case_id, e.created_at FROM rule_evidence re "
        "LEFT JOIN experiences e ON e.exp_id = re.exp_id "
        "WHERE re.rule_id=? ORDER BY e.created_at DESC LIMIT ?",
        (rule_id, int(limit)),
    )
    conflicts = _rows(
        conn,
        "SELECT conflict_id, rule_a, rule_b, context_json, resolution, status, "
        "resolved_by, resolved_at FROM conflicts "
        "WHERE rule_a=? OR rule_b=? ORDER BY created_at DESC LIMIT ?",
        (rule_id, rule_id, int(limit)),
    )
    edges: list[dict[str, Any]] = []
    if _table_exists(conn, "kg_edge"):
        edges = _rows(
            conn,
            "SELECT edge_id, src_id, dst_id, rel, weight, confidence, evidence_count, "
            "t_valid, t_invalid, t_created, t_expired, episode_id, meta_json "
            "FROM kg_edge WHERE (src_id=? OR dst_id=?) ORDER BY rel, edge_id LIMIT ?",
            (f"rule:{rule_id}", f"rule:{rule_id}", int(limit)),
        )
    episodes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in evidence:
        exp = str(row.get("exp_id") or "")
        if exp and exp not in seen:
            seen.add(exp)
            episodes.append({
                "exp_id": exp,
                "case_id": row.get("case_id"),
                "delta_E": row.get("delta_E"),
                "supports": row.get("supports"),
                "created_at": row.get("created_at"),
            })
    history = kb.rule_history(rule_id) if hasattr(kb, "rule_history") else {"versions": []}
    return {
        "rule_id": rule_id,
        "found": True,
        "rule": {
            "rule_uid": rule.get("rule_uid"),
            "version": rule.get("version"),
            "status": rule.get("status"),
            "valid_from": rule.get("valid_from"),
            "valid_to": rule.get("valid_to"),
            "expired_at": rule.get("expired_at"),
        },
        "evidence": evidence,
        "episodes": episodes,
        "conflicts": conflicts,
        "edges": edges,
        "versions": history.get("versions", []),
    }


def _family_rule_rows(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    return _rows(
        conn,
        "SELECT rule_id, action_json, confidence, evidence_count FROM rules "
        "WHERE status='active' AND is_latest=1",
    )


def family_stats(
    kb: Any,
    action_type: str | None = None,
    regime: str | None = None,
) -> dict[str, Any]:
    """规则家族统计：动作类型（可选叠加态势）上的正/负证据与成功率。"""
    conn = kb.conn
    rows = _family_rule_rows(conn)
    allowed: set[str] | None = None
    if regime:
        allowed = set()
        if _table_exists(conn, "kg_edge"):
            allowed = {
                str(r["src_id"]).split(":", 1)[1]
                for r in _rows(
                    conn,
                    "SELECT src_id FROM kg_edge WHERE rel='APPLIES_TO' AND dst_id=? "
                    "AND (t_invalid IS NULL OR t_invalid='')",
                    (f"regime:{regime}",),
                )
                if str(r["src_id"]).startswith("rule:")
            }
    counts: dict[str, tuple[int, int, int]] = {}
    for row in _rows(conn, "SELECT rule_id, supports, COUNT(*) AS n FROM rule_evidence GROUP BY rule_id, supports"):
        rid = str(row["rule_id"])
        pos, neg, total = counts.get(rid, (0, 0, 0))
        support = int(row["supports"] or 0)
        n = int(row["n"])
        if support > 0:
            pos += n
        elif support < 0:
            neg += n
        total += n
        counts[rid] = (pos, neg, total)

    selected: list[dict[str, Any]] = []
    for row in rows:
        try:
            action = json.loads(row.get("action_json") or "{}")
        except (TypeError, ValueError):
            action = {}
        atype = str(action.get("type") or "unknown")
        if action_type and atype != action_type:
            continue
        rid = str(row["rule_id"])
        if allowed is not None and rid not in allowed:
            continue
        pos, neg, total = counts.get(rid, (0, 0, 0))
        selected.append({
            "rule_id": rid,
            "action_type": atype,
            "confidence": float(row.get("confidence") or 0.5),
            "positive": pos,
            "negative": neg,
            "evidence": total,
            "success": round((pos + 1.0) / (pos + neg + 2.0), 6),
        })
    pos = sum(x["positive"] for x in selected)
    neg = sum(x["negative"] for x in selected)
    return {
        "action_type": action_type,
        "regime": regime,
        "rules": selected,
        "rule_count": len(selected),
        "positive": pos,
        "negative": neg,
        "prior": round((pos + 1.0) / (pos + neg + 2.0), 6) if selected else None,
    }


def family_prior(
    kb: Any,
    action_type: str | None = None,
    regime: str | None = None,
    strength: float = 5.0,
) -> dict[str, Any]:
    """家族先验，供冷启动新规则做 Bayesian shrinkage。"""
    stats = family_stats(kb, action_type=action_type, regime=regime)
    prior = stats.get("prior")
    return {**stats, "strength": float(strength), "prior": prior}


def blend_confidence(
    rule_confidence: float,
    evidence_count: int,
    prior: float | None,
    strength: float = 5.0,
) -> float:
    """把规则自身置信度与家族先验按证据量收缩。"""
    if prior is None:
        return max(0.05, min(0.95, float(rule_confidence)))
    n = max(0, int(evidence_count))
    k = max(0.0, float(strength))
    value = (n * float(rule_confidence) + k * float(prior)) / (n + k) if (n + k) else float(prior)
    return max(0.05, min(0.95, value))
