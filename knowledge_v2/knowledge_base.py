#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SQLite 知识库（任务 3 v1.0）

- 规则/经验/证据/冲突/版本表；
- FTS5 全文索引（不可用时回退 LIKE）；
- 条件谓词匹配、置信度更新、冲突检测/消解；
- 运行时只读打开；需要更新时使用可写副本。
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reflection import (LLM_PROVENANCE, make_context, normalize_scope,
                        scope_matches, scope_overlap, validate_record,
                        validate_rule)

_HERE = Path(__file__).resolve().parent
# 仓库布局：knowledge_v2/knowledge.db；官方壳布局：src/../knowledge/knowledge.db
DEFAULT_DB_PATH = (
    _HERE / "knowledge.db"
    if (_HERE / "knowledge.db").exists()
    else _HERE.parent / "knowledge" / "knowledge.db"
)
SCHEMA_PATH = (
    _HERE / "schema.sql"
    if (_HERE / "schema.sql").exists()
    else _HERE.parent / "knowledge" / "schema.sql"
)

_COND_RE = re.compile(r"^(>=|<=|>|<|==)\s*(-?\d+(?:\.\d+)?)$")

# 多规则合并时限制目标/武器规格数量，避免 LLM 规则逐条叠加 factor。
MAX_TARGET_SPECS = 2
MAX_ROW_SPECS = 2


def _condition_interval(value: Any) -> tuple[float, float, bool, bool] | None:
    """把条件字符串转成 (lo, hi, lo_inclusive, hi_inclusive)。"""
    m = _COND_RE.match(str(value).strip())
    if not m:
        return None
    op, raw = m.group(1), float(m.group(2))
    inf = float("inf")
    if op == ">":
        return (raw, inf, False, False)
    if op == ">=":
        return (raw, inf, True, False)
    if op == "<":
        return (-inf, raw, False, False)
    if op == "<=":
        return (-inf, raw, False, True)
    return (raw, raw, True, True)


def _contains_point(interval: tuple[float, float, bool, bool], x: float) -> bool:
    lo, hi, lo_inc, hi_inc = interval
    left = lo < x or (lo == x and lo_inc)
    right = x < hi or (x == hi and hi_inc)
    return left and right


def _intervals_overlap(a: tuple[float, float, bool, bool],
                       b: tuple[float, float, bool, bool]) -> bool:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    if lo < hi:
        return True
    if lo > hi:
        return False
    return _contains_point(a, lo) and _contains_point(b, lo)


def _conditions_overlap(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any] | None:
    shared = sorted(set(a) & set(b))
    if not shared:
        return None
    overlap: dict[str, Any] = {}
    for key in shared:
        ia, ib = _condition_interval(a[key]), _condition_interval(b[key])
        if ia is None or ib is None or not _intervals_overlap(ia, ib):
            return None
        overlap[key] = [a[key], b[key]]
    return overlap


def _params_differ(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = set(a) & set(b)
    for key in keys:
        va, vb = a.get(key), b.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if abs(float(va) - float(vb)) > 1e-12:
                return True
        elif va != vb:
            return True
    return False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _clamp(x: float, lo: float = 0.05, hi: float = 0.95) -> float:
    return max(lo, min(hi, x))


def _rule_uid(
    condition: dict[str, Any],
    action: dict[str, Any],
    scope: dict[str, Any] | None = None,
) -> str:
    """稳定规则身份：条件 + 动作类型 + 非空 scope；参数变化仍走版本。"""
    payload: dict[str, Any] = {
        "condition": condition,
        "action_type": action.get("type"),
    }
    norm_scope = normalize_scope(scope)
    if norm_scope:
        payload["scope"] = norm_scope
    return "RU-" + hashlib.sha1(
        _canonical(payload).encode("utf-8")
    ).hexdigest()[:10]


def _row_value(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    return row[key] if key in row.keys() else default


class KnowledgeBase:
    def __init__(
        self,
        db_path: str | Path | None = None,
        read_only: bool = True,
    ) -> None:
        self.path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.read_only = read_only
        if read_only and not self.path.exists():
            raise FileNotFoundError(f"知识库不存在: {self.path}")

        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.version = 0
        self._feature_index: dict[str, list[str]] = {}
        self._index_version = -1
        if read_only:
            self.conn.execute("PRAGMA query_only = ON")
        else:
            self.conn.execute("PRAGMA journal_mode = WAL")
            # 旧库先补列，再执行 schema.sql 的索引/视图；新库此时无表，直接建全量 schema。
            self._ensure_memory_columns()
            self._init_schema()
            self._ensure_scope_column()

        self._fts_available = False
        if not read_only:
            self._init_fts()

    # ------------------------------------------------------------------
    # schema / FTS
    # ------------------------------------------------------------------
    def _ensure_scope_column(self) -> None:
        cols = {
            str(row[1])
            for row in self.conn.execute("PRAGMA table_info(rules)").fetchall()
        }
        if "scope_json" not in cols:
            self.conn.execute(
                "ALTER TABLE rules ADD COLUMN scope_json TEXT NOT NULL DEFAULT '{}'"
            )
            self.conn.commit()

    def _ensure_memory_columns(self) -> None:
        """V2.7 additive migration：给旧库补 episodic 结构化字段与证据 case_hash。

        新库此时还没有表，直接返回；schema.sql 会一次性建全。
        """
        tables = {
            str(row[0])
            for row in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "experiences" in tables:
            cols = {
                str(row[1])
                for row in self.conn.execute("PRAGMA table_info(experiences)").fetchall()
            }
            for name, decl in (
                ("case_hash", "TEXT"),
                ("run_id", "TEXT"),
                ("regime", "TEXT"),
                ("scale", "TEXT"),
                ("algorithm", "TEXT"),
                ("chosen", "TEXT"),
                ("rules_effective_json", "TEXT"),
                ("rules_harmful_json", "TEXT"),
                ("reflection_source", "TEXT"),
                ("latency_ms", "REAL"),
            ):
                if name not in cols:
                    self.conn.execute(
                        f"ALTER TABLE experiences ADD COLUMN {name} {decl}"
                    )
        if "rule_evidence" in tables:
            cols = {
                str(row[1])
                for row in self.conn.execute("PRAGMA table_info(rule_evidence)").fetchall()
            }
            if "case_hash" not in cols:
                self.conn.execute(
                    "ALTER TABLE rule_evidence ADD COLUMN case_hash TEXT"
                )
        self.conn.commit()

    @staticmethod
    def _case_hash_from_record(record: dict[str, Any]) -> str:
        """稳定 case 身份：优先调用方/训练 manifest 的 case_hash，其次按特征生成。"""
        trace = record.get("trace") or {}
        explicit = str(record.get("case_hash") or trace.get("case_hash") or "").strip()
        if explicit:
            return explicit
        features = record.get("features") or {}
        payload = {
            "case_id": str(record.get("case_id") or ""),
            "features": {
                str(k): round(float(v), 6)
                for k, v in sorted(features.items())
                if isinstance(v, (int, float))
            },
        }
        return "CH-" + hashlib.sha1(
            _canonical(payload).encode("utf-8")
        ).hexdigest()[:16]

    def _init_schema(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        self.conn.executescript(sql)
        self.conn.commit()

    def _init_fts(self) -> None:
        try:
            self.conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS rule_fts USING fts5("
                "rule_id, condition_text, action_text, expected_effect)"
            )
            self.conn.commit()
            self._fts_available = True
        except sqlite3.OperationalError:
            self._fts_available = False

    def _bump_version(self) -> None:
        self.version += 1
        self._index_version = -1

    def _ensure_index(self) -> None:
        """构建 feature -> rule_ids 倒排索引；写操作后自动重建。"""
        if self._index_version == self.version:
            return
        rows = self.conn.execute(
            "SELECT rule_id, condition_json FROM rules "
            "WHERE status = 'active' AND is_latest = 1"
        ).fetchall()
        index: dict[str, list[str]] = {}
        for row in rows:
            for key in json.loads(row["condition_json"]):
                index.setdefault(key, []).append(row["rule_id"])
        self._feature_index = index
        self._index_version = self.version

    def _fts_delete(self, rule_id: str) -> None:
        if not self._fts_available or self.read_only:
            return
        self.conn.execute("DELETE FROM rule_fts WHERE rule_id = ?", (rule_id,))

    def _fts_insert(self, rule: dict[str, Any]) -> None:
        if not self._fts_available or self.read_only:
            return
        self._fts_delete(rule["rule_id"])
        self.conn.execute(
            "INSERT INTO rule_fts(rule_id, condition_text, action_text, expected_effect) "
            "VALUES (?, ?, ?, ?)",
            (
                rule["rule_id"],
                _canonical(rule["condition"]),
                _canonical(rule["action"]),
                rule.get("expected_effect", ""),
            ),
        )

    # ------------------------------------------------------------------
    # rules
    # ------------------------------------------------------------------
    def add_rule(self, rule: dict[str, Any], reason: str = "add_rule") -> None:
        validate_rule(rule)
        rule = dict(rule)
        rule.setdefault("status", "active")
        rule.setdefault("confidence", 0.5)
        rule.setdefault("provenance", "seed")
        rule.setdefault("expected_effect", "")
        scope = normalize_scope(rule.get("scope"))
        rule["scope"] = scope
        rule_uid = str(
            rule.get("rule_uid")
            or _rule_uid(rule["condition"], rule["action"], scope)
        )
        rule_id = str(rule["rule_id"])
        now = _now()

        old = self.conn.execute(
            "SELECT * FROM rules WHERE rule_id = ?", (rule_id,)
        ).fetchone()
        latest = self.conn.execute(
            "SELECT * FROM rules WHERE rule_uid = ? AND is_latest = 1 "
            "ORDER BY version DESC LIMIT 1",
            (rule_uid,),
        ).fetchone()

        if old is not None:
            # 同一 rule_id 再次写入：保留 V1.0 行为，版本 +1。
            self.conn.execute(
                "INSERT OR REPLACE INTO rule_versions"
                "(rule_id, version, snapshot_json, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (old["rule_id"], old["version"], _canonical(dict(old)), reason, now),
            )
            version = int(old["version"]) + 1
            supersedes = old["supersedes"]
        elif latest is not None:
            # 同条件+动作类型、参数变化：新 rule_id，但同一 rule_uid，版本 +1。
            self.conn.execute(
                "INSERT OR REPLACE INTO rule_versions"
                "(rule_id, version, snapshot_json, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (latest["rule_id"], latest["version"], _canonical(dict(latest)), reason, now),
            )
            version = int(latest["version"]) + 1
            supersedes = latest["rule_id"]
            self.conn.execute(
                "UPDATE rules SET status = 'deprecated', is_latest = 0, updated_at = ?, "
                "valid_to = COALESCE(valid_to, ?), expired_at = COALESCE(expired_at, ?) "
                "WHERE rule_id = ?",
                (now, now, now, latest["rule_id"]),
            )
        else:
            version = int(rule.get("version", 1))
            supersedes = rule.get("supersedes")

        self.conn.execute(
            "INSERT OR REPLACE INTO rules"
            "(rule_id, rule_uid, condition_json, action_json, scope_json, "
            " expected_effect, confidence, provenance, version, status, supersedes, "
            " is_latest, evidence_count, created_at, updated_at, valid_from, valid_to, expired_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, "
            " COALESCE((SELECT evidence_count FROM rules WHERE rule_id = ?), 0), "
            " COALESCE((SELECT created_at FROM rules WHERE rule_id = ?), ?), ?, ?, NULL, NULL)",
            (
                rule_id,
                rule_uid,
                _canonical(rule["condition"]),
                _canonical(rule["action"]),
                _canonical(scope),
                rule.get("expected_effect", ""),
                float(rule.get("confidence", 0.5)),
                str(rule.get("provenance", "seed")),
                version,
                str(rule.get("status", "active")),
                supersedes,
                rule_id,
                rule_id,
                now,
                now,
                str(rule.get("valid_from") or now),
            ),
        )
        # 同一 UID 只保留一行 latest。
        self.conn.execute(
            "UPDATE rules SET is_latest = 0 WHERE rule_uid = ? AND rule_id <> ?",
            (rule_uid, rule_id),
        )
        self._fts_insert(rule)
        self.conn.commit()
        self._bump_version()
        if old is None and latest is not None:
            self._invalidate_kg_rule(str(latest["rule_id"]), "superseded")

    def active_non_llm_rule_for_uid(self, rule: dict[str, Any]) -> dict[str, Any] | None:
        """返回同一条件/动作类型且 scope 重叠的 active 非 LLM 规则。

        保护范围比 ``rule_uid`` 更宽：LLM 规则即使用了更窄的 scope，
        只要与基础规则可能同时生效，也不允许写入覆盖。
        """
        condition = _canonical(rule["condition"])
        action_type = str((rule.get("action") or {}).get("type") or "")
        rows = self.conn.execute(
            "SELECT * FROM rules WHERE condition_json = ? AND status = 'active' "
            "AND is_latest = 1 AND COALESCE(provenance, '') <> ? "
            "AND action_json LIKE ? ORDER BY rule_id",
            (condition, LLM_PROVENANCE, f'%"type":"{action_type}"%'),
        ).fetchall()
        for row in rows:
            existing = self._row_to_rule(row)
            if scope_overlap(rule.get("scope"), existing.get("scope")):
                return {
                    "rule_id": str(existing["rule_id"]),
                    "provenance": str(existing.get("provenance") or ""),
                }
        return None

    def add_llm_rule(
        self, rule: dict[str, Any], reason: str = "llm_extract"
    ) -> tuple[bool, str]:
        """带基础规则保护的 LLM 规则写入。

        返回 ``(written, reason)``；``reason`` 为 ``rule_id_exists`` 或
        被保护的基础规则 ID。LLM 规则不得通过同 ``rule_uid`` 覆盖基础规则。
        """
        if str(rule.get("provenance") or "") != LLM_PROVENANCE:
            raise ValueError("add_llm_rule 只接受 llm_extractor_v1 规则")
        if self.get_rule(str(rule["rule_id"])) is not None:
            return False, "rule_id_exists"
        conflict = self.active_non_llm_rule_for_uid(rule)
        if conflict is not None:
            return False, str(conflict["rule_id"])
        self.add_rule(rule, reason=reason)
        return True, ""

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        """读取 kg_meta 的字符串值（不存在返回 default）。"""
        row = self.conn.execute(
            "SELECT value FROM kg_meta WHERE key=?", (str(key),)
        ).fetchone()
        return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        """写入/覆盖 kg_meta；只允许可写库。"""
        if getattr(self, "read_only", False):
            raise RuntimeError("read_only 知识库不能 set_meta")
        self.conn.execute(
            "INSERT OR REPLACE INTO kg_meta(key, value) VALUES(?, ?)",
            (str(key), str(value)),
        )
        self.conn.commit()

    def get_rule(self, rule_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM rules WHERE rule_id = ?", (rule_id,)
        ).fetchone()
        return self._row_to_rule(row) if row else None

    def list_rules(self, status: str = "active") -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM rules WHERE status = ? AND is_latest = 1 ORDER BY rule_id",
            (status,),
        ).fetchall()
        return [self._row_to_rule(r) for r in rows]

    def list_rules_at(self, as_of: str, status: str | None = None) -> list[dict[str, Any]]:
        """按事件时间回放：返回 as_of 时刻有效的规则（含历史版本）。"""
        sql = (
            "SELECT * FROM rules WHERE "
            "COALESCE(valid_from, created_at) <= ? "
            "AND (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [as_of, as_of]
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        sql += " ORDER BY rule_uid, version, rule_id"
        return [self._row_to_rule(r) for r in self.conn.execute(sql, tuple(params)).fetchall()]

    def rule_history(self, rule_id_or_uid: str) -> dict[str, Any]:
        """返回一条规则的版本时间线（当前行 + rule_versions 快照）。"""
        row = self.conn.execute(
            "SELECT * FROM rules WHERE rule_id = ?", (rule_id_or_uid,)
        ).fetchone()
        if row is None:
            row = self.conn.execute(
                "SELECT * FROM rules WHERE rule_uid = ? ORDER BY version DESC LIMIT 1",
                (rule_id_or_uid,),
            ).fetchone()
        if row is None:
            return {"rule_uid": rule_id_or_uid, "versions": []}
        uid = row["rule_uid"]
        rows = self.conn.execute(
            "SELECT * FROM rules WHERE rule_uid = ? ORDER BY version, rule_id",
            (uid,),
        ).fetchall()
        versions: list[dict[str, Any]] = []
        for item in rows:
            snapshots = self.conn.execute(
                "SELECT version, snapshot_json, reason, created_at FROM rule_versions "
                "WHERE rule_id = ? ORDER BY version",
                (item["rule_id"],),
            ).fetchall()
            versions.append(
                {
                    "rule": self._row_to_rule(item),
                    "snapshots": [dict(s) for s in snapshots],
                }
            )
        return {"rule_uid": uid, "versions": versions}

    def _row_to_rule(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "rule_id": row["rule_id"],
            "rule_uid": _row_value(row, "rule_uid", row["rule_id"]),
            "condition": json.loads(row["condition_json"]),
            "action": json.loads(row["action_json"]),
            "scope": json.loads(_row_value(row, "scope_json", "{}") or "{}"),
            "expected_effect": row["expected_effect"],
            "confidence": float(row["confidence"]),
            "provenance": row["provenance"],
            "version": int(row["version"]),
            "status": row["status"],
            "supersedes": _row_value(row, "supersedes"),
            "is_latest": int(_row_value(row, "is_latest", 1)),
            "evidence_count": int(_row_value(row, "evidence_count", 0)),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "valid_from": _row_value(row, "valid_from"),
            "valid_to": _row_value(row, "valid_to"),
            "expired_at": _row_value(row, "expired_at"),
        }

    # ------------------------------------------------------------------
    # experiences / confidence
    # ------------------------------------------------------------------
    def add_experience(self, record: dict[str, Any]) -> str:
        validate_record(record)
        exp_id = str(uuid.uuid4())
        after = record.get("after") or {}
        trace = record.get("trace") or {}
        case_hash = self._case_hash_from_record(record)
        run_id = str(record.get("run_id") or trace.get("run_id") or exp_id)
        delta = float(record.get("delta_E", 0.0))

        rules_used = [str(x) for x in (record.get("rules_used", []) or [])]
        rules_retrieved = [str(x) for x in (record.get("rules_retrieved", []) or [])]
        rules_harmful = [str(x) for x in (record.get("rules_harmful", []) or [])]

        # rules_effective 缺省时兼容 V1.0：唯一被使用的规则视为有效。
        raw_effective = record.get("rules_effective")
        if raw_effective is None:
            effective = list(rules_used) if delta > 1e-9 else []
        else:
            effective = [str(x) for x in (raw_effective or [])]

        evidence: dict[str, int] = {}
        for rid in effective:
            evidence[rid] = 1
        for rid in rules_harmful:
            evidence[rid] = -1
        for rid in rules_used:
            if rid in evidence:
                continue
            evidence[rid] = 0 if delta > 1e-9 else -1
        # 知识候选尝试过但失败：给 top-1 检索规则记负证据。
        if (
            not rules_used
            and delta <= 1e-9
            and rules_retrieved
            and record.get("candidate_attempted")
        ):
            evidence[rules_retrieved[0]] = -1

        latency = trace.get("total_ms")
        if latency is None:
            latency = trace.get("solve_ms")
        try:
            latency_ms = float(latency or 0.0)
        except (TypeError, ValueError):
            latency_ms = 0.0

        self.conn.execute(
            "INSERT INTO experiences("
            "exp_id, case_id, features_json, reflection_json, baseline_E, after_E, "
            "delta_E, created_at, case_hash, run_id, regime, scale, algorithm, chosen, "
            "rules_effective_json, rules_harmful_json, reflection_source, latency_ms"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                exp_id,
                str(record.get("case_id", "")),
                _canonical(record.get("features", {})),
                _canonical(record),
                float(record.get("baseline", {}).get("E", 0.0)),
                float(after.get("E", 0.0)),
                delta,
                _now(),
                case_hash,
                run_id,
                str(trace.get("regime") or record.get("regime") or ""),
                str(trace.get("scale") or record.get("scale") or ""),
                str(trace.get("algorithm") or record.get("algorithm") or ""),
                str(record.get("chosen") or trace.get("chosen") or ""),
                _canonical(effective),
                _canonical(rules_harmful),
                str(record.get("source") or trace.get("reflection_source") or ""),
                latency_ms,
            ),
        )

        for rid, support in evidence.items():
            existing = self.conn.execute(
                "SELECT exp_id FROM rule_evidence WHERE rule_id = ? AND case_hash = ?",
                (rid, case_hash),
            ).fetchone()
            if existing is not None:
                # 同一 case 的重复评测：更新为最新一次，但不重复累计置信度。
                self.conn.execute(
                    "UPDATE rule_evidence SET exp_id = ?, delta_E = ?, supports = ?, "
                    "weight = 1.0 WHERE rule_id = ? AND case_hash = ?",
                    (exp_id, delta, support, rid, case_hash),
                )
            else:
                self.conn.execute(
                    "INSERT OR REPLACE INTO rule_evidence("
                    "rule_id, exp_id, delta_E, supports, weight, case_hash"
                    ") VALUES (?, ?, ?, ?, 1.0, ?)",
                    (rid, exp_id, delta, support, case_hash),
                )
                self.update_confidence(rid, delta, support)
            self.conn.execute(
                "UPDATE rules SET evidence_count = ("
                "SELECT COUNT(DISTINCT COALESCE(NULLIF(e.case_hash, ''), e.exp_id)) "
                "FROM rule_evidence re JOIN experiences e ON e.exp_id = re.exp_id "
                "WHERE re.rule_id = ?) WHERE rule_id = ?",
                (rid, rid),
            )
        self.conn.commit()
        self._bump_version()
        return exp_id

    def update_confidence(self, rule_id: str, delta_E: float, supports: bool | int) -> float:
        """更新规则置信度；support 允许 +1/0/-1，负证据权重减半。"""
        row = self.conn.execute(
            "SELECT confidence FROM rules WHERE rule_id = ?", (rule_id,)
        ).fetchone()
        if row is None:
            return 0.0
        old = float(row["confidence"])
        if isinstance(supports, bool):
            if not supports:
                return old  # 中性证据：不更新
            supports = 1
        if supports > 0:
            new = _clamp((old * 2.0 + 1.0) / 3.0)
        elif supports < 0:
            # 负证据：单次最多降 0.15，避免一条失败记录把规则打死。
            new = _clamp(old - min(0.15, old * 0.20))
        else:
            return old  # 中性证据：不更新
        self.conn.execute(
            "UPDATE rules SET confidence = ?, updated_at = ? WHERE rule_id = ?",
            (new, _now(), rule_id),
        )
        self.conn.commit()
        self._bump_version()
        return new

    def evidence_count(self, rule_id: str) -> int:
        """按 case 去重后的证据数；同一用例重复评测不再重复计数。"""
        row = self.conn.execute(
            "SELECT COUNT(DISTINCT COALESCE(NULLIF(e.case_hash, ''), e.exp_id)) AS c "
            "FROM rule_evidence re JOIN experiences e ON e.exp_id = re.exp_id "
            "WHERE re.rule_id = ?",
            (rule_id,),
        ).fetchone()
        return int(row["c"]) if row else 0

    # ------------------------------------------------------------------
    # V2.7 记忆统计（供 router / briefing 使用；只读视图，失败返回空）
    # ------------------------------------------------------------------
    def _view_rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        try:
            rows = self.conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return []  # 旧库未建视图时不阻断调用方
        return [dict(row) for row in rows]

    def experience_stats(
        self, regime: str | None = None, scale: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM v_experience_stats WHERE 1 = 1"
        params: list[Any] = []
        if regime is not None:
            sql += " AND regime = ?"
            params.append(str(regime))
        if scale is not None:
            sql += " AND scale = ?"
            params.append(str(scale))
        sql += " ORDER BY n DESC, mean_delta DESC"
        return self._view_rows(sql, tuple(params))

    def chosen_stats(
        self, regime: str | None = None, scale: str | None = None
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM v_chosen_stats WHERE 1 = 1"
        params: list[Any] = []
        if regime is not None:
            sql += " AND regime = ?"
            params.append(str(regime))
        if scale is not None:
            sql += " AND scale = ?"
            params.append(str(scale))
        sql += " ORDER BY n DESC, mean_delta DESC"
        return self._view_rows(sql, tuple(params))

    def rule_stats(self, rule_ids: list[str] | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM v_rule_stats"
        params: tuple[Any, ...] = ()
        if rule_ids is not None:
            ids = [str(x) for x in rule_ids]
            if not ids:
                return []
            sql += f" WHERE rule_id IN ({','.join('?' for _ in ids)})"
            params = tuple(ids)
        sql += " ORDER BY n DESC, mean_delta DESC"
        return self._view_rows(sql, params)

    # ------------------------------------------------------------------
    # query / retrieval
    # ------------------------------------------------------------------
    @staticmethod
    def _matches(condition: dict[str, str], features: dict[str, float]) -> bool:
        for key, expr in condition.items():
            if key not in features:
                return False
            m = _COND_RE.match(str(expr).strip())
            if not m:
                return False
            op, raw = m.group(1), float(m.group(2))
            val = float(features[key])
            if op == ">" and not val > raw:
                return False
            if op == ">=" and not val >= raw:
                return False
            if op == "<" and not val < raw:
                return False
            if op == "<=" and not val <= raw:
                return False
            if op == "==" and not abs(val - raw) <= 1e-9:
                return False
        return True

    def query(
        self,
        features: dict[str, float],
        top_k: int = 8,
        regime: str = "nominal",
        reserved_non_llm: int = 0,
        scope_context: dict[str, Any] | None = None,
        exclude_provenance: set[str] | None = None,
    ) -> dict[str, Any]:
        self._ensure_index()
        candidate_ids: set[str] = set()
        for key in features:
            candidate_ids.update(self._feature_index.get(key, ()))
        if not candidate_ids:
            return make_context(features, regime, [], self._merge_params([]))

        placeholders = ",".join("?" for _ in candidate_ids)
        rows = self.conn.execute(
            f"SELECT * FROM rules WHERE rule_id IN ({placeholders}) "
            "AND status = 'active' AND is_latest = 1 ORDER BY rule_id",
            tuple(sorted(candidate_ids)),
        ).fetchall()
        matched: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            rule = self._row_to_rule(row)
            if exclude_provenance and str(rule.get("provenance") or "") in exclude_provenance:
                continue
            if not scope_matches(rule.get("scope"), scope_context):
                continue
            if not self._matches(rule["condition"], features):
                continue
            ev = int(rule.get("evidence_count", 0))
            # 置信度为主，证据数为辅，新近性占小权重。
            score = 0.75 * float(rule["confidence"]) + 0.20 * min(1.0, ev / 5.0) + 0.05
            rule["score"] = round(score, 6)
            matched.append((score, rule))
        matched.sort(key=lambda x: (-x[0], x[1]["rule_id"]))
        if reserved_non_llm > 0:
            # 先给非 LLM 规则保留槽位，避免新抽取规则把种子规则挤出上下文。
            chosen: list[dict[str, Any]] = []
            seen: set[str] = set()
            base_slots = min(max(0, int(reserved_non_llm)), int(top_k))
            for _, rule in matched:
                if len(chosen) >= base_slots:
                    break
                if str(rule.get("provenance") or "") == LLM_PROVENANCE:
                    continue
                rid = str(rule.get("rule_id"))
                chosen.append(rule)
                seen.add(rid)
            for _, rule in matched:
                if len(chosen) >= int(top_k):
                    break
                rid = str(rule.get("rule_id"))
                if rid in seen:
                    continue
                chosen.append(rule)
                seen.add(rid)
            chosen.sort(key=lambda r: (-float(r.get("score", 0.0)), str(r.get("rule_id"))))
        else:
            chosen = [r for _, r in matched[:top_k]]
        params = self._merge_params(chosen)
        return make_context(features, regime, chosen, params)

    def search_text(self, text: str, top_k: int = 8) -> list[str]:
        """可选 FTS5/关键词检索；失败回退 LIKE。"""
        terms = re.sub(r"[^0-9A-Za-z_一-鿿]+", " ", text).strip()
        if not terms:
            return []
        if self._fts_available:
            try:
                rows = self.conn.execute(
                    "SELECT f.rule_id FROM rule_fts f "
                    "JOIN rules r ON r.rule_id = f.rule_id "
                    "WHERE f MATCH ? AND r.status = 'active' AND r.is_latest = 1 "
                    "LIMIT ?",
                    (" OR ".join(terms.split()), top_k),
                ).fetchall()
                return [r["rule_id"] for r in rows]
            except sqlite3.OperationalError:
                pass
        rows = self.conn.execute(
            "SELECT rule_id FROM rules WHERE status='active' AND is_latest=1 AND "
            "(condition_json LIKE ? OR action_json LIKE ? OR expected_effect LIKE ?) "
            "LIMIT ?",
            (f"%{terms}%", f"%{terms}%", f"%{terms}%", top_k),
        ).fetchall()
        return [r["rule_id"] for r in rows]

    @staticmethod
    def _merge_params(rules: list[dict[str, Any]]) -> dict[str, Any]:
        params: dict[str, Any] = {
            "coverage_first": False,
            "high_value_quantile": 0.75,
            "value_boost": 1.0,
            "concentration_bonus": 0.0,
            "row_downweight": 1.0,
            "restarts": 10,
            "local_passes": 15,
            "tie_break_high_p": False,
            "time_budget": None,
            "lite_kicks": 16,
            "lite_kick_size": 8,
            "iterations": None,
            "population": None,
            "ants": None,
            "target_specs": [],
            "row_specs": [],
        }
        for rule in rules:
            action = rule.get("action", {})
            atype = action.get("type")
            p = action.get("params", {}) or {}
            if atype == "coverage_first":
                params["coverage_first"] = True
                params["high_value_quantile"] = max(
                    float(params["high_value_quantile"]),
                    float(p.get("high_value_quantile", 0.75)),
                )
            elif atype == "high_value_boost":
                params["value_boost"] = max(
                    float(params["value_boost"]), float(p.get("factor", 1.15))
                )
            elif atype == "concentration_bonus":
                params["concentration_bonus"] = max(
                    float(params["concentration_bonus"]),
                    float(p.get("bonus", 0.05)),
                )
            elif atype == "row_downweight":
                params["row_downweight"] = min(
                    float(params["row_downweight"]),
                    float(p.get("factor", 0.9)),
                )
            elif atype == "solver_budget":
                params["restarts"] = max(
                    int(params["restarts"]), int(p.get("restarts", 12))
                )
                params["local_passes"] = max(
                    int(params["local_passes"]), int(p.get("local_passes", 5))
                )
                if p.get("time_budget") is not None:
                    params["time_budget"] = float(p["time_budget"])
                if p.get("lite_kicks") is not None:
                    params["lite_kicks"] = max(
                        1, min(32, int(p["lite_kicks"]))
                    )
                if p.get("lite_kick_size") is not None:
                    params["lite_kick_size"] = max(
                        1, min(32, int(p["lite_kick_size"]))
                    )
                if p.get("iterations") is not None:
                    params["iterations"] = max(
                        1, int(p["iterations"])
                    )
                if p.get("population") is not None:
                    params["population"] = max(
                        2, int(p["population"])
                    )
                if p.get("ants") is not None:
                    params["ants"] = max(1, int(p["ants"]))
            elif atype == "tie_break_high_p":
                params["tie_break_high_p"] = True
            elif atype == "target_priority":
                params["target_specs"].append(dict(p))
            elif atype == "row_priority":
                params["row_specs"].append(dict(p))
        params["target_specs"] = params["target_specs"][:MAX_TARGET_SPECS]
        params["row_specs"] = params["row_specs"][:MAX_ROW_SPECS]
        return params

    # ------------------------------------------------------------------
    # conflicts / versions / graph
    # ------------------------------------------------------------------
    def detect_conflicts(
        self,
        rule: dict[str, Any],
        extended: bool = False,
    ) -> list[dict[str, Any]]:
        validate_rule(rule)
        condition = _canonical(rule["condition"])
        action_type = rule["action"]["type"]
        out: list[dict[str, Any]] = []

        if not extended:
            rows = self.conn.execute(
                "SELECT * FROM rules WHERE condition_json = ? AND status = 'active' "
                "AND is_latest = 1 AND action_json NOT LIKE ?",
                (condition, f'%"type":"{action_type}"%'),
            ).fetchall()
            for row in rows:
                other = self._row_to_rule(row)
                if other["rule_id"] == rule["rule_id"]:
                    continue
                if not scope_overlap(rule.get("scope"), other.get("scope")):
                    continue
                out.extend(self._insert_conflict(
                    rule, other, {"condition": rule["condition"]}, "condition_exact"
                ))
            if out:
                self.conn.commit()
            return out

        # 扩展冲突：条件区间重叠 + 参数差异（同动作/不同动作）。
        self._ensure_index()
        candidate_ids: set[str] = set()
        for key in rule["condition"]:
            candidate_ids.update(self._feature_index.get(key, ()))
        candidate_ids.discard(str(rule["rule_id"]))
        if not candidate_ids:
            return []
        placeholders = ",".join("?" for _ in candidate_ids)
        rows = self.conn.execute(
            f"SELECT * FROM rules WHERE rule_id IN ({placeholders}) "
            "AND status='active' AND is_latest=1 ORDER BY rule_id",
            tuple(sorted(candidate_ids)),
        ).fetchall()
        for row in rows:
            other = self._row_to_rule(row)
            if other["rule_id"] == rule["rule_id"]:
                continue
            if not scope_overlap(rule.get("scope"), other.get("scope")):
                continue
            overlap = _conditions_overlap(rule["condition"], other["condition"])
            if overlap is None:
                continue
            same_action = other["action"].get("type") == action_type
            if same_action:
                if not _params_differ(rule["action"].get("params", {}),
                                      other["action"].get("params", {})):
                    continue
                context = {
                    "type": "parameter",
                    "condition": rule["condition"],
                    "overlap": overlap,
                    "params_a": rule["action"].get("params", {}),
                    "params_b": other["action"].get("params", {}),
                }
                kind = "parameter"
            else:
                context = {
                    "type": "condition_overlap",
                    "condition": rule["condition"],
                    "overlap": overlap,
                }
                kind = "condition_overlap"
            out.extend(self._insert_conflict(rule, other, context, kind))
        if out:
            self.conn.commit()
        return out

    def _insert_conflict(
        self,
        rule: dict[str, Any],
        other: dict[str, Any],
        context: dict[str, Any],
        kind: str,
    ) -> list[dict[str, Any]]:
        context_json = _canonical({**context, "type": context.get("type", kind)})
        existing = self.conn.execute(
            "SELECT conflict_id FROM conflicts WHERE status = 'open' AND context_json = ? "
            "AND ((rule_a = ? AND rule_b = ?) OR (rule_a = ? AND rule_b = ?))",
            (context_json, rule["rule_id"], other["rule_id"],
             other["rule_id"], rule["rule_id"]),
        ).fetchone()
        if existing is not None:
            return []
        cid = f"C-{uuid.uuid4().hex[:12]}"
        self.conn.execute(
            "INSERT INTO conflicts(conflict_id, rule_a, rule_b, context_json, "
            "resolution, status, created_at) VALUES (?, ?, ?, ?, '', 'open', ?)",
            (cid, rule["rule_id"], other["rule_id"], context_json, _now()),
        )
        return [{
            "conflict_id": cid,
            "rule_a": rule["rule_id"],
            "rule_b": other["rule_id"],
            "status": "open",
            "type": context.get("type", kind),
        }]

    def open_conflicts(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM conflicts WHERE status = 'open' ORDER BY created_at, conflict_id"
        ).fetchall()
        return [dict(row) for row in rows]

    def set_status(self, rule_id: str, status: str) -> None:
        if status not in {"active", "quarantined", "deprecated"}:
            raise ValueError(f"非法 status: {status!r}")
        now = _now()
        if status == "active":
            self.conn.execute(
                "UPDATE rules SET status = ?, updated_at = ?, "
                "valid_from = COALESCE(valid_from, ?), valid_to = NULL, expired_at = NULL "
                "WHERE rule_id = ?",
                (status, now, now, rule_id),
            )
        else:
            self.conn.execute(
                "UPDATE rules SET status = ?, updated_at = ?, "
                "valid_to = COALESCE(valid_to, ?), expired_at = COALESCE(expired_at, ?) "
                "WHERE rule_id = ?",
                (status, now, now, now, rule_id),
            )
        self.conn.commit()
        self._bump_version()
        if status != "active":
            self._invalidate_kg_rule(rule_id, f"status:{status}")

    def _invalidate_kg_rule(self, rule_id: str, reason: str) -> None:
        """状态变化时把图边标记为失效；无 KG 表/只读时静默跳过。"""
        if self.read_only:
            return
        try:
            import kg  # 延迟导入，避免 knowledge_base ↔ kg 循环
            kg.invalidate_rule_edges(self, rule_id, reason=reason)
        except Exception:
            pass

    def resolve_conflict(
        self,
        conflict_id: str,
        resolution: str,
        status: str = "resolved",
        resolved_by: str | None = None,
    ) -> None:
        self.conn.execute(
            "UPDATE conflicts SET resolution = ?, status = ?, resolved_by = ?, resolved_at = ? "
            "WHERE conflict_id = ?",
            (resolution, status, resolved_by or "manual", _now(), conflict_id),
        )
        self.conn.commit()

    def export_graph(self, path: str | Path) -> None:
        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        for rule in self.list_rules(status="active"):
            rid = rule["rule_id"]
            nodes.append(
                {
                    "id": rid,
                    "type": "rule",
                    "label": rule.get("expected_effect", rid),
                    "confidence": rule["confidence"],
                }
            )
            action = rule.get("action", {})
            aid = f"{rid}:action"
            nodes.append(
                {"id": aid, "type": "action", "label": action.get("type", "?")}
            )
            edges.append({"source": rid, "target": aid, "relation": "uses_action"})
            cid = f"{rid}:condition"
            nodes.append(
                {"id": cid, "type": "condition", "label": _canonical(rule["condition"])}
            )
            edges.append({"source": cid, "target": rid, "relation": "triggers"})
        Path(path).write_text(
            json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def close(self) -> None:
        self.conn.close()
