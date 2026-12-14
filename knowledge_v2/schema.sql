PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS rules (
    rule_id TEXT PRIMARY KEY,
    rule_uid TEXT,
    condition_json TEXT NOT NULL,
    action_json TEXT NOT NULL,
    scope_json TEXT NOT NULL DEFAULT '{}',
    expected_effect TEXT,
    confidence REAL DEFAULT 0.5,
    provenance TEXT,
    version INTEGER DEFAULT 1,
    status TEXT DEFAULT 'active',
    supersedes TEXT,
    is_latest INTEGER DEFAULT 1,
    evidence_count INTEGER DEFAULT 0,
    created_at TEXT,
    updated_at TEXT,
    valid_from TEXT,
    valid_to TEXT,
    expired_at TEXT
);

CREATE TABLE IF NOT EXISTS experiences (
    exp_id TEXT PRIMARY KEY,
    case_id TEXT,
    features_json TEXT,
    reflection_json TEXT,
    baseline_E REAL,
    after_E REAL,
    delta_E REAL,
    created_at TEXT,
    -- V2.7：结构化 episodic 记忆（MIRIX 式 typed memory；旧库由迁移补列）
    case_hash TEXT,
    run_id TEXT,
    regime TEXT,
    scale TEXT,
    algorithm TEXT,
    chosen TEXT,
    rules_effective_json TEXT,
    rules_harmful_json TEXT,
    reflection_source TEXT,
    latency_ms REAL
);

CREATE TABLE IF NOT EXISTS rule_evidence (
    rule_id TEXT NOT NULL,
    exp_id TEXT NOT NULL,
    delta_E REAL,
    supports INTEGER CHECK (supports IN (-1, 0, 1)),
    weight REAL DEFAULT 1.0,
    -- V2.7：按 case_hash 去重证据；同一用例重复评测不再重复计权。
    case_hash TEXT,
    PRIMARY KEY (rule_id, exp_id)
);

CREATE TABLE IF NOT EXISTS conflicts (
    conflict_id TEXT PRIMARY KEY,
    rule_a TEXT NOT NULL,
    rule_b TEXT NOT NULL,
    context_json TEXT,
    resolution TEXT,
    status TEXT DEFAULT 'open',
    resolved_by TEXT,
    resolved_at TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS rule_versions (
    rule_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    snapshot_json TEXT NOT NULL,
    reason TEXT,
    created_at TEXT,
    PRIMARY KEY (rule_id, version)
);

CREATE INDEX IF NOT EXISTS idx_rules_status ON rules(status);
CREATE INDEX IF NOT EXISTS idx_rules_condition ON rules(condition_json);
CREATE INDEX IF NOT EXISTS idx_rules_uid_latest ON rules(rule_uid, is_latest);
CREATE INDEX IF NOT EXISTS idx_rules_valid ON rules(valid_from, valid_to);
CREATE INDEX IF NOT EXISTS idx_evidence_rule ON rule_evidence(rule_id);
CREATE INDEX IF NOT EXISTS idx_experiences_case_hash ON experiences(case_hash);
CREATE INDEX IF NOT EXISTS idx_experiences_regime_scale ON experiences(regime, scale);
CREATE INDEX IF NOT EXISTS idx_experiences_created ON experiences(created_at);
CREATE INDEX IF NOT EXISTS idx_evidence_rule_case ON rule_evidence(rule_id, case_hash);
CREATE INDEX IF NOT EXISTS idx_conflicts_status ON conflicts(status);
CREATE UNIQUE INDEX IF NOT EXISTS idx_conflicts_open
ON conflicts(rule_a, rule_b, context_json) WHERE status = 'open';

-- V2.1 KG-lite：确定性规则图（SQLite 同库；不引入 Neo4j/外部服务）
CREATE TABLE IF NOT EXISTS kg_entity (
    entity_id TEXT PRIMARY KEY,
    etype TEXT NOT NULL,
    ekey TEXT NOT NULL,
    name TEXT,
    summary TEXT,
    meta_json TEXT DEFAULT '{}',
    first_seen TEXT,
    last_seen TEXT,
    UNIQUE(etype, ekey)
);

CREATE TABLE IF NOT EXISTS kg_edge (
    edge_id TEXT PRIMARY KEY,
    src_id TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    rel TEXT NOT NULL,
    weight REAL DEFAULT 1.0,
    confidence REAL DEFAULT 0.5,
    evidence_count INTEGER DEFAULT 0,
    t_valid TEXT,
    t_invalid TEXT,
    t_created TEXT NOT NULL,
    t_expired TEXT,
    episode_id TEXT NOT NULL DEFAULT '',
    meta_json TEXT DEFAULT '{}',
    UNIQUE(src_id, dst_id, rel, episode_id)
);

CREATE TABLE IF NOT EXISTS kg_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- V2.5：确定性哈希 embedding（不依赖外部向量库/模型）
CREATE TABLE IF NOT EXISTS kg_embedding (
    obj_type TEXT NOT NULL,
    obj_id TEXT NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector_json TEXT NOT NULL,
    text_hash TEXT,
    updated_at TEXT,
    PRIMARY KEY (obj_type, obj_id, model)
);

CREATE INDEX IF NOT EXISTS idx_kg_edge_src ON kg_edge(src_id, rel);
CREATE INDEX IF NOT EXISTS idx_kg_edge_dst ON kg_edge(dst_id, rel);
CREATE INDEX IF NOT EXISTS idx_kg_edge_valid ON kg_edge(rel, t_invalid);
CREATE INDEX IF NOT EXISTS idx_kg_entity_type ON kg_entity(etype, ekey);
CREATE INDEX IF NOT EXISTS idx_embedding_obj ON kg_embedding(obj_type, obj_id);
CREATE INDEX IF NOT EXISTS idx_evidence_exp ON rule_evidence(exp_id);

-- V2.7：记忆统计视图（写时物化思路的只读投影；按 case 去重，不重复计数）
-- 先 DROP 再 CREATE：旧库升级时能刷新视图定义（CREATE VIEW IF NOT EXISTS 不会改旧定义）。
DROP VIEW IF EXISTS v_experience_stats;
CREATE VIEW v_experience_stats AS
WITH dedup AS (
    SELECT regime, scale, algorithm, delta_E,
           ROW_NUMBER() OVER (
               PARTITION BY COALESCE(NULLIF(case_hash, ''), exp_id)
               ORDER BY created_at DESC, exp_id DESC
           ) AS rn
    FROM experiences
)
SELECT
    COALESCE(regime, '') AS regime,
    COALESCE(scale, '') AS scale,
    COALESCE(algorithm, '') AS algorithm,
    COUNT(*) AS n,
    AVG(delta_E) AS mean_delta,
    SUM(CASE WHEN delta_E > 1e-9 THEN 1 ELSE 0 END) AS positive,
    SUM(CASE WHEN delta_E < -1e-9 THEN 1 ELSE 0 END) AS negative
FROM dedup
WHERE rn = 1
GROUP BY COALESCE(regime, ''), COALESCE(scale, ''), COALESCE(algorithm, '');

DROP VIEW IF EXISTS v_chosen_stats;
CREATE VIEW v_chosen_stats AS
WITH dedup AS (
    SELECT regime, scale, chosen, delta_E,
           ROW_NUMBER() OVER (
               PARTITION BY COALESCE(NULLIF(case_hash, ''), exp_id)
               ORDER BY created_at DESC, exp_id DESC
           ) AS rn
    FROM experiences
)
SELECT
    COALESCE(regime, '') AS regime,
    COALESCE(scale, '') AS scale,
    COALESCE(chosen, 'baseline') AS chosen,
    COUNT(*) AS n,
    AVG(delta_E) AS mean_delta,
    SUM(CASE WHEN delta_E > 1e-9 THEN 1 ELSE 0 END) AS positive
FROM dedup
WHERE rn = 1
GROUP BY COALESCE(regime, ''), COALESCE(scale, ''), COALESCE(chosen, 'baseline');

DROP VIEW IF EXISTS v_rule_stats;
CREATE VIEW v_rule_stats AS
WITH dedup AS (
    SELECT re.rule_id, re.delta_E, re.supports,
           ROW_NUMBER() OVER (
               PARTITION BY re.rule_id, COALESCE(NULLIF(e.case_hash, ''), e.exp_id)
               ORDER BY e.created_at DESC, e.exp_id DESC
           ) AS rn
    FROM rule_evidence re
    JOIN experiences e ON e.exp_id = re.exp_id
)
SELECT
    rule_id,
    COUNT(*) AS n,
    AVG(delta_E) AS mean_delta,
    SUM(CASE WHEN supports > 0 THEN 1 ELSE 0 END) AS positive,
    SUM(CASE WHEN supports < 0 THEN 1 ELSE 0 END) AS negative
FROM dedup
WHERE rn = 1
GROUP BY rule_id;
