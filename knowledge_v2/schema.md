# 反思知识库 schema

> v2.6：`rules` 增加 `scope_json`（algorithms/regimes/scales；空对象表示全适用，不含 UID）。
> v2.5：新增 `kg_embedding`（确定性 128 维哈希向量）；`kg_entity` 增加 community；`kg_edge` 增加 `MEMBER_OF`（rule→community）。
> v2.2：`rules` 增加 `valid_from/valid_to/expired_at`；图边支持 `t_invalid/t_expired` 失效留痕；新增溯源/家族先验。
> v2.1：主存储仍为 SQLite + FTS5；新增 `kg_entity/kg_edge/kg_meta` 作为确定性 KG-lite（候选扩展/解释），不替代规则库。
> v2.0 Phase 3：`rule_evidence.supports` 支持 `-1/0/1`；`rules` 增加 `rule_uid/supersedes/is_latest/evidence_count`，冲突自动消解写 `resolved_by/resolved_at`；规则条件优先尺度无关特征。
> 目标：把“场景特征 → 策略先验/反思结论 → 实测结果”结构化，支持增量更新、冲突检测与消解、跨场景检索和知识驱动决策。

## 1. 存储

- 主库：`knowledge_v2/knowledge.db`（SQLite，WAL，事务）
- 全文索引：`rule_fts`（FTS5；不可用时回退 LIKE）
- 可选导出：`knowledge_graph.json`（属性图）、JSONL 经验导出
- 运行时：镜像内 DB 只读；复制到 `/tmp` 可写副本，单例经验可增量更新

### 1.1 表

| 表 | 作用 |
|---|---|
| `rules` | 规则：条件、动作、scope、预期效果、置信度、来源、版本、状态；`rule_uid` 稳定身份，`supersedes`/`is_latest` 版本链；V2.2 增加 `valid_from/valid_to/expired_at`；V2.6 增加 `scope_json` |
| `experiences` | 每次反思经验：特征、反思记录、基线/反思后 E、ΔE |
| `rule_evidence` | 规则-经验证据：ΔE、支持/反对（`-1/0/1`） |
| `conflicts` | 同条件不同动作的冲突、消解结果、`resolved_by/resolved_at` |
| `rule_versions` | 规则历史快照，支持审计/回滚 |
| `rule_fts` | FTS5 全文索引（rule_id/condition/action/effect） |
| `kg_entity` | 图实体：rule/action/feature/regime/episode/family；V2.5 增加 community |
| `kg_edge` | 图关系：HAS_ACTION/REQUIRES/APPLIES_TO/DERIVED_FROM/IMPROVES_ON/HARMS/CO_OCCURS_WITH/CONFLICTS_WITH/SUPERSEDES；V2.5 增加 MEMBER_OF |
| `kg_meta` | 图版本/embedding 版本等元数据（`kg_version`、`embedding_version`） |
| `kg_embedding` | V2.5 规则哈希向量：obj_type/obj_id/model/dim/vector_json/text_hash |

## 2. Rule schema

```json
{
  "rule_id": "R-SEED-002",
  "condition": {"high_value_ratio": ">0.30", "high_low_p_ratio": "<0.90"},
  "action": {"type": "coverage_first", "params": {"high_value_quantile": 0.75}},
  "scope": {"algorithms": ["ls"], "regimes": ["nominal"], "scales": ["small"]},
  "expected_effect": "高价值目标占比高且可打性偏低时，先保证其至少一件武器",
  "confidence": 0.66,
  "evidence": ["scene1_0"],
  "provenance": "seed",
  "version": 1,
  "status": "active"
}
```

- 条件只允许由 `P/v` 计算出的特征（`p_mean`、`p_zero_ratio`、`high_value_ratio`、`high_low_p_ratio`、`delta_p_mean` 等）；
- 禁止用例名、目标编号、武器编号、具体答案进入条件；
- 状态：`active` / `quarantined` / `deprecated`；
- `scope` 为空/缺省表示全部适用；当前支持 `algorithms`（ls/ga/pso/aco/…）、`regimes`、`scales`（small/large）。

### 2.1 支持的动作

| 动作 | 作用 |
|---|---|
| `coverage_first` | 先给高价值目标各分配一件武器，再贪心 |
| `high_value_boost` | 提高高价值目标排序权重；E 仍用真实 v |
| `concentration_bonus` | 对同一高价值目标的后续武器加排序 bonus |
| `row_downweight` | 对低效武器行降权 |
| `solver_budget` | 调整重启次数/局部搜索轮数/时间预算 |
| `tie_break_high_p` | 同分优先高概率目标 |

## 3. ReflectionRecord / KnowledgeContext

### 3.1 ReflectionRecord

```json
{
  "case_id": "scene1_1_40_30.json",
  "features": {"n": 40, "m": 30, "p_mean": 0.21, "high_value_ratio": 0.27},
  "baseline": {"E": 1131.61, "E_over_total": 0.7319, "results_head": [1, 2, 3]},
  "diagnosis": ["高价值目标覆盖不足", "低价值目标占用火力通道"],
  "candidates": ["coverage_first", "high_value_boost"],
  "after": {"E": 1136.38, "E_over_total": 0.7350},
  "delta_E": 4.77,
  "source": "mock_reflection_v1",
  "rules_used": ["R-SEED-001", "R-SEED-003"]
}
```

### 3.2 KnowledgeContext

```json
{
  "features": {"...": 0.0},
  "regime": "attrition_surge",
  "rules": [{"rule_id": "R-SEED-001", "action": {"type": "coverage_first"}, "confidence": 0.62}],
  "solver_params": {
    "coverage_first": true,
    "high_value_quantile": 0.75,
    "value_boost": 1.15,
    "concentration_bonus": 0.0,
    "row_downweight": 1.0,
    "restarts": 10,
    "local_passes": 15,
    "tie_break_high_p": false
  }
}
```

## 4. 结构化抽取

- 模板优先：按态势/诊断生成通用规则，确定性、无 API 依赖；
- 离线 LLM：`scripts/llm_extract.py` 自动读取 `api_key/base_url/model`、`API_KEY/BASE_URL/MODEL` 或 `LLM_*` 三套环境变量，并兼容 `$LLM_CONFIG_FILE`/`/input` 等挂载 JSON/YAML/key-value 配置；JSON Schema 约束；超时/失败回退模板；在线 pipeline 仍 `use_llm=False`；
- LLM 置信度封顶 0.65；非法条件/动作直接丢弃；拒绝 case ID/目标编号/答案。

## 5. 检索接口

```python
retrieve(scene_features, top_k=8, regime="nominal") -> KnowledgeContext
```

- 条件谓词匹配（AND）；
- `feature -> rule_ids` 倒排索引，避免全表扫描；
- 直接读 `rules.evidence_count`，避免逐规则 COUNT；
- 置信度 0.75 + 证据数 0.20 + 新近性 0.05 排序；
- top-k 5–10；
- 无匹配时可用态势词做一次 FTS/LIKE 补充检索；
- LRU 缓存 key 为 `(KB 路径, KB 版本, top_k, regime, 全特征)`；
- 一次用例只检索一次，目标 <5ms；
- V2.5 混合检索额外有 `community`（社区成员）和 `embedding`（128 维哈希向量余弦）两路，RRF 融合；默认正式壳仍 `RETRIEVAL_MODE=predicate`。

## 6. 增量更新与冲突消解

- 每次决策写 `experiences`；
- 正证据：`conf = (2*old + 1) / 3`；负证据：单次最多降 0.15；中性证据不更新；
- 同条件不同动作 → `conflicts`；同一 open conflict 只保留一条；
- 自动消解 `resolve_conflicts_auto()`：在验证集上比较两条规则的平均 `E`，保留高者，输家 `status='quarantined'`，写 `resolved_by/resolved_at`；
- 规则身份：`rule_uid = hash(condition + action_type)`；参数变化时同 UID 新版本，`supersedes` 指向旧 `rule_id`，旧版本 `status='deprecated'`、`is_latest=0`；
- 规则修改保留 `rule_versions` 快照。

## 7. 知识驱动决策

```text
P/v → 特征 → 检索 → solver_params
    → 知识候选 + baseline 候选 → 真实 E 选优
    → 写 experience / 更新置信度 / 冲突检测
```

- 知识只改排序/参数，不直接改答案；
- 最终由 WTA 求解器执行，用真实 `E` 验证；
- 无提升回退 baseline，保证 `P2 >= P1`；
- V2.0 Phase 1 已加真实 reflection 适配器；B 未就绪时默认回退 mock。

## 8. 参考实现

运行时模块已迁入本仓库 `knowledge_v2/`：

- `knowledge_v2/features.py`、`reflection.py`、`knowledge_base.py`、`extractor.py`、`retrieval.py`、`rethink.py`、`llm_client.py`、`bridge.py`；
- `knowledge_v2/kg.py`（图/社区）、`knowledge_v2/embedding.py`（哈希向量）、`knowledge_v2/hybrid.py`（五路召回）；
- 知识路径求解后端：`knowledge_v2/wta_solver.py`（输出口径 0-based 内部 / 1-based 对外）；
- 测试：`knowledge_v2/tests/`（合成数据）；
- 实验/建库/演示脚本：`knowledge_v2/scripts/`（含 `llm_extract.py`）；
- 知识库文件：由 `build_knowledge_db.py` 从 `seed_rules.json` 生成。
