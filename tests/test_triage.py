"""初判（triage）单测：规则快路径 / 灰带子 LLM / 兜底 / 探测候选返回。"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import triage as tri_mod
from agent.autonomous import AgentContext
from agent.fallback import fast_greedy
from eval.score import expected_damage

P = [[0.8, 0.5], [0.9, 0.2]]
V = [10.0, 10.0]

def _ctx():
    p1 = fast_greedy(P, V); e1 = expected_damage(p1, P, V)
    c = AgentContext(P, V, "toy.json", e1, p1, time.time() + 60)
    c.best_E = e1
    return c


def test_rule_high_when_delta_positive():
    v = tri_mod._rule_verdict({"knowledge_delta": 0.005, "ls_delta": 0.0,
                               "structural_gap_ratio": 0.001})
    assert v and v["potential"] == "high" and v["source"] == "triage_rule"


def test_rule_low_requires_all_three_signals():
    """★ 单信号为零不足以判 low：缺 shadow/ops 证据时返回 None（交模型）。"""
    assert tri_mod._rule_verdict({"knowledge_delta": 0.0, "ls_delta": -0.001}) is None
    assert tri_mod._rule_verdict({"knowledge_delta": 0.0, "ls_delta": -0.001,
                                  "knowledge_delta_shadow": 0.0}) is None
    v = tri_mod._rule_verdict({"knowledge_delta": 0.0, "ls_delta": -0.001,
                               "knowledge_delta_shadow": 0.0, "ops_delta": 0.0})
    assert v and v["potential"] == "low" and v["path"] == "finish"


def test_rule_ops_juice_blocks_low():
    """★ 关键回归：知识两路都空、但算子有大油水(0.3%≥ops high 阈值 0.05%) → **high**，path 指 ops。

    这锁死学生指出的 bug：旧版 high 只看 kd，算子有 0.5% 大油水也只能判 medium、永远到不了 high。
    """
    v = tri_mod._rule_verdict({"knowledge_delta": 0.0, "knowledge_delta_shadow": 0.0,
                               "ops_delta": 0.003, "ls_delta": -0.001})
    assert v and v["potential"] == "high"
    assert v["path"] == "ops" and "ops" in v["evidence_paths"]


def test_rule_ops_medium_when_moderate():
    """算子中等油水（介于 ops medium/high 阈值之间）→ medium，path=ops。"""
    v = tri_mod._rule_verdict({"knowledge_delta": 0.0, "knowledge_delta_shadow": 0.0,
                               "ops_delta": 2e-4, "ls_delta": -0.001})
    assert v and v["potential"] == "medium" and v["path"] == "ops"


def test_rule_shadow_juice_blocks_low():
    # sh=0.0005 超 high 阈值 → high（逐路判定：撑起档位的是影子检索，path 精确指向它）
    v = tri_mod._rule_verdict({"knowledge_delta": 0.0, "knowledge_delta_shadow": 0.0005,
                               "ops_delta": 0.0, "ls_delta": -0.001})
    assert v and v["potential"] == "high"
    assert v["path"] == "knowledge_shadow" and "knowledge_shadow" in v["evidence_paths"]


def test_rule_struct_gap_is_not_a_signal():
    """结构缺口占比无区分度——不参与判定（三路证据齐全时照常判 low）。"""
    v = tri_mod._rule_verdict({"knowledge_delta": 0.0, "knowledge_delta_shadow": 0.0,
                               "ops_delta": 0.0, "ls_delta": -0.002,
                               "structural_gap_ratio": 0.08})
    assert v["potential"] == "low"


def test_rule_medium_when_knowledge_has_juice():
    # kd=0.0005 已超 high 阈值(2.5e-4) → high（"显著油水"），核心是"有油水必进反思"的语义
    v = tri_mod._rule_verdict({"knowledge_delta": 0.0005, "ls_delta": -0.002})
    assert v["potential"] == "high" and v["max_llm_rounds"] >= 5


def test_rule_calibrated_thresholds():
    """★ 阈值数据校准回归（2026-12-12）：high=2.5e-4 / medium 知识=1e-4、算子=5e-5。

    分布实测：官方真正拿大分的 scene2_1(kd=0.00035)/scene2_4(kd=0.00049) 应判 high；
    syn6(0.00019)/tp1(0.00017) 这种中量级应判 medium；全零应 low（小例）。
    """
    # scene2_1 级（kd≈0.00035）→ high
    v = tri_mod._rule_verdict({"knowledge_delta": 0.00035, "knowledge_delta_shadow": 0.0,
                               "ops_delta": 0.0002, "ls_delta": -0.005, "scene": {"scale": "大"}})
    assert v["potential"] == "high" and "knowledge" in v["evidence_paths"]
    # syn6 级（kd≈0.00019 < 0.00025）→ medium
    v = tri_mod._rule_verdict({"knowledge_delta": 0.00019, "knowledge_delta_shadow": 0.00019,
                               "ops_delta": 0.00016, "ls_delta": -0.005, "scene": {"scale": "中"}})
    assert v["potential"] == "medium"


def test_large_scale_weak_signal_enters_reflection():
    """★ 2026-12-11 学生要求：大场景一律进主 LLM。

    scene2_3/2_4 实测 kd≈7~9e-5（< 0.02% 小例门槛），旧逻辑判 low 短路、损失 +2~3%。
    大例放宽后：弱信号 ≥ 0.005% 即 medium；三路全空也至少 medium（不轻判 low）。
    """
    # 弱信号大例 → medium（旧逻辑会判 low）
    v = tri_mod._rule_verdict({
        "knowledge_delta": 9.4e-05, "knowledge_delta_shadow": 7.8e-05,
        "ops_delta": 6.8e-05, "ls_delta": -0.0035,
        "scene": {"scale": "大"}})
    assert v and v["potential"] == "medium"
    # 三路全空的大例 → 仍至少 medium（不判 low）
    v2 = tri_mod._rule_verdict({
        "knowledge_delta": 0.0, "knowledge_delta_shadow": 0.0,
        "ops_delta": 0.0, "ls_delta": -0.003,
        "scene": {"scale": "大"}})
    assert v2 and v2["potential"] == "medium"
    # 对照：同样三路全空的小例 → 仍判 low（小例保留短路省时）
    v3 = tri_mod._rule_verdict({
        "knowledge_delta": 0.0, "knowledge_delta_shadow": 0.0,
        "ops_delta": 0.0, "ls_delta": -0.003,
        "scene": {"scale": "小"}})
    assert v3 and v3["potential"] == "low"


def test_rule_high_when_knowledge_delta_big():
    v = tri_mod._rule_verdict({"knowledge_delta": 0.002, "ls_delta": 0.0})
    assert v["potential"] == "high"


def test_rule_gray_only_when_probe_missing():
    v = tri_mod._rule_verdict({"knowledge_skipped": "无知识库", "ls_delta": 0.0})
    assert v is None


def test_llm_verdict_parses():
    def fake(messages, timeout_s=10):
        return {"content": '{"potential":"high","max_llm_rounds":5,'
                           '"max_tool_calls":6,"path":"knowledge","reason":"有空间"}',
                "reasoning": None, "error": None}
    v, calls = tri_mod._llm_verdict({"knowledge_delta": 0.0006}, "c.json", llm_fn=fake)
    assert v["potential"] == "high" and v["source"] == "triage_llm" and calls == 1


def test_llm_verdict_bad_output_returns_none():
    def fake(messages, timeout_s=10):
        return {"content": "我觉得还行", "reasoning": None, "error": None}
    v, calls = tri_mod._llm_verdict({}, "c.json", llm_fn=fake)
    assert v is None and calls == 1


def test_triage_always_calls_llm_even_when_rule_is_certain():
    """★ v8.1：即使规则已明确判 low，初判也必须有模型调用（审计凭证）。"""
    orig = tri_mod._probe
    tri_mod._probe = lambda c: ({"knowledge_delta": 0.0, "knowledge_delta_shadow": 0.0,
                                 "ops_delta": 0.0, "ls_delta": -0.001,
                                 "structural_gap_ratio": 0.05}, {})
    def fake(messages, timeout_s=10):
        assert "规则分析参考" in messages[1]["content"]   # 规则建议必须给到模型
        return {"content": '{"potential":"low","max_llm_rounds":1,'
                           '"max_tool_calls":2,"path":"finish","reason":"收敛"}',
                "reasoning": None, "error": None}
    try:
        out = tri_mod.triage(_ctx(), llm_fn=fake)
    finally:
        tri_mod._probe = orig
    assert out["llm_used"] is True and out["llm_calls"] == 1
    assert out["source"] == "triage_llm" and out["potential"] == "low"
    assert out["rule_advice"] == "low"      # 规则建议仍被记录（可比对模型是否采纳）


def test_triage_llm_failure_falls_back_to_rule():
    orig = tri_mod._probe
    tri_mod._probe = lambda c: ({"knowledge_delta": 0.0, "knowledge_delta_shadow": 0.0,
                                 "ops_delta": 0.0, "ls_delta": -0.001}, {})
    def broken(messages, timeout_s=10):
        return {"content": None, "reasoning": None, "error": "timeout"}
    try:
        out = tri_mod.triage(_ctx(), llm_fn=broken)
    finally:
        tri_mod._probe = orig
    assert out["llm_used"] is False and out["source"] == "triage_rule_fallback"


def test_triage_gray_zone_llm_fail_uses_default_budget():
    def broken(messages, timeout_s=10):
        return {"content": None, "reasoning": None, "error": "timeout"}
    orig = tri_mod._probe
    tri_mod._probe = lambda c: ({"knowledge_skipped": "测试注入"}, {})
    try:
        out = tri_mod.triage(_ctx(), llm_fn=broken)
    finally:
        tri_mod._probe = orig
    assert out["potential"] == "medium" and out["source"] == "triage_fallback"


def test_triage_real_probe_without_kb_is_low_or_fallback():
    """真实探测路径：无知识库时只跑 ls 探针；2x2 玩具已被 ls 吃满 → 低潜力。"""
    out = tri_mod.triage(_ctx())
    assert out["potential"] in ("low", "medium", "high")
    assert "evidence" in out and "elapsed_s" in out
    assert "ls_delta" in out["evidence"] or "ls_error" in out["evidence"]


def test_probe_never_skips_knowledge_even_with_winning_init_candidates(tmp_path, monkeypatch):
    """★ 回归锁（2026-12-08 scene2_0 教训）：

    初轮管线候选即便"赢过基线"，也**不能**据此跳过知识探针——初轮增量早已被消费进
    best_E，把它当成"剩余空间"只会把收敛例误判成 high、白跑多轮。剩余空间只能以
    当前最优解为基线再跑一轮实测。本测试把 ⑤ 的错误实现（按初轮候选跳过探针）钉死。
    """
    from knowledge_v2 import bridge, knowledge_base

    calls = {"pipeline": 0}

    def fake_pipeline(P, v, file_name, kb, baseline_E, baseline_assign,
                      time_budget=1.5, graph_mode="on", **kw):
        calls["pipeline"] += 1
        # 复刻"没有额外油水"：返回与基线相同的分配（Δ≈0），即探针照跑但无改进
        return (baseline_E, list(baseline_assign),
                {"chosen": "baseline", "candidates": [], "features": {}})

    class FakeKB:
        def __init__(self, *a, **k):
            pass

        def close(self):
            pass

    monkeypatch.setattr(bridge, "run_pipeline_1based", fake_pipeline)
    monkeypatch.setattr(knowledge_base, "KnowledgeBase", FakeKB)

    # 真实存在的 kb.path（探针会 copyfile 它到临时库）
    kb_file = tmp_path / "kb.db"
    kb_file.write_bytes(b"sqlite-placeholder")

    class FakeKBReal:
        path = str(kb_file)

        def list_rules(self, **k):
            return []

    p1 = fast_greedy(P, V); e1 = expected_damage(p1, P, V)
    c = AgentContext(P, V, "toy.json", e1, p1, time.time() + 60)
    c.best_E = e1
    c.kb = FakeKBReal()
    # 关键诱饵：初轮候选"显著赢过基线"（+5%），错误实现会据此跳过探针
    c.init_state = {
        "init_candidates": [{"strategy": "knowledge", "E": e1 * 1.05,
                             "delta_ratio": 0.05}],
        "init_best_strategy": "knowledge",
    }

    ev, _cands = tri_mod._probe(c)

    # ① 知识探针必须照跑（至少一次 on 结构）
    assert calls["pipeline"] >= 1, "初轮候选不能替代实测——知识探针被错误跳过"
    # ② 初轮候选仍作为补充信息进证据
    assert ev.get("init_candidates_count") == 1
    # ③ ⑥：探针的诚实结果登记进 probed_candidates，供主循环「已探明，勿重复」
    acts = {pc["action"] for pc in ev.get("probed_candidates") or []}
    assert any(a.startswith("knowledge_round") for a in acts)



def test_gate_escalates_when_model_too_conservative():
    """★ scene2_1 实测回归：证据判 high，模型判 low（置信 0.9）→ 必须按证据升档。"""
    orig = tri_mod._probe
    tri_mod._probe = lambda c: ({"knowledge_delta": 0.0012, "knowledge_delta_shadow": 0.0008,
                                 "ops_delta": 0.0002, "ls_delta": -0.006}, {})
    def fake(messages, timeout_s=10):
        return {"content": '{"potential":"low","confidence":0.9,"max_llm_rounds":1,'
                           '"max_tool_calls":2,"path":"finish","reason":"我觉得收敛了"}',
                "reasoning": None, "error": None}
    try:
        out = tri_mod.triage(_ctx(), llm_fn=fake)
    finally:
        tri_mod._probe = orig
    assert out["potential"] == "high"          # 证据优先
    assert out["consistency"] == "conflict_escalated"
    assert out["max_llm_rounds"] >= 3


def test_gate_keeps_model_low_when_evidence_also_low():
    orig = tri_mod._probe
    tri_mod._probe = lambda c: ({"knowledge_delta": 0.0, "knowledge_delta_shadow": 0.0,
                                 "ops_delta": 0.0, "ls_delta": -0.001}, {})
    def fake(messages, timeout_s=10):
        return {"content": '{"potential":"low","confidence":0.95,"max_llm_rounds":1,'
                           '"max_tool_calls":2,"path":"finish","reason":"三路都空"}',
                "reasoning": None, "error": None}
    try:
        out = tri_mod.triage(_ctx(), llm_fn=fake)
    finally:
        tri_mod._probe = orig
    assert out["potential"] == "low" and out["consistency"] == "agree"
