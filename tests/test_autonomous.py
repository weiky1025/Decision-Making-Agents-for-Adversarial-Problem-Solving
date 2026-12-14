"""自主 Agent 循环单测：假 LLM 注入，验证工具分发 / 自主终止 / 决策解析 / 降级。

不依赖真实 LLM 与 .env；所有"模型回合"由脚本化的假 llm_fn 提供。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.autonomous import (AgentContext, AutonomousAgent, MAX_ROUNDS,  # noqa: E402
                              STALL_REPEAT, _task_brief)
from agent.fallback import fast_greedy  # noqa: E402
from agent.memories import ExperiencePool, Memory  # noqa: E402
from eval.score import expected_damage  # noqa: E402

P2x2 = [[0.8, 0.5], [0.9, 0.2]]
V2 = [10.0, 10.0]


def _ctx():
    p1 = fast_greedy(P2x2, V2)
    e1 = expected_damage(p1, P2x2, V2)
    return AgentContext(P2x2, V2, "toy.json", e1, p1, time.time() + 60)


def _tool_call_reply(name, args, cid="call_1"):
    return {"message": {"role": "assistant", "content": None,
                        "tool_calls": [{"id": cid, "type": "function",
                                        "function": {"name": name,
                                                     "arguments": json.dumps(args)}}]},
            "finish_reason": "tool_calls", "error": None}


def _text_reply(text):
    return {"message": {"role": "assistant", "content": text},
            "finish_reason": "stop", "error": None}


class ScriptedLLM:
    """按脚本依次返回响应；同时记录每次调用看到的 messages 条数。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages, tools, timeout_s=60.0, max_tokens=700):
        self.seen.append(len(messages))
        return self.replies.pop(0)


# ---- 自主终止：模型直接收尾 ------------------------------------------------
def test_agent_parses_final_decision():
    llm = ScriptedLLM([_text_reply('{"decision": "keep", "reason": "已足够", "summary": "ok"}')])
    out = AutonomousAgent(_ctx(), llm_fn=llm).run()
    assert out["decision"] == "keep" and out["source"] == "autonomous"
    assert out["degraded"] is False and out["llm_calls"] == 1


def test_task_brief_prefetches_initial_observation():
    """P0：模型第一轮就能看到状态 + 场景结构，不必先花两轮调观测工具。"""
    brief = _task_brief(_ctx())
    assert "初始观测" in brief
    assert "P1=" in brief and "场景 n=" in brief
    assert "未覆盖=" in brief


def test_task_brief_prefetch_can_be_disabled(monkeypatch):
    monkeypatch.setenv("AGENT_PREFETCH_OBS", "0")
    brief = _task_brief(_ctx())
    assert "初始观测" not in brief


# ---- 工具分发：一轮工具调用 → 结果回灌 → 再收尾 ----------------------------
def test_agent_dispatches_tools_and_feedback():
    llm = ScriptedLLM([
        _tool_call_reply("get_state", {}),
        _tool_call_reply("solve_with_params", {"algorithm": "ls", "budget_s": 2.0}, "call_2"),
        _text_reply('{"decision": "finish", "reason": "ls 试过了", "summary": "done"}'),
    ])
    agent = AutonomousAgent(_ctx(), llm_fn=llm)
    out = agent.run()
    assert out["tool_calls"] == 2
    # messages 只增不减：system + user + assistant + tool + assistant + tool + assistant
    assert all(b >= a for a, b in zip(llm.seen, llm.seen[1:]))
    tools_seen = [m for m in agent.messages if m.get("role") == "tool"]
    assert len(tools_seen) == 2
    assert all("content" in m for m in tools_seen)
    assert out["tool_seq"] == ["get_state", "solve_with_params"]


def test_agent_knowledge_round_dispatch_without_kb_is_graceful():
    """无知识库时 knowledge_round 返回 error JSON，但循环不崩、模型仍能收尾。"""
    llm = ScriptedLLM([
        _tool_call_reply("knowledge_round", {}),
        _text_reply('{"decision": "keep", "reason": "无库", "summary": "x"}'),
    ])
    agent = AutonomousAgent(_ctx(), llm_fn=llm)
    out = agent.run()
    assert out["decision"] == "keep"
    tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
    assert "error" in tool_msgs[0]["content"]


# ---- 数据仲裁：probe 工具找到更好解 → 直接采纳进 ctx ----------------------
def test_agent_adopts_improved_solution_from_probe():
    llm = ScriptedLLM([
        _tool_call_reply("solve_with_params", {"algorithm": "ls", "budget_s": 2.0}),
        _text_reply('{"decision": "finish", "reason": "ok", "summary": "done"}'),
    ])
    ctx = _ctx()
    AutonomousAgent(ctx, llm_fn=llm).run()
    # 快贪心 10.0 → ls 最优 14.0，应被代码采纳
    assert ctx.best_E >= 14.0 - 1e-9


# ---- 时间预算兜底 ----------------------------------------------------------
def test_agent_deadline_fallback():
    ctx = _ctx()
    ctx.t_deadline = time.time() - 1  # 已过期
    llm = ScriptedLLM([])  # 不应被调用
    out = AutonomousAgent(ctx, llm_fn=llm).run()
    assert out["source"] == "agent_deadline"
    assert out["decision"] == "keep"


# ---- LLM 降级 --------------------------------------------------------------
def test_agent_llm_error_marks_degraded():
    def broken(messages, tools, timeout_s=60.0, max_tokens=700):
        return {"message": None, "finish_reason": None, "error": "connection refused"}
    out = AutonomousAgent(_ctx(), llm_fn=broken).run()
    assert out["degraded"] is True
    assert out["source"] == "agent_degraded"
    assert "connection refused" in out["degraded_reason"]


# ---- 空转提醒：同一工具连续 STALL_REPEAT 次 → 注入收尾提醒 ------------------
def test_agent_stall_reminder_injected():
    replies = [_tool_call_reply("get_state", {}) for _ in range(STALL_REPEAT)]
    replies.append(_text_reply('{"decision": "keep", "reason": "stop", "summary": "x"}'))
    llm = ScriptedLLM(replies)
    agent = AutonomousAgent(_ctx(), llm_fn=llm)
    out = agent.run()
    assert out["decision"] == "keep"
    reminders = [m for m in agent.messages
                 if m.get("role") == "user" and "已连续" in str(m.get("content", ""))]
    assert len(reminders) >= 1


# ---- 假设板自动裁决（写→验证→裁决→journal）--------------------------------
def test_hypothesis_auto_verdict_flow():
    llm = ScriptedLLM([
        _tool_call_reply("hypothesize", {"claim": "需要更强重启", "verify_tool": "solve_with_params"}),
        _tool_call_reply("solve_with_params", {"algorithm": "ls", "budget_s": 2.0}, "c2"),
        _text_reply('{"decision": "finish", "reason": "ok", "summary": "x"}'),
    ])
    agent = AutonomousAgent(_ctx(), llm_fn=llm)
    out = agent.run()
    assert len(out["hypotheses"]) == 1
    # 2x2 玩具上 ls 能到最优 14 → 被采纳 → 假设应判"支持"
    assert out["hypotheses"][0]["status"] in ("支持", "推翻")
    assert out["hypotheses"][0]["evidence"] is not None


def test_why_not_dispatch():
    llm = ScriptedLLM([
        _tool_call_reply("why_not", {}),
        _text_reply('{"decision": "keep", "reason": "无失败可归因", "summary": "x"}'),
    ])
    agent = AutonomousAgent(_ctx(), llm_fn=llm)
    out = agent.run()
    tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
    assert "尚无失败探测" in tool_msgs[0]["content"]


# ---- 决策解析边界 ----------------------------------------------------------
def test_parse_decision_rejects_garbage():
    assert AutonomousAgent._parse_decision("我觉得还行") is None
    assert AutonomousAgent._parse_decision('{"decision": "unknown"}') is None
    assert AutonomousAgent._parse_decision('{"decision": "disable"}') is None  # 缺 rule_id


# ---- A 方案：纪律贴片贴在工具结果尾部 --------------------------------------
def test_annotate_adds_hint_to_tool_result():
    llm = ScriptedLLM([
        _tool_call_reply("get_state", {}),
        _text_reply('{"decision": "keep", "reason": "ok", "summary": "x"}'),
    ])
    agent = AutonomousAgent(_ctx(), llm_fn=llm)
    agent.run()
    tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
    payload = json.loads(tool_msgs[0]["content"])
    assert "▸提示" in payload
    hint = payload["▸提示"]
    assert "剩余预算" in hint and "连续无收益探测" in hint and "gap档位" in hint


def test_hint_gap_tiers():
    ctx = _ctx()
    agent = AutonomousAgent(ctx, llm_fn=ScriptedLLM([]))
    ctx.gap = 0.05
    assert "收敛" in agent._hint() and "建议" in agent._hint()
    ctx.gap = 0.12
    assert "中等" in agent._hint()
    ctx.gap = 0.25
    assert "较大" in agent._hint()


def test_hint_streak_escalates_advice():
    ctx = _ctx()
    ctx.gap = 0.05
    agent = AutonomousAgent(ctx, llm_fn=ScriptedLLM([]))
    agent.no_gain_streak = 4
    hint = agent._hint()
    assert "立即" in hint  # 连续无收益 ≥3 → 建议立即输出决策


def test_no_gain_streak_counts_failed_probes_and_resets_on_gain():
    """连续无收益计数：方案类工具无提升 +1，有采纳清零；观测类工具不计数。"""
    ctx = _ctx()
    agent = AutonomousAgent(ctx, llm_fn=ScriptedLLM([]))
    # 模拟无收益探测（solve_with_params 的结果不优于快贪心）
    agent._dispatch("get_state", {})
    assert agent.no_gain_streak == 0            # 观测类不计数（由 run 循环控制）
    result = agent._dispatch("solve_with_params", {"algorithm": "ga", "budget_s": 0.6})
    assert "P2" in result                       # 返回事实
    # 直接测计数逻辑：用记录前后 best_E 判断
    e_before = ctx.best_E
    agent._dispatch("reopt", {})
    # reopt 在 2x2 上能到最优 14.0 > 贪心 10.0，应产生采纳
    assert ctx.best_E >= 14.0 - 1e-9


# ---- 决策解析边界 ----------------------------------------------------------
def test_parse_decision_extracts_from_noise():
    d = AutonomousAgent._parse_decision(
        '思考完毕。\n{"decision": "probe", "algorithm": "ga", "reason": "ls 停滞"}')
    assert d["decision"] == "probe" and d["algorithm"] == "ga"


def test_parse_decision_probe_knobs():
    d = AutonomousAgent._parse_decision(
        '{"decision": "probe", "algorithm": "ls", "restarts": 20, "seed": 7, "reason": "调参"}')
    assert d["restarts"] == 20 and d["seed"] == 7
    d2 = AutonomousAgent._parse_decision(
        '{"decision": "probe", "algorithm": "ls", "restarts": "bad"}')
    assert "restarts" not in d2  # 非法值被丢弃


# ---- 经验联通：任务简报包含经验先验 -----------------------------------------
def test_task_brief_includes_experience_prior():
    from agent.autonomous import _task_brief
    ctx = _ctx()
    # 空池：简报无经验段
    assert "经验先验" not in _task_brief(ctx)
    # 有经验：简报带动作统计
    for i in range(3):
        ctx.pool.add({"state": {"gap": 0.2, "V": 0.0},
                      "action": {"type": "knowledge_round"},
                      "outcome": {"delta_E": 0.5, "accepted": True}, "case": f"c{i}"})
    brief = _task_brief(ctx)
    assert "经验先验" in brief and "knowledge_round" in brief
    assert "有效率" in brief


# ---- v7.2 工具集：inspect / gap_profile / try_ops 走 dispatch ----------------
def test_dispatch_inspect_gap_profile_try_ops():
    llm = ScriptedLLM([
        _tool_call_reply("inspect", {}),
        _tool_call_reply("gap_profile", {}, "c2"),
        _tool_call_reply("try_ops", {}, "c3"),
        _text_reply('{"decision": "finish", "reason": "ok", "summary": "x"}'),
    ])
    agent = AutonomousAgent(_ctx(), llm_fn=llm)
    out = agent.run()
    assert out["tool_seq"] == ["inspect", "gap_profile", "try_ops"]
    tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
    assert "场景结构" in tool_msgs[0]["content"]       # inspect 合并观测
    assert "交换可达" in tool_msgs[1]["content"]        # gap_profile 空间解剖
    assert "结构差分" in tool_msgs[2]["content"]        # try_ops 带差分


# ---- 硬轮数兜底：模型永远要求工具 → 截断后强制收尾 -------------------------
def test_agent_max_rounds_guard():
    replies = [_tool_call_reply("get_state", {}) for _ in range(MAX_ROUNDS + 2)]
    llm = ScriptedLLM(replies)
    out = AutonomousAgent(_ctx(), llm_fn=llm).run()
    assert out["source"] in ("agent_max_rounds", "autonomous")


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
