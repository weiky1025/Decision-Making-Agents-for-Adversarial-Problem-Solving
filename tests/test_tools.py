"""工具层单测（tools.py）：纯函数工具，不依赖 Agent 循环与真实 LLM。"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import tools as T  # noqa: E402
from agent.memories import ExperiencePool, Memory  # noqa: E402
from eval.score import expected_damage  # noqa: E402
from agent.fallback import fast_greedy  # noqa: E402

P2x2 = [[0.8, 0.5], [0.9, 0.2]]
V2 = [10.0, 10.0]


def _ctx(**over):
    p1 = fast_greedy(P2x2, V2)
    ctx = {"P": P2x2, "V": V2, "case_id": "toy.json",
           "p1_E": expected_damage(p1, P2x2, V2), "p1_assign": p1,
           "best_assign": list(p1), "best_E": expected_damage(p1, P2x2, V2),
           "gap": 0.1, "chosen": "baseline", "kb": None,
           "t_deadline": __import__("time").time() + 60,
           "memory": Memory(), "pool": ExperiencePool()}
    ctx.update(over)
    return ctx


# ---- get_state：事实与预算 -------------------------------------------------
def test_get_state_reports_facts():
    st = json.loads(T.get_state(_ctx()))
    assert st["P1"] == st["P2_当前最优"]
    assert st["已接受改进ΔE"] == 0.0
    assert st["剩余预算秒"] > 0
    assert "本轮决策史" in st and "经验池最近" in st


def test_get_state_gap_hint_three_levels():
    hint = lambda g: json.loads(T.get_state(_ctx(gap=g)))["gap_解读"]
    assert "较大" in hint(0.20)
    assert "中等" in hint(0.12)
    assert "接近理论上界" in hint(0.05)


# ---- analyze_scene：结构诊断 ----------------------------------------------
def test_analyze_scene_toy():
    out = json.loads(T.analyze_scene(_ctx()))
    assert out["n"] == 2 and out["m"] == 2
    assert 0 <= out["未覆盖目标数"] <= 2
    assert out["边际改进潜力_估计"] >= 0


def test_initial_observation_compact_fields():
    """P0：预取观测只带关键字段，不含决策史/经验池，避免任务简报膨胀。"""
    obs = T.initial_observation(_ctx())
    assert "state" in obs and "scene" in obs
    assert "gap" in obs["state"] and "剩余预算秒" in obs["state"]
    assert "未覆盖目标数" in obs["scene"]
    assert "本轮决策史" not in obs["state"]
    assert "经验池最近" not in obs["state"]


def test_scene_signal_keys_match_observation():
    """★ H3 回归：analyze_scene 产出的键名必须能被 initial_observation 白名单取到。

    此前 analyze_scene 用带后缀的键（'高价值未覆盖目标(j,V)' 等），而白名单用无后缀名，
    导致简报里 高价值未覆盖/饱和/大价值 三项静默丢失。此测试锁死键名一致。
    """
    out = json.loads(T.analyze_scene(_ctx()))
    for k in ("高价值未覆盖目标", "饱和目标数", "大价值目标数"):
        assert k in out, f"analyze_scene 缺少规范键 {k}"
        assert "(" not in k   # 键名不应带括号后缀
    obs = T.initial_observation(_ctx())["scene"]
    assert "高价值未覆盖目标" in obs
    assert "饱和目标数" in obs
    assert "大价值目标数" in obs


def test_ops_assign_rejects_bad_length(monkeypatch):
    """★ M4 回归：算子返回长度/越界非法时必须被拒绝，不得产出虚高 E。"""
    import devtool.registry as reg
    P = [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]
    V = [10.0, 10.0]
    from agent.autonomous import AgentContext
    import time as _t
    ctx = AgentContext(P, V, "t", 0.0, [1, 2, 1], _t.time() + 60)
    ctx.best_assign = [1, 2, 1]
    ctx.best_E = T._damage([1, 2, 1], P, V)

    class BadMod:
        @staticmethod
        def apply(P_, V_, a_):   # 返回偏短
            return a_[:-1]

    monkeypatch.setattr(reg, "list_ops", lambda: {"badop": {}})
    monkeypatch.setattr(reg, "load", lambda name: BadMod.apply)
    assigned, info = T.ops_assign(ctx, ["badop"])
    assert assigned == [1, 2, 1]                 # 未被采纳
    assert "badop" in (info.get("rejected") or [])



# ---- solve_with_params：只报事实，1-based 口径 -----------------------------
def test_solve_with_params_reaches_toy_optimum():
    out = json.loads(T.solve_with_params(_ctx(), "ls", 2.0))
    assert out["P2"] >= 14.0 - 1e-9   # 贪心 10.0，ls 应到 14.0
    assert out["ΔE_相对P1"] >= 4.0 - 1e-9


def test_solve_with_params_rejects_unknown_algo():
    out = json.loads(T.solve_with_params(_ctx(), "xx", 1.0))
    assert "error" in out


def test_reopt_never_below_ls():
    out = json.loads(T.reopt(_ctx()))
    assert out["P2"] >= 14.0 - 1e-9


# ---- search_rules / counterfactual：需要知识库 ------------------------------
REPO = Path(__file__).resolve().parents[1]
KB_PATH = REPO / "knowledge_v2" / "knowledge.db"


def _kb_copy():
    import shutil
    import tempfile
    tmp = Path(tempfile.mktemp(suffix=".db"))
    shutil.copyfile(KB_PATH, tmp)
    return tmp


def test_search_rules_lists_active_rules():
    from knowledge_v2.knowledge_base import KnowledgeBase
    tmp = _kb_copy()
    kb = KnowledgeBase(db_path=tmp, read_only=False)
    try:
        out = json.loads(T.search_rules(_ctx(kb=kb), limit=5))
        assert out["共命中"] <= 5
        assert all("rule_id" in r for r in out["规则"])
    finally:
        kb.close()
        tmp.unlink(missing_ok=True)


def test_search_rules_without_kb_is_error():
    out = json.loads(T.search_rules(_ctx(), limit=5))
    assert "error" in out


def test_search_experiences_without_kb_is_error():
    out = json.loads(T.search_experiences(_ctx(), limit=3))
    assert "error" in out


def test_search_experiences_returns_similar_cases():
    from knowledge_v2.knowledge_base import KnowledgeBase
    tmp = _kb_copy()
    kb = KnowledgeBase(db_path=tmp, read_only=False)
    try:
        out = json.loads(T.search_experiences(_ctx(kb=kb), limit=3))
        assert "相似案例" in out
        assert out["共命中"] <= 3
        for row in out["相似案例"]:
            assert "delta_E" in row and "similarity" in row and "case_id" in row
    finally:
        kb.close()
        tmp.unlink(missing_ok=True)


def test_counterfactual_missing_rule_is_error():
    from knowledge_v2.knowledge_base import KnowledgeBase
    tmp = _kb_copy()
    kb = KnowledgeBase(db_path=tmp, read_only=False)
    try:
        out = json.loads(T.counterfactual(_ctx(kb=kb), "NO-SUCH-RULE"))
        assert "error" in out
    finally:
        kb.close()
        tmp.unlink(missing_ok=True)


# ---- knowledge_round：再跑一轮知识管线 --------------------------------------
def test_knowledge_round_without_kb_is_error():
    out = json.loads(T.knowledge_round(_ctx()))
    assert "error" in out


def test_knowledge_round_returns_p2_fact():
    from knowledge_v2.knowledge_base import KnowledgeBase
    tmp = _kb_copy()
    kb = KnowledgeBase(db_path=tmp, read_only=False)
    try:
        out = json.loads(T.knowledge_round(_ctx(kb=kb)))
        assert "P2" in out and "ΔE_相对当前最优" in out
        assert out["P2"] >= 14.0 - 1e-9 or out["P2"] >= 10.0  # 至少不崩、给出真实数字
    finally:
        kb.close()
        tmp.unlink(missing_ok=True)


# ---- 求解器旋钮：白名单钳制 ------------------------------------------------
def test_knob_clamp_bounds():
    assert T._clamp_knob("extra_restarts", 999) == 30
    assert T._clamp_knob("extra_restarts", -5) == 0
    assert T._clamp_knob("local_search_rounds", 100) == 6
    assert T._clamp_knob("local_search_rounds", 0) == 1
    assert T._clamp_knob("iterations", "abc") == (10 + 200) / 2   # 非法值→区间中值


def test_solve_assign_accepts_knobs():
    out = json.loads(T.solve_with_params(_ctx(), "ls", 2.0,
                                         local_search_rounds=4, extra_restarts=5, seed=7))
    assert out["P2"] >= 14.0 - 1e-9
    assert out["restarts"] == 5 and out["ls_rounds"] == 4 and out["seed"] == 7


def test_reopt_accepts_knobs():
    out = json.loads(T.reopt(_ctx(), restarts=3, seed=11))
    assert out["P2"] >= 14.0 - 1e-9
    assert out["restarts"] == 3


# ---- 算子选择：try_ops -----------------------------------------------------
def test_ops_assign_applies_available_operators():
    ctx = _ctx()
    out, info = T.ops_assign(ctx, None)
    assert len(out) == 2
    assert isinstance(info["库内可用"], list) and info["库内可用"]
    # op1 在 2x2 玩具上应改善或持平（只收改进）
    assert expected_damage(out, P2x2, V2) >= expected_damage(ctx["best_assign"], P2x2, V2) - 1e-9


def test_ops_assign_unknown_name_errors():
    try:
        T.ops_assign(_ctx(), ["no_such_op"])
        assert False, "应抛 ValueError"
    except ValueError:
        pass


def test_try_ops_public_reports_facts():
    out = json.loads(T.try_ops(_ctx()))
    assert "P2" in out and "ΔE_相对当前最优" in out


# ---- 经验回查：recall_experience -------------------------------------------
def test_recall_experience_filters_and_summarizes():
    ctx = _ctx()
    ctx["pool"].add({"state": {"gap": 0.2, "V": 0.0},
                     "action": {"type": "probe", "algorithm": "ls", "restarts": 20},
                     "outcome": {"delta_E": 0.5, "accepted": True}, "case": "c1"})
    ctx["pool"].add({"state": {"gap": 0.2, "V": 0.0},
                     "action": {"type": "try_ops", "operators": ["op1"]},
                     "outcome": {"delta_E": 0.0, "accepted": False}, "case": "c2"})
    out = json.loads(T.recall_experience(ctx, action_type="probe"))
    assert out["共"] == 1
    assert out["经验"][0]["params"]["restarts"] == 20
    assert out["本规模摘要"][0]["动作"] == "probe"


# ---- gap_profile：空间解剖 ---------------------------------------------------
def test_gap_profile_splits_space():
    out = json.loads(T.gap_profile(_ctx()))
    assert "交换可达增益_上界" in out and "结构缺口_合计" in out
    assert out["交换可达增益_上界"] >= 0 and out["结构缺口_合计"] >= 0
    assert "解读" in out


def test_inspect_state_merges():
    out = json.loads(T.inspect_state(_ctx()))
    assert out["P1"] == out["P2_当前最优"]
    assert "场景结构" in out and "未覆盖目标数" in out["场景结构"]


# ---- why_not：失败归因 ------------------------------------------------------
def test_why_not_without_failure():
    out = json.loads(T.why_not(_ctx()))
    assert "尚无失败探测" in out["结论"]


def test_why_not_reports_cause():
    ctx = _ctx()
    # 伪造一次失败探测（带结构差分）
    ctx["probes"] = [{"tool": "solve_with_params", "accepted": False, "delta_E": -0.5,
                      "E": 9.5,
                      "info": {"diff": {"targets_lost": [{"j": 1, "高价值": True}],
                                        "targets_gained": [],
                                        "high_value_uncovered": [[2, 10.0]]}}}]
    ctx["gap"] = 0.01
    out = json.loads(T.why_not(ctx))
    assert "归因" in out and "归因证据" in out
    assert out["最后一次失败"]["tool"] == "solve_with_params"


# ---- hypothesize：假设板 -----------------------------------------------------
def test_hypothesize_register_and_list():
    ctx = _ctx()
    out = json.loads(T.hypothesize(ctx, "块结构场景需要更大交换", "solve_with_params"))
    assert out["已登记"]["status"] == "未验证" and out["已登记"]["verify_tool"] == "solve_with_params"
    states = json.loads(T.hypothesize(ctx))
    assert len(states["假设板"]) == 1


def test_hypothesize_board_limit():
    ctx = _ctx()
    for i in range(5):
        T.hypothesize(ctx, f"假设{i}", "try_ops")
    out = json.loads(T.hypothesize(ctx, "第6条", "try_ops"))
    assert "error" in out


# ---- 规模分档：scale_bucket / summary(scale) / 简报分层 ----------------------
def test_scale_bucket_boundaries():
    from agent.memories import scale_bucket
    small = [[0.5] * 20 for _ in range(50)]        # 1000 格
    mid = [[0.5] * 300 for _ in range(200)]        # 60000 格
    big = [[0.5] * 200 for _ in range(500)]        # 100000 格
    assert scale_bucket(small, [1.0] * 20) == "小"
    assert scale_bucket(mid, [1.0] * 300) == "中"
    assert scale_bucket(big, [1.0] * 200) == "大"


def test_summary_scale_buckets_do_not_mix():
    """小规模与大规模的动作统计必须分开——这是 scene2_2 误杀教训的机制。"""
    p = ExperiencePool()
    p.add({"state": {"gap": 0.06, "scale": "小"},
           "action": {"type": "knowledge_round"},
           "outcome": {"delta_E": 0.0, "accepted": False}, "case": "s1"})
    p.add({"state": {"gap": 0.06, "scale": "大"},
           "action": {"type": "knowledge_round"},
           "outcome": {"delta_E": 3.6, "accepted": True}, "case": "b1"})
    s_small = p.summary("小")
    s_big = p.summary("大")
    assert s_small["fallback"] is False and s_small["scale_rows"][0]["有效率"] == 0.0
    assert s_big["fallback"] is False and s_big["scale_rows"][0]["有效率"] == 1.0


def test_summary_scale_falls_back_when_empty():
    p = ExperiencePool()
    p.add({"state": {"gap": 0.2, "scale": "小"},
           "action": {"type": "probe"},
           "outcome": {"delta_E": 1.0, "accepted": True}, "case": "c1"})
    s = p.summary("大")
    assert s["fallback"] is True          # 大档无数据 → 全局回退
    assert s["scale_rows"] == s["by_action"]


def test_brief_large_scale_converged_hint():
    """大例 + 收敛 gap 的简报必须提示 knowledge_round 值得验证（这正是 scene2_2 修复点）。"""
    import time as _t
    from agent.autonomous import AgentContext, _task_brief
    big = [[0.5] * 200 for _ in range(500)]
    ctx = AgentContext(big, [1.0] * 200, "big.json", 100.0, [1] * 500, _t.time() + 60)
    ctx.gap = 0.06
    ctx.scale = "大"
    brief = _task_brief(ctx)
    assert "大规模" in brief and "knowledge_round" in brief
    assert "不要因为'gap 档位低'就过早收尾" in brief


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
