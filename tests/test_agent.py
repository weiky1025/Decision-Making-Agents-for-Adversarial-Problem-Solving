"""agent 层单元测试：兜底求解器与主路径结构性质。

运行：python -m pytest tests/ -q
设计说明：不调真实 LLM——解析/钳制类纯函数直接喂构造输入；主路径测试在无 LLM
环境下验证降级链与 P2≥P1 结构保证。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.fallback import fast_greedy, solve_fast  # noqa: E402
from eval.score import expected_damage  # noqa: E402

P2x2 = [[0.8, 0.5], [0.9, 0.2]]
V2 = [10.0, 10.0]


# ---- 兜底求解器 ---------------------------------------------------------
def test_fast_greedy_returns_valid_assignment():
    P = [[0.8, 0.5], [0.9, 0.2]]
    a = fast_greedy(P, V2)
    assert len(a) == 2 and all(1 <= j <= 2 for j in a)


def test_solve_fast_reaches_optimal_on_toy_case():
    # 单靠贪心会陷入次优（10.0），但带局部搜索的 solve_fast 应达到最优 14.0
    a = solve_fast(P2x2, V2)
    assert expected_damage(a, P2x2, V2) >= 14.0 - 1e-9


def test_solve_fast_never_worse_than_greedy():
    a1 = fast_greedy(P2x2, V2)
    a2 = solve_fast(P2x2, V2)
    assert expected_damage(a2, P2x2, V2) >= expected_damage(a1, P2x2, V2) - 1e-9


def test_solve_fast_large_scale_is_fast():
    import random
    import time
    rng = random.Random(0)
    n, m = 500, 200
    P = [[rng.uniform(0.05, 0.9) for _ in range(m)] for _ in range(n)]
    V = [rng.uniform(1, 10) for _ in range(m)]
    t = time.time()
    a = solve_fast(P, V)
    dt = time.time() - t
    assert len(a) == n
    assert dt < 30, f"500x200 应远快于 30s，实际 {dt:.1f}s"
    assert expected_damage(a, P, V) / sum(V) > 0.9   # 占目标总价值 90%+


# ---- 主路径结构性质（无 LLM 环境下降级链 + P2≥P1）----------------------
def test_run_case_p2_never_worse_than_p1(monkeypatch):
    """主路径结构保证：① 基线出 P1 → 知识管线 + 自主反思 → 只收改进 ⇒ P2 ≥ P1。

    v6：LLM 不可用时 main 走「提示 + 知识管线降级」——本测试注入一个报错的假 LLM，
    把降级路径也一并验证（用户要求：LLM 不可用 → 提示 + 知识管线返回 P2）。
    输出必须：P2≥P1、长度正确、1-based。
    """
    import json
    import time
    import agent.main as core

    # 确保无真实 LLM 配置（降级路径由假 LLM 显式触发，不依赖环境）
    for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL",
              "API_KEY", "BASE_URL", "MODEL"):
        monkeypatch.delenv(k, raising=False)

    db = Path(__file__).resolve().parents[1] / "data" / "database"
    case = sorted(db.glob("*.json"))[0]
    d = json.loads(case.read_text(encoding="utf-8"))
    P, V = d["P"], d["v"]

    def broken_llm(messages, tools, timeout_s=60.0, max_tokens=700):
        return {"message": None, "finish_reason": None, "error": "test: no llm"}

    p1, p2, meta = core.run_case(P, V, case.name, llm_fn=broken_llm)
    e1, e2 = meta["P1"], meta["P2"]
    assert e2 >= e1 - 1e-9, f"P2({e2}) 应 ≥ P1({e1})"
    assert len(p1) == len(P) and len(p2) == len(P)
    assert all(1 <= j <= len(V) for j in p1 + p2), "输出应为 1-based 目标编号"
    phases = [j.get("phase") for j in meta["journal"]]
    assert "init_pipeline" in phases, phases
    # 两条合法路径：① 初判判低潜力 → 直接收尾（不调 LLM，无降级）；
    #               ② 初判未拦 → 走 agent，坏 LLM 触发降级补跑。
    tri = next((j for j in meta["journal"] if j.get("phase") == "triage"), None)
    if tri and tri.get("potential") == "low":
        assert "agent" not in phases
    else:
        assert "agent" in phases and "fallback_pipeline" in phases, phases



# ---- M8 写盘兜底 + H2 llm_fn 适配器 --------------------------------------
def test_sanitize_assign_clamps_and_fixes_length():
    from agent.main import _sanitize_assign
    # 正常解原样保留
    assert _sanitize_assign([1, 2, 1], 3, 2) == [1, 2, 1]
    # 越界下标钳到 1
    assert _sanitize_assign([1, 5, 0], 3, 2) == [1, 1, 1]
    # 长度不符 → 全 1 合规回退
    assert _sanitize_assign([1, 2], 3, 2) == [1, 1, 1]
    # 非整数 → 全 1
    assert _sanitize_assign(None, 2, 2) == [1, 1]


def test_adapt_llm_bridges_both_contracts():
    """H2：注入单一 llm_fn 时，适配器要同时满足 triage({content}) 与 autonomous({message}) 两种读法。"""
    from agent.main import _adapt_llm

    def triage_style(messages, timeout_s=10):
        return {"content": "hello", "error": None}

    def tools_style(messages, tools, timeout_s=60, max_tokens=700):
        return {"message": {"role": "assistant", "content": "world"},
                "finish_reason": "stop", "error": None}

    a1 = _adapt_llm(triage_style)
    r1 = a1([{"role": "user", "content": "x"}], timeout_s=5)        # triage 式调用
    assert r1["content"] == "hello" and r1["message"]["content"] == "hello"

    a2 = _adapt_llm(tools_style)
    r2 = a2([{"role": "user", "content": "x"}], tools=[], timeout_s=5)  # autonomous 式
    assert r2["message"]["content"] == "world" and r2["content"] == "world"

    assert _adapt_llm(None) is None
