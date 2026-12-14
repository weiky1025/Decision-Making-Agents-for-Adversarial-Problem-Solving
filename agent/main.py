"""反思式决策智能体总装（v9 收官版，2026-12-12；自主 Agent 架构始于 v6）

一条用例的流程：
  ① P1：基线求解（快贪心 → ls 求解器 → 算子精修，零 LLM）
  ② 初始知识管线（对接 knowledge_v2 知识库）：检索规则 → 知识候选 → 求解器重解 → 真实效果仲裁
  ③ 自主 Agent（autonomous.py）：把当前状态交给模型，模型自主调工具探索
     （读状态/场景诊断/试算法/重优化/查规则/反事实），输出最终决策
  ④ 代码仲裁：决策里带方案的（probe / disable）由代码按真实 P2 执行并只收改进
     ⇒ P2 ≥ P1 是结构保证；模型的每个动作都过数据裁判
  ⑤ 若决策要求隔离规则且确实有效 → 数据闸门（gate.py）在留出用例上回放，通过才落库

降级链（任何一层坏掉，输出仍合规）：
  LLM 不可用 → 打印提示 + 知识管线（含补跑一轮）返回 P2 → run_log 显式记账
  知识库异常 → 跳过②⑤；求解器异常 → fallback 快贪心

赛题契约（保留）：输入 --input 目录、输出 norethink/rethink 两份 JSON、
单例时间预算 CASE_BUDGET_S、每例知识库快照隔离（主库不被写脏）、1-based 输出。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "knowledge_v2"))  # knowledge_v2 内部扁平导入

import devtool.registry  # noqa: E402,F401  确保算子库可被 tools.ops_assign 加载
from agent import gate as gate_mod  # noqa: E402
from agent import tools as agent_tools  # noqa: E402
from agent import triage as triage_mod  # noqa: E402
from agent.autonomous import AgentContext, reflect_autonomous  # noqa: E402
from agent.fallback import fast_greedy  # noqa: E402
from agent.memories import ExperiencePool, Memory, scale_bucket  # noqa: E402
from eval.score import expected_damage  # noqa: E402
from solver.solver import SolveParams, solve  # noqa: E402

# 时间预算（秒）。速度分按排名，宁快勿长；CASE_BUDGET_S 是单用例硬上限。
CASE_BUDGET_S = 180.0
BASELINE_SOLVER_BUDGET_S = 3.0
INIT_PIPELINE_BUDGET_S = 1.5      # 初始知识管线单轮预算
FALLBACK_PIPELINE_ROUNDS = 2      # LLM 降级时知识管线补跑的轮数（≈v5 rules 两轮）
# V2.7 路由器：默认关，保持默认路径；A/B 时设 KNOWLEDGE_ROUTER=1。
KNOWLEDGE_ROUTER = os.environ.get("KNOWLEDGE_ROUTER", "0").strip().lower() in {
    "1", "true", "on", "yes",
}

# 进程级经验池：跨用例"状态→动作→收益"滑动窗口（L=20）。短期记忆每例重置。
_POOL = ExperiencePool(maxlen=20)


def _sanitize_assign(assign, n: int, m: int) -> list[int]:
    """写盘前 1-based 合法性兜底（M8）：长度必须 = n，元素必须落在 1..m。
    任何越界/非法项钳到 1；长度不符直接回退为全 1 的合规解（不写 0 分格式）。"""
    try:
        out = [int(x) for x in assign]
    except (TypeError, ValueError):
        return [1] * n
    if len(out) != n:
        return [1] * n
    return [j if 1 <= j <= m else 1 for j in out]


def _adapt_llm(llm_fn):
    """把注入的 llm_fn 适配成**同时兼容 triage 与 autonomous 两套契约**（H2）。

    背景：triage 调 `llm_fn(messages, timeout_s=...)` 期望 `{content}`；
    autonomous 调 `llm_fn(messages, tools, timeout_s=..., max_tokens=...)` 期望 `{message, finish_reason}`。
    默认 None 时两者各用自身默认实现（正确）；但注入单一 llm_fn 时必有一侧崩。
    返回 None 表示走默认；否则返回一个把返回 dict 补齐双键（content + message）的包装。
    """
    if llm_fn is None:
        return None

    def _wrapped(messages, tools=None, timeout_s=60.0, max_tokens=700):
        r = None
        try:
            if tools is not None:
                r = llm_fn(messages, tools, timeout_s=timeout_s, max_tokens=max_tokens)
            else:
                try:
                    r = llm_fn(messages, timeout_s=timeout_s, max_tokens=max_tokens)
                except TypeError:
                    r = llm_fn(messages, timeout_s=timeout_s)
        except TypeError:
            # 注入方只接受最基础签名（如 triage 式 (messages, timeout_s)）
            r = llm_fn(messages, timeout_s=timeout_s)
        r = dict(r or {})
        if "message" not in r and r.get("content") is not None:
            r["message"] = {"role": "assistant", "content": r.get("content")}
        if "content" not in r:
            msg = r.get("message") or {}
            r["content"] = msg.get("content")
        return r

    return _wrapped


# ---------------------------------------------------------------- P1 求解
def apply_ops(P, V, assigned, ops):
    """算子库精修（委托 tools.ops_assign——内核收拢一处，此处只做 P1 阶段调用）。

    口径：solver/knowledge 对外统一 1-based；devtool 算子按契约 0-based 读写 P，
    tools.ops_assign 内部完成 -1/+1 转换。
    """
    ctx = {"P": P, "V": V, "best_assign": list(assigned),
           "t_deadline": time.time() + 30}
    try:
        out, _info = agent_tools.ops_assign(ctx, ops or None)
        return out
    except Exception:  # noqa: BLE001  算子异常不致命（P1 保持原解）
        return assigned


def solve_baseline(P, V, t_deadline: float, algo: str = "ls"):
    """基线求解（P1 路径，零 LLM）：快贪心打底 → 求解器改善 → 取优。"""
    base = fast_greedy(P, V)  # 1-based 快贪心兜底
    if time.time() >= t_deadline:
        return base
    try:
        params = SolveParams()
        # 重启次数按规模分档（实测校准）：
        #   小规模(≤2000 格) = 10 次重启 → +0.5%，仅多耗约 40ms
        #   大规模(500×200) = 1 次（重启 10 次需 3s 且零增益）
        params.extra_restarts = 10 if len(P) * len(V) <= 2000 else 1
        params.extras = {"algorithm": algo, "time_budget_s": BASELINE_SOLVER_BUDGET_S}
        cand = solve(P, V, params)  # 1-based
        if expected_damage(cand, P, V) > expected_damage(base, P, V) + 1e-12:
            base = cand
    except Exception as e:  # noqa: BLE001  正式求解器异常不致命
        print(f"[降级] 求解器失败({algo}): {e!r}", file=sys.stderr)
    return base


# ---------------------------------------------------------------- 初始知识管线
def run_initial_pipeline(P, V, case_id, kb, t_deadline, p1_assign, p1_E,
                         rounds: int = 1):
    """检索规则 → 知识候选 → 求解器重解 → 真实效果仲裁。只收改进。

    返回 (best_assign, best_E, state)。state 供 AgentContext：gap / V / chosen。
    state 的计算口径沿用 v5 observe：
        gap = (ub − E)/ub，ub ≈ v_total × upper_bound_ratio（trace.features）；
        V   = (chosen 候选 E − P1)/P1。
    """
    best, best_E = list(p1_assign), float(p1_E)
    state = {"gap": 0.0, "V": 0.0, "chosen": "baseline"}
    if kb is None:
        return best, best_E, state
    from knowledge_v2.bridge import run_pipeline_1based  # noqa: E402
    trace = {}
    for _ in range(max(1, int(rounds))):
        remaining = t_deadline - time.time()
        if remaining < 3.0:
            break
        try:
            _e, cand, trace = run_pipeline_1based(
                P, V, case_id, kb, best_E, list(best),
                time_budget=max(0.5, min(INIT_PIPELINE_BUDGET_S, remaining / 3)),
                graph_mode="on", use_router=KNOWLEDGE_ROUTER)
            cand_E = expected_damage(cand, P, V)
            if cand_E > best_E + 1e-12:
                best, best_E = list(cand), cand_E
        except Exception as e:  # noqa: BLE001  知识管线异常不致命
            print(f"[降级] 知识管线异常: {e!r}", file=sys.stderr)
            break
    # ---- 状态采样（gap / V），供模型的任务简报
    trace = trace or {}
    feats = trace.get("features") or {}
    try:
        if feats.get("upper_bound_ratio") and feats.get("v_total"):
            ub = float(feats["v_total"]) * float(feats["upper_bound_ratio"])
            state["gap"] = round(max(0.0, (ub - best_E) / ub), 4) if ub > 0 else 0.0
        elif p1_E > 0:
            state["gap"] = round(max(0.0, (best_E - p1_E) / p1_E), 4)
    except (TypeError, ValueError):
        pass
    try:
        cand_E = None
        for c in trace.get("candidates") or []:
            if c.get("strategy") == trace.get("chosen") and c.get("E") is not None:
                cand_E = float(c["E"])
        if cand_E is not None and p1_E > 0:
            state["V"] = round((cand_E - p1_E) / p1_E, 4)
        state["chosen"] = str(trace.get("chosen", "baseline"))
        state["rules_retrieved"] = list(trace.get("rules_retrieved") or [])
        # ★ v8.5（免费证据）：初轮管线已经真实评估过的候选清单——
        #   任一候选超过基线即"知识侧有油水"，无需再跑探针复验。
        state["init_candidates"] = [
            {"strategy": str(c.get("strategy")),
             "E": round(float(c["E"]), 3),
             "delta_ratio": round((float(c["E"]) - p1_E) / max(p1_E, 1e-9), 6)}
            for c in (trace.get("candidates") or [])
            if c.get("E") is not None
        ]
        state["init_best_strategy"] = str(trace.get("chosen", "baseline"))
    except (TypeError, ValueError):
        pass
    return best, best_E, state


# ---------------------------------------------------------------- 自主反思（③④⑤）
def solve_autonomous(P, V, case_id, p1_assign, p1_E, t_deadline, kb, pool=None,
                     llm_fn=None, holdout_cases=None, use_triage=True):
    """自主 Agent 反思 + 代码仲裁 + 闸门。返回 (best_assign, journal)。

    模型的决策四类（数据裁判在代码侧）：
        keep    → 不动
        finish  → 不动（模型认为探索已得最优；改进已在 probe/reopt 工具执行时被代码采纳）
        probe   → 代码用指定算法重解一次，真实 P2 改进才收
        disable → 代码在真实基线上做反事实回放，去掉后更好才收；再过闸门落库
    """
    # ② 初始知识管线：Agent 的起点（也是 LLM 降级时的 P2 来源之一）
    pool = pool if pool is not None else ExperiencePool(maxlen=20)
    # ★ H2：把注入的 llm_fn 适配成 triage/autonomous 双契约兼容（None 时保持 None 走默认）。
    llm_fn = _adapt_llm(llm_fn)
    best, best_E, state = run_initial_pipeline(P, V, case_id, kb, t_deadline,
                                               p1_assign, p1_E, rounds=1)
    journal: list[dict] = [{"phase": "init_pipeline", "P2": round(best_E, 3),
                            "gap": state.get("gap"), "V": state.get("V"),
                            "chosen": state.get("chosen")}]

    memory = Memory(maxlen=8)  # 短期记忆：本用例内滚动
    ctx = AgentContext(P, V, case_id, p1_E, p1_assign, t_deadline, kb,
                       memory=memory, pool=pool)
    ctx.best_assign, ctx.best_E = best, best_E
    ctx.gap = float(state.get("gap") or 0.0)
    ctx.v_gain = float(state.get("V") or 0.0)
    ctx.scale = scale_bucket(P, V)
    ctx.chosen = str(state.get("chosen", "baseline"))
    ctx.init_state = state            # ★ 初轮管线 trace 摘要（初判的"免费证据"来源）

    # ②½ 初判（v8）：轻量真实探测 + 潜力裁决。探测候选照常仲裁采纳；
    #     低潜力 → 直接收尾（P2≥P1 由仲裁保证）；预算与路径建议注入 ctx。
    triage_rec = None
    if use_triage:
        triage_rec = triage_mod.triage(ctx, llm_fn=llm_fn)
        for name, (cand, cand_E) in (triage_rec.get("candidates") or {}).items():
            if cand_E > ctx.best_E + 1e-12:
                ctx.best_assign, ctx.best_E = list(cand), cand_E
        ctx.triage = triage_rec
        journal.append({"phase": "triage",
                        "potential": triage_rec.get("potential"),
                        "source": triage_rec.get("source"),
                        "llm_used": triage_rec.get("llm_used"),
                        "llm_calls": triage_rec.get("llm_calls"),
                        "rule_advice": triage_rec.get("rule_advice"),
                        "confidence": triage_rec.get("confidence"),
                        "consistency": triage_rec.get("consistency"),
                        "evidence_paths": triage_rec.get("evidence_paths"),
                        "path_labels": triage_rec.get("path_labels"),
                        "first_action": triage_rec.get("first_action"),
                        "floor_note": triage_rec.get("floor_note"),
                        "elapsed_s": triage_rec.get("elapsed_s"),
                        "evidence": triage_rec.get("evidence"),
                        "reason": triage_rec.get("reason"),
                        "P2_after": round(ctx.best_E, 3)})
        # ★ v8.4：low → 初判结论写入 messages（留审计痕迹）但不再次调模型，立即返回；
        #   medium/high → 初判消息进 messages，进入主反思循环。
        #   注意：只有"初判由模型裁决"（llm_used）时才短路——规则兜底的 low 说明模型
        #   不可用，应走主循环的降级通道，避免整例零模型参与。
        if triage_rec.get("potential") == "low" and triage_rec.get("llm_used"):
            from agent.autonomous import AutonomousAgent, _task_brief, _triage_message
            _ag = AutonomousAgent(ctx, llm_fn=llm_fn)      # 不 run()：不发起模型调用
            _ag.messages.append({"role": "user", "content": _task_brief(ctx)})
            _ag.messages.append({"role": "user", "content": _triage_message(ctx)})
            print(f"[初判] {case_id} 低潜力（模型裁决）→ 结论入 messages，跳过主反思（省时）",
                  file=sys.stderr)
            journal.append({"phase": "agent_skipped",
                            "reason": "triage=low（模型裁决），结论已写入 messages 未再调用模型",
                            "llm_calls": triage_rec.get("llm_calls"),
                            "messages_len": len(_ag.messages),
                            "triage_message": _triage_message(ctx)[:600]})
            return ctx.best_assign, journal

    # ③ 自主反思
    decision = reflect_autonomous(ctx, llm_fn=llm_fn)
    journal.append({"phase": "agent", **decision})

    # ---- 降级：LLM 不可用 → 打印提示 + 知识管线补跑（用户要求：提示 + 知识管线返回 P2）
    if decision.get("degraded"):
        print(f"[提示] LLM 不可用（{decision.get('degraded_reason')}），"
              f"本用例改由知识管线返回 P2：{case_id}", file=sys.stderr)
        b2, e2, st2 = run_initial_pipeline(P, V, case_id, kb, t_deadline,
                                           ctx.best_assign, ctx.best_E,
                                           rounds=FALLBACK_PIPELINE_ROUNDS)
        if e2 > ctx.best_E + 1e-12:
            ctx.best_assign, ctx.best_E = b2, e2
        journal.append({"phase": "fallback_pipeline", "P2": round(ctx.best_E, 3),
                        "ran_rounds": FALLBACK_PIPELINE_ROUNDS})
        return ctx.best_assign, journal

    # ★ 模型在工具探索中已采纳的改进（probe 工具里「已采纳:true」）同步进仲裁
    best, best_E = ctx.best_assign, ctx.best_E

    # ④ 代码仲裁（数据裁判；模型的决策只是提案，是否落地看真实 P2）
    acted = {"type": decision.get("decision"), "accepted": False, "delta_E": 0.0}
    try:
        if decision["decision"] == "probe":
            cand, info = agent_tools.solve_assign(
                ctx, decision.get("algorithm", "ls"),
                extra_restarts=decision.get("restarts"),
                seed=decision.get("seed"))
            cand_E = expected_damage(cand, P, V)
            if cand_E > best_E + 1e-12:
                best, best_E = list(cand), cand_E
                acted.update(accepted=True, delta_E=round(cand_E - p1_E, 4),
                             algorithm=info.get("algorithm"),
                             restarts=info.get("restarts"))
        elif decision["decision"] == "disable":
            e_with, e_without, a_without, info = agent_tools.counterfactual_eval(
                ctx, decision["rule_id"])
            if e_without > best_E + 1e-12:
                best, best_E = list(a_without), e_without
                acted.update(accepted=True, delta_E=round(e_without - p1_E, 4),
                             rule_id=info.get("rule_id"))
                # ⑤ 闸门：动作有效的规则变更提案 → 留出用例回放 → 裁决落库
                if kb is not None:
                    holdout = holdout_cases if holdout_cases is not None \
                        else gate_mod.make_holdout_cases(limit=8)
                    if holdout:
                        verdict = gate_mod.validate_quarantine(
                            kb, decision["rule_id"], holdout)
                        applied = gate_mod.apply_verdict(kb, decision["rule_id"], verdict)
                        acted["gate"] = {"passed": verdict.get("passed"), "applied": applied}
                    else:
                        acted["gate"] = {"applied": "无留出用例，跳过"}
    except Exception as e:  # noqa: BLE001  仲裁失败 → 保持当前最优
        acted["error"] = repr(e)[:200]

    # 经验池：把这次「决策 → 实测收益」记成一条，供后续用例的 get_state 参考
    # ★ 2026-12-06 经验联通：工具探索中每一次已裁决的动作也入库（模型之后能 recall 到
    #   "哪类调参/算子在哪类场景被采纳过"）；最终决策另记一条。
    pool.add({"state": {"gap": ctx.gap, "V": ctx.v_gain, "scale": ctx.scale},
              "action": {"type": decision["decision"],
                         "rule_id": decision.get("rule_id"),
                         "algorithm": decision.get("algorithm"),
                         "restarts": decision.get("restarts"),
                         "seed": decision.get("seed")},
              "outcome": {"delta_E": acted["delta_E"], "accepted": acted["accepted"]},
              "case": case_id})
    for p in ctx.probes:
        pool.add({"state": {"gap": ctx.gap, "V": ctx.v_gain, "scale": ctx.scale},
                  "action": {"type": p.get("tool"),
                             **(p.get("info") or {})},
                  "outcome": {"delta_E": round(float(p.get("delta_E") or 0.0), 4),
                              "accepted": bool(p.get("accepted"))},
                  "case": case_id})
    memory.add({"action": {"type": decision["decision"]},
                "outcome": {"delta_E": acted["delta_E"],
                            "accepted": acted["accepted"]}})
    journal.append({"phase": "arbitration", **acted})
    return best, journal


# ---------------------------------------------------------------- 单用例总装
def run_case(P, V, case_id: str, ops: list[str] | None = None,
             algo: str = "ls", db_path: Path | None = None, llm_fn=None,
             pool=None, use_triage: bool = True):
    """一个用例：① 基线 P1 → ②③④⑤ 知识管线 + 自主反思 + 仲裁 → P2。

    pool：经验池（默认用进程级 _POOL；测试/驱动脚本可注入自己的池）。
    返回 (norethink 解, rethink 解, 日志)。
    """
    t0 = time.time()
    t_deadline = t0 + CASE_BUDGET_S

    # ① 基线 P1（零 LLM）
    p1 = solve_baseline(P, V, t_deadline, algo=algo)
    if ops:
        p1 = apply_ops(P, V, p1, ops)
    p1_E = expected_damage(p1, P, V)
    t_p1 = time.time() - t0

    kb = None
    if db_path is not None and Path(db_path).exists():
        from knowledge_v2.knowledge_base import KnowledgeBase  # noqa: E402
        kb = KnowledgeBase(db_path=Path(db_path), read_only=False)
    try:
        # ②③④⑤ 知识管线 + 自主反思 + 仲裁 → P2
        p2, journal = solve_autonomous(P, V, case_id, p1, p1_E, t_deadline, kb,
                                       pool if pool is not None else _POOL,
                                       llm_fn=llm_fn, use_triage=use_triage)
    finally:
        if kb is not None and hasattr(kb, "close"):
            kb.close()

    meta = {
        "t_p1_s": round(t_p1, 3),
        "t_total_s": round(time.time() - t0, 3),
        "P1": round(p1_E, 3),
        "P2": round(expected_damage(p2, P, V), 3),
        "journal": journal,
    }
    return p1, p2, meta


def main() -> int:
    ap = argparse.ArgumentParser(description="反思式决策智能体（v6 自主架构）")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个用例（调试用）")
    ap.add_argument("--ops", type=str, default="",
                    help="逗号分隔的算子库算子名（运行时零 LLM 精修）")
    ap.add_argument("--algo", choices=["ls", "ga", "pso", "aco"], default="ls",
                    help="基线求解算法（默认 ls）")
    ap.add_argument("--no-triage", action="store_true",
                    help="关闭开局初判（默认开启：低潜力用例直接收尾省时）")
    ap.add_argument("--no-case-isolation", action="store_true",
                    help="关闭每例知识库快照隔离（默认每例从主库快照，主库不被写脏）")
    args = ap.parse_args()

    cases = sorted(args.input.glob("*.json"))
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        print(f"[错误] {args.input} 下没有输入文件", file=sys.stderr)
        return 2

    for sub in ("norethink", "rethink"):
        (args.output / sub).mkdir(parents=True, exist_ok=True)

    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    log = []
    main_db = REPO_ROOT / "knowledge_v2" / "knowledge.db"
    for case in cases:
        try:
            data = json.loads(case.read_text(encoding="utf-8"))
            P = data.get("P") or data.get("damage_prob") or data.get("p")
            V = data.get("V") or data.get("value") or data.get("v")
            if P is None or V is None:
                raise ValueError("缺少 P 或 V")
            P = [[float(x) for x in row] for row in P]
            V = [float(x) for x in V]
        except Exception as e:  # noqa: BLE001
            print(f"[跳过] {case.name}: {e}", file=sys.stderr)
            continue
        case_db = None
        if not args.no_case_isolation and main_db.exists():
            case_db = Path(tempfile.mktemp(suffix=".db"))
            shutil.copyfile(main_db, case_db)
        p1, p2, meta = run_case(P, V, case.name, ops=ops, algo=args.algo,
                                db_path=case_db, use_triage=not args.no_triage)
        if case_db is not None:
            case_db.unlink(missing_ok=True)
        # ★ 写盘前 1-based 合法性校验（M8）：越界下标会写成 0 分格式，先钳制兜底。
        p1 = _sanitize_assign(p1, len(P), len(V))
        p2 = _sanitize_assign(p2, len(P), len(V))
        (args.output / "norethink" / case.name).write_text(
            json.dumps({"results": p1}), encoding="utf-8")
        (args.output / "rethink" / case.name).write_text(
            json.dumps({"results": p2}), encoding="utf-8")
        log.append({"case": case.name, **meta})
        print(f"[完成] {case.name}  P1={meta['P1']}  P2={meta['P2']}  {meta['t_total_s']}s")

    (args.output / "run_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
