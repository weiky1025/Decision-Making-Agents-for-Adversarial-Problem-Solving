#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自主 Agent 的工具层 tools.py（v9 收官版，架构始于 v6 2026-12-06）

每个工具 = 一个函数：(ctx, **参数) → 返回 JSON 字符串。
ctx 是执行上下文（见 autonomous.AgentContext），含：P / V / case_id / p1_E /
p1_assign / best_assign / best_E / kb / t_deadline / memory / pool。

与 autonomous.TOOL_SPECS 一一对应；本文件可脱离 Agent 循环单独测试。

工具一览（模型在 messages 里只会看到 SPECS 里的描述）：
    get_state          读当前状态（gap / V / 已接受改进 / 经验 / 剩余预算）
    analyze_scene      场景结构诊断（高价值目标覆盖 / 饱和武器 / 边际改进潜力）
    solve_with_params  指定算法+预算重解（ls / ga / pso / aco），返回 P2 与 ΔE
    reopt              求解器级重优化（多重启 ls + 元启发式轮试，只收改进）
    search_rules       知识库检索（按特征 / 关键词 / 全量三种）
    counterfactual     反事实回放：临时隔离某条规则后在真实基线上重跑知识管线

三层结构：
    内部 _xxx_assign/_xxx_eval 返回「分配方案 + 数据」——只供 main 的仲裁层（代码）使用；
    公开 xxx 只返回「事实数字」——这是模型能在 tool 结果里看到的东西。
    方案永远归求解器，模型只读事实、做决定。

对接约定（其他同学的工作）：
    - solver:  solve(P, V, SolveParams) → 1-based；solve_meta(P, V, params, algo) → 0-based
    - knowledge_v2.bridge.run_pipeline_1based(P, V, case_id, kb, baseline_E,
      baseline_assignment, time_budget=..., graph_mode="on") → (E, 1-based assign, trace)
    - eval.score.expected_damage(1-based assign, P, V) → float

两条硬纪律：
    1. 所有工具「只读不写」：不落库、不改主知识库。数据库类实验一律在临时副本上做。
    2. 所有工具「只报事实」：返回真实 P2 / ΔE，绝不向模型返回分配方案。
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# 单次重解类工具的时间上限（秒）。速度就是分数，工具必须短。
SOLVE_BUDGET_CAP_S = 4.0
REOPT_BUDGET_CAP_S = 12.0


def _router_enabled() -> bool:
    """V2.7 路由器开关；默认关，A/B 时设 KNOWLEDGE_ROUTER=1。"""
    return os.environ.get("KNOWLEDGE_ROUTER", "0").strip().lower() in {
        "1", "true", "on", "yes",
    }


def _ok(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def _err(msg: str) -> str:
    return _ok({"error": msg})


def _damage(assign: list[int], P, V) -> float:
    from eval.score import expected_damage
    return float(expected_damage(assign, P, V))


def _remaining(ctx: dict) -> float:
    return max(0.0, float(ctx.get("t_deadline", 0.0)) - time.time())




# ================================================================== 失败归因（2026-12-08）
def _gap_breakdown(ctx: dict) -> dict:
    """gap_profile 的数学内核（供 gap_profile 与 why_not 共用）。纯计算，不抛错路径由调用方兜。"""
    mat, val = ctx["P"], ctx["V"]
    cur = [int(x) for x in ctx["best_assign"]]
    n, m = len(mat), len(val)
    cov = [1.0] * m
    for i, j in enumerate(cur):
        cov[j - 1] *= (1.0 - mat[i][j - 1])
    cur_E = sum(val[j] * (1.0 - cov[j]) for j in range(m))
    exch = 0.0
    for i in range(n):
        j_cur = cur[i] - 1
        p_cur = mat[i][j_cur]
        gain_now = val[j_cur] * cov[j_cur] * p_cur
        best_gain = gain_now
        for j in range(m):
            g = gain_now if j == j_cur else val[j] * cov[j] * mat[i][j]
            if g > best_gain:
                best_gain = g
        exch += max(0.0, best_gain - gain_now)
    struct = []
    for j in range(m):
        best_p = max(mat[i][j] for i in range(n))
        ideal = val[j] * best_p          # 理想：该目标由最强单武器打一次的期望
        realized = val[j] * (1.0 - cov[j])
        if ideal > realized + 1e-9:
            struct.append({"j": j + 1, "V": round(val[j], 2),
                           "理想单发期望": round(ideal, 2), "当前": round(realized, 2),
                           "缺口": round(ideal - realized, 2)})
    struct.sort(key=lambda x: -x["缺口"])
    tot_v = float(sum(val)) or 1.0
    return {"cur_E": cur_E, "tot_v": tot_v, "exchange": exch,
            "struct_sum": sum(s["缺口"] for s in struct),
            "struct_top": struct[:5]}


def why_not(ctx: dict) -> str:
    """失败归因：把「最后一次失败的探测」的差分结构与「空间解剖」对上，直答"为什么没赚到"。

    ★ 动机（Beyond Scalar Rewards 的"反馈别名"最后一环）：ΔE≤0 的失败有四种完全不同的
    原因，单一标量无法区分。本工具给出事实化归因：
      A. 空间本就为零（gap 档位低、可捞积分微）→ 该收手，不是动作选错；
      B. 动作类型够不着（结构缺口占比高，本次是交换类动作）→ 换算子/知识管线；
      C. 拆东墙补西墙（targets_lost 集中）→ 换的不够好，需要更大范围的交换/结构动作；
      D. 无法归类（诚实报告）。
    """
    try:
        probes = ctx.get("probes") or []
        failed = [p for p in reversed(probes) if not p.get("accepted")]
        if not failed:
            return _ok({"结论": "尚无失败探测可归因", "建议": "先探测（solve_with_params / try_ops / knowledge_round）再问"})
        last = failed[0]
        diff = (last.get("info") or {}).get("diff") or {}
        lost = diff.get("targets_lost") or []
        gained = diff.get("targets_gained") or []
        hi_unc = diff.get("high_value_uncovered") or []
        gb = _gap_breakdown(ctx)
        gap = float(ctx.get("gap") or 0.0)
        exchange, struct = gb["exchange"], gb["struct_sum"]
        tool = str(last.get("tool"))

        # 分类
        reasons = []
        verdict = "D 无法归类"
        if gap and gap < 0.05 and (exchange + struct) / gb["tot_v"] < 0.05:
            verdict = "A 空间本就为零"
            reasons.append(f"gap={gap:.4f}，可捞空间 (交换{exchange:.1f}+结构{struct:.1f}) "
                           f"仅占总价值 {((exchange+struct)/gb['tot_v']):.2%}——不是动作选错，是没空间")
        elif struct > exchange * 1.5:
            verdict = "B 动作类型够不着"
            reasons.append(f"结构缺口({struct:.1f}) 显著大于交换可达({exchange:.1f})，"
                           f"而本次 {tool} 是交换/重解类动作——空间在结构侧，换 try_ops / knowledge_round")
        if lost and len(lost) <= max(2, len(gained)):
            verdict = "C 拆东墙补西墙" if verdict.startswith("D") else verdict
            reasons.append(f"本次探测丢弃了 {len(lost)} 个目标的覆盖（高价值 "
                           f"{sum(1 for x in lost if x.get('高价值'))} 个）来换 {len(gained)} 个——交换方向不对")
        if hi_unc:
            reasons.append(f"仍有 {len(hi_unc)} 个高价值目标未覆盖（j="
                           f"{[x[0] if isinstance(x, (list, tuple)) else x.get('j') for x in hi_unc[:3]]}）")
        return _ok({
            "归因": verdict,
            "归因证据": reasons or ["差分几乎为空（解没怎么变）且 gap 解剖无显著缺口"],
            "最后一次失败": {"tool": tool, "ΔE": round(float(last.get("delta_E") or 0), 4),
                          "pattern": diff.get("pattern", "")},
            "空间解剖": {"交换可达_上界": round(exchange, 2),
                       "结构缺口_合计": round(struct, 2)},
            "建议": ("收手（空间为零）" if verdict.startswith("A") else
                     "换动作类型（算子/知识管线）" if verdict.startswith("B") else
                     "换更大范围的交换（solve_with_params 提高 restarts/ls_rounds）" if verdict.startswith("C") else
                     "结合 inspect 的结构信息再判断"),
        })
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


# ================================================================== 假设板（2026-12-08）
def hypothesize(ctx: dict, claim: str = "", verify_tool: str = "", verify_args: str = "") -> str:
    """假设板：登记一条假设 + 它对应的验证动作，随后由代码按"该动作的结果"自动裁决。

    ★ 动机（harness s05 todo_write 的教训：它不增加执行能力，增加的是规划能力）：
    现在模型的思考只在 reason 里一次性陈述、跨轮丢失。假设板把"思考-验证-结论"变成显式
    状态：每条假设必须挂一个可验证动作（哪个工具+参数），工具执行后自动标记
    支持 / 推翻 / 未验证，最终随决策进 journal——事后可审计"模型提出了什么假设、命中率多少"，
    同时让跨用例经验池多一条"假设→结果"的可归因记录。
    """
    try:
        # 兼容 dict 与 AgentContext（后者没有 setdefault）
        hyps = ctx.get("hypotheses")
        if hyps is None:
            hyps = []
            try:
                setattr(ctx, "hypotheses", hyps)
            except (AttributeError, TypeError):
                ctx["hypotheses"] = hyps
        claim = str(claim or "").strip()
        if not claim:
            # 无参调用 = 查看假设板现状
            return _ok({"假设板": hyps, "用法": "hypothesize(claim=..., verify_tool=tool, verify_args=可选)"})
        if len(hyps) >= 5:
            return _err("假设板已满（≤5 条）——先消化已有假设或收尾")
        h = {"id": len(hyps) + 1, "claim": claim[:200],
             "verify_tool": str(verify_tool or "").strip() or None,
             "status": "未验证", "evidence": None}
        if verify_args:
            try:
                h["verify_args"] = json.loads(verify_args) if isinstance(verify_args, str) else verify_args
            except (json.JSONDecodeError, TypeError):
                h["verify_args"] = None
        hyps.append(h)
        return _ok({"已登记": h, "提示": "调用该验证动作后，假设板会自动给出 支持/推翻 裁决"})
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


# ================================================================== 合并观测（2026-12-08）
def inspect_state(ctx: dict) -> str:
    """合并 get_state + analyze_scene 的观测输出（一个工具、一次往返）。"""
    try:
        st = json.loads(get_state(ctx))
        sc = json.loads(analyze_scene(ctx))
        merged = {**st}
        merged["场景结构"] = sc
        return json.dumps(merged, ensure_ascii=False, default=str)
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


# ================================================================== 空间解剖（2026-12-08）
def gap_profile(ctx: dict) -> str:
    """剩余空间解剖：把 gap 拆成「交换可达」与「结构可达」两部分（纯数学，毫秒级）。

    ★ 动机（The Little Scientist 2026：结构化逐例诊断 > 标量适应度）：
    ΔE 只告诉你"这次探测没赚到"，但不告诉你"空间在哪"。本工具从数学上拆：
      - exchange_reachable：把每件武器挪到它边际贡献最高的目标，最多能拿多少
        （≈ 交换类动作的理论上限——如果它 ≈ 当前余量，说明换分配就能吃到）；
      - structure_potential：目标级"覆盖不足但仍有大价值"的部分
        （≈ 需要算子/知识管线改变结构才能吃到）；
      - top_gaps：按可捞增益排序的目标清单。
    """
    try:
        mat, val = ctx["P"], ctx["V"]
        cur = [int(x) for x in ctx["best_assign"]]
        n, m = len(mat), len(val)
        # 每件武器对当前解的价值贡献 vs 它能贡献的最大值
        cov = [1.0] * m
        for i, j in enumerate(cur):
            cov[j - 1] *= (1.0 - mat[i][j - 1])
        cur_E = sum(val[j] * (1.0 - cov[j]) for j in range(m))
        # 交换可达：逐武器取它对各目标的"单件边际增益"最大值，与现行比较
        exch = 0.0
        per_target_gain = [0.0] * m
        for i in range(n):
            j_cur = cur[i] - 1
            p_cur = mat[i][j_cur]
            own = val[j_cur] * cov[j_cur] * p_cur / max(1e-12, (1.0 - p_cur)) if p_cur < 1 else 0.0
            gain_now = val[j_cur] * cov[j_cur] * p_cur     # 该武器对现目标的边际贡献
            best_gain, best_j = 0.0, j_cur
            for j in range(m):
                if j == j_cur:
                    g = gain_now
                else:
                    g = val[j] * cov[j] * mat[i][j]       # 挪过去能带来的边际增益
                if g > best_gain:
                    best_gain, best_j = g, j
            exch += max(0.0, best_gain - gain_now)
            if best_j != j_cur:
                per_target_gain[best_j] += max(0.0, best_gain - gain_now)
        # 结构可达：每个目标"若独享全部武器"的价值 - 当前价值（上界意义的空间）
        struct = []
        for j in range(m):
            best_p = max(mat[i][j] for i in range(n))
            ideal = val[j] * (1.0 - (1.0 - best_p))     # 一件武器打它的期望
            realized = val[j] * (1.0 - cov[j])
            if ideal > realized + 1e-9:
                struct.append({"j": j + 1, "V": round(val[j], 2),
                               "理想单发期望": round(ideal, 2),
                               "当前": round(realized, 2),
                               "缺口": round(ideal - realized, 2)})
        struct.sort(key=lambda x: -x["缺口"])
        tot_v = sum(val)
        return json.dumps({
            "当前E": round(cur_E, 2),
            "总价值": round(tot_v, 2),
            "交换可达增益_上界": round(exch, 2),
            "结构缺口_合计": round(sum(s["缺口"] for s in struct), 2),
            "结构缺口_前5目标": struct[:5],
            "解读": ("交换可达占比高 → 试 solve_with_params（换分配）"
                     if exch > sum(s["缺口"] for s in struct) else
                     "结构缺口占比高 → 试 try_ops / knowledge_round（改结构）"),
        }, ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


# ================================================================== 解结构差分（2026-12-08）
def _coverage(mat, val, assign):
    """每个目标的未命中概率 cov[j] = Π(1 - p_ij)。"""
    cov = [1.0] * len(val)
    for i, j in enumerate(assign):
        cov[int(j) - 1] *= (1.0 - mat[i][int(j) - 1])
    return cov


def solution_diff(ctx: dict, cand: list[int], max_items: int = 5) -> dict:
    """解结构差分：比较候选解 vs 当前最优，输出"错在哪"的结构化事实。

    ★ 动机（ICML 2026《Beyond Scalar Rewards》的"反馈别名"）：只回一个标量 ΔE，
    不同的失败模式映射到同一个数，模型无法判断修正方向。这里把差异拆成：
        changed_weapons   —— 哪些武器的目标变了（附新旧目标的价值与命中率）
        targets_gained    —— 哪些目标覆盖率提升（含高价值标记）
        targets_lost      —— 哪些目标覆盖率下降（警告：换来的代价）
        high_value_uncov  —— 候选解里仍未覆盖的高价值目标（与 analyze_scene 同口径）
        pattern           —— 一句话结构摘要（供模型形成假设）
    只报事实，不做判断。
    """
    try:
        mat, val = ctx["P"], ctx["V"]
        cur = [int(x) for x in ctx["best_assign"]]
        cand = [int(x) for x in (cand or [])]
        n, m = len(mat), len(val)
        if len(cand) != n:
            return {"error": f"候选长度 {len(cand)} != {n}"}
        cov_cur = _coverage(mat, val, cur)
        cov_new = _coverage(mat, val, cand)
        vmax = max(val) if val else 1.0
        thr = sorted(val)[max(0, int(m * 0.8) - 1)] if m else 0.0
        changed = []
        for i in range(n):
            if cur[i] != cand[i]:
                oj, nj = cur[i] - 1, cand[i] - 1
                changed.append({
                    "w": i, "old_j": cur[i], "new_j": cand[i],
                    "old_V": round(val[oj], 2), "new_V": round(val[nj], 2),
                    "old_p": round(mat[i][oj], 3), "new_p": round(mat[i][nj], 3),
                })
        gained, lost = [], []
        for j in range(m):
            d = cov_cur[j] - cov_new[j]      # >0 = 未命中率下降 = 覆盖更好
            if d > 1e-9:
                gained.append({"j": j + 1, "V": round(val[j], 2),
                               "高价值": val[j] >= thr})
            elif d < -1e-9:
                lost.append({"j": j + 1, "V": round(val[j], 2),
                             "高价值": val[j] >= thr})
        high_unc = [(j + 1, round(val[j], 2)) for j in range(m)
                    if cov_new[j] >= 1.0 - 1e-12 and val[j] >= thr]
        # 一句话模式摘要
        bits = []
        if changed:
            bits.append(f"{len(changed)}件武器换了目标")
        if gained:
            g_hi = sum(1 for x in gained if x["高价值"])
            bits.append(f"覆盖改善{len(gained)}个目标（其中高价值{g_hi}个）")
        if lost:
            l_hi = sum(1 for x in lost if x["高价值"])
            bits.append(f"覆盖变差{len(lost)}个目标（其中高价值{l_hi}个）——这是代价")
        if high_unc:
            bits.append(f"仍有{len(high_unc)}个高价值目标未覆盖")
        if not bits:
            bits.append("解几乎没变")
        return {
            "changed_weapons": changed[:max_items],
            "changed_count": len(changed),
            "targets_gained": gained[:max_items],
            "targets_lost": lost[:max_items],
            "high_value_uncovered": high_unc[:3],
            "pattern": "；".join(bits),
        }
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:120]}


# ================================================================== 内部实现（返回方案）
# 求解器旋钮的白名单（超范围一律钳制；模型只报值，代码保证合法）
_KNOB_LIMITS = {
    "budget_s": (0.5, SOLVE_BUDGET_CAP_S),
    "local_search_rounds": (1, 6),      # ls 每轮 move/swap 趟数
    "extra_restarts": (0, 30),          # ls 多起点重启次数
    "iterations": (10, 200),            # ga/pso/aco 代数/迭代
    "seed": (0, 10**6),
}


def _clamp_knob(name: str, value) -> int | float:
    """把模型给的旋钮值钳制到白名单区间；非法值回退区间中值。"""
    lo, hi = _KNOB_LIMITS[name]
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = (lo + hi) / 2
    return max(lo, min(hi, v))


def solve_assign(ctx: dict, algorithm: str = "ls",
                 budget_s: float = 2.0,
                 local_search_rounds=None,
                 extra_restarts=None,
                 iterations=None,
                 seed=None) -> tuple[list[int], dict]:
    """重解并返回 (1-based assignment, info)。异常向上抛。

    求解器旋钮（全部白名单钳制，代码保证合法）：
        budget_s / local_search_rounds / extra_restarts / iterations（ga/pso/aco）/ seed。
    未提供的旋钮 = 与 solve_baseline 同档（公平对照）；提供则按提供值探索。
    """
    from solver.solver import SolveParams, solve
    P, V = ctx["P"], ctx["V"]
    algo = str(algorithm)
    if algo not in ("ls", "ga", "pso", "aco"):
        raise ValueError(f"未知算法 {algo}（只支持 ls/ga/pso/aco）")
    budget = min(float(budget_s), SOLVE_BUDGET_CAP_S, _remaining(ctx) - 2.0)
    if budget < 0.5:
        raise TimeoutError("剩余时间不足，放弃重解")
    budget = max(0.5, budget)
    p = SolveParams()
    p.extra_restarts = int(_clamp_knob("extra_restarts", extra_restarts)) \
        if extra_restarts is not None else (10 if len(P) * len(V) <= 2000 else 1)
    if local_search_rounds is not None:
        p.local_search_rounds = int(_clamp_knob("local_search_rounds", local_search_rounds))
    if seed is not None:
        p.seed = int(_clamp_knob("seed", seed))
    p.extras = {"algorithm": algo, "time_budget_s": budget,
                "iterations": int(_clamp_knob("iterations", iterations))
                if iterations is not None else 30}
    cand = solve(P, V, p)
    info = {"algorithm": algo, "budget_s": round(budget, 2),
            "restarts": p.extra_restarts, "ls_rounds": p.local_search_rounds, "seed": p.seed}
    if algo != "ls":
        info["iterations"] = p.extras["iterations"]
    return list(cand), info


def reopt_assign(ctx: dict,
                 restarts=None,
                 local_search_rounds=None,
                 seed=None) -> tuple[list[int], dict]:
    """求解器级重优化，返回 (best_1based_assign, info)。只收改进（相对 P1）。
    旋钮：restarts（多重启档位，默认按规模分档）/ local_search_rounds / seed。"""
    from solver.solver import SolveParams, solve
    from solver import metaheuristics
    P, V = ctx["P"], ctx["V"]
    n, m = len(P), len(V)
    budget = min(REOPT_BUDGET_CAP_S, _remaining(ctx) - 2.0)
    if budget < 1.0:
        raise TimeoutError("剩余时间不足，放弃重优化")
    budget = max(1.0, budget)
    p_ls = SolveParams()
    p_ls.extra_restarts = int(_clamp_knob("extra_restarts", restarts)) \
        if restarts is not None else (30 if n * m <= 2000 else 3)
    if local_search_rounds is not None:
        p_ls.local_search_rounds = int(_clamp_knob("local_search_rounds", local_search_rounds))
    if seed is not None:
        p_ls.seed = int(_clamp_knob("seed", seed))
    p_ls.extras = {"algorithm": "ls", "time_budget_s": budget}
    best = solve(P, V, p_ls)
    best_E = _damage(best, P, V)
    best_src = f"ls×{p_ls.extra_restarts}"
    for algo in ("ga", "pso", "aco"):
        if _remaining(ctx) < 3.0:
            break
        p_m = SolveParams()
        p_m.extras = {"algorithm": algo,
                      "time_budget_s": max(1.0, budget / 4.0), "iterations": 30}
        try:
            cand_0 = metaheuristics.solve_meta(P, V, p_m, algo)  # 0-based
            cand = [int(j) + 1 for j in cand_0]                 # ★ 统一 1-based
            e2 = _damage(cand, P, V)
            if e2 > best_E + 1e-12:
                best, best_E, best_src = cand, e2, algo
        except Exception:  # noqa: BLE001
            continue
    return list(best), {"来源": best_src, "预算秒": round(budget, 1),
                        "restarts": p_ls.extra_restarts}


def ops_assign(ctx: dict, names: list[str] | None = None
               ) -> tuple[list[int], dict]:
    """算子库精修（零 LLM）：对当前最优解逐个跑离线验收的启发式算子，只收改进。
    names 为空 = 全算子库。口径：devtool 算子按契约 0-based，边界处 -1/+1 转换
    （与 main.apply_ops 同款内核，收拢到这里，main 改为调用本函数——消除两处同义实现）。"""
    import devtool.registry as op_registry
    P, V = ctx["P"], ctx["V"]
    try:
        available = sorted(op_registry.list_ops().keys())
    except Exception:  # noqa: BLE001
        available = []
    use = [n for n in (names or available) if n in available]
    if not use:
        raise ValueError(f"无可用的算子（库内：{available or '空'}）")
    assigned = list(ctx["best_assign"])
    improved: list[str] = []
    rejected: list[str] = []
    n, m = len(P), len(V)
    for name in use:
        if _remaining(ctx) < 1.0:
            break
        try:
            fn = op_registry.load(name)
            assigned_0 = [int(x) - 1 for x in assigned]
            out = fn(P, V, assigned_0)
            # ★ 契约校验（M4）：LLM 生成的算子必须返回长度 n 的 0-based 合法下标；
            #   否则跳过并记 rejected，避免长度错/越界导致 E 虚高被误采纳、污染 P2。
            if not isinstance(out, (list, tuple)) or len(out) != n:
                rejected.append(name)
                continue
            cand = []
            ok = True
            for j0 in out:
                try:
                    j = int(j0) + 1
                except (TypeError, ValueError):
                    ok = False
                    break
                if not (1 <= j <= m):
                    ok = False
                    break
                cand.append(j)
            if not ok:
                rejected.append(name)
                continue
            if _damage(cand, P, V) > _damage(assigned, P, V) + 1e-12:
                assigned = cand
                improved.append(name)
        except Exception:  # noqa: BLE001  单个算子异常不致命，记为 rejected
            rejected.append(name)
    info = {"operators": use, "改进的算子": improved, "库内可用": available}
    if rejected:
        info["rejected"] = rejected
    return assigned, info


def counterfactual_eval(ctx: dict, rule_id: str
                        ) -> tuple[float, float, list[int], dict]:
    """反事实回放：临时副本上算「有/无该规则」的 P2。
    返回 (e_with, e_without, assign_without, info)。异常向上抛。

    基线永远是「真实 P1 解」——不许拿贪心冒充（v6 草稿的坑）。
    """
    from knowledge_v2.bridge import run_pipeline_1based
    from knowledge_v2.knowledge_base import KnowledgeBase
    kb = ctx.get("kb")
    if kb is None:
        raise RuntimeError("知识库不可用（本用例未挂载）")
    rid = str(rule_id or "").strip()
    if not rid:
        raise ValueError("缺少 rule_id（先用 search_rules 查规则ID）")
    if kb.get_rule(rid) is None:
        raise KeyError(f"规则不存在: {rid}")
    P, V = ctx["P"], ctx["V"]
    p1_E, p1_assign = float(ctx["p1_E"]), list(ctx["p1_assign"])
    remaining = _remaining(ctx)
    if remaining < 3.0:
        raise TimeoutError("剩余时间不足，无法完成反事实回放")
    tmp = Path(tempfile.mktemp(suffix=".db"))
    shutil.copyfile(Path(kb.path), tmp)
    kb2 = KnowledgeBase(db_path=tmp, read_only=False)
    try:
        tb = max(0.5, min(1.5, remaining / 3))
        e_with, _, _ = run_pipeline_1based(
            P, V, str(ctx.get("case_id", "")), kb2, p1_E, p1_assign,
            time_budget=tb, graph_mode="on")
        kb2.conn.execute(
            "UPDATE rules SET status='quarantined', updated_at=(SELECT CURRENT_TIMESTAMP) "
            "WHERE rule_id=?", (rid,))
        kb2.conn.commit()
        kb2._bump_version()
        e_without, a_without, _ = run_pipeline_1based(
            P, V, str(ctx.get("case_id", "")), kb2, p1_E, p1_assign,
            time_budget=tb, graph_mode="on")
    finally:
        kb2.close() if hasattr(kb2, "close") else None
        tmp.unlink(missing_ok=True)
    return float(e_with), float(e_without), list(a_without), {"rule_id": rid}


# ================================================================== 公开工具（只报事实）
def _gap_hint(gap: float) -> str:
    """把 gap 数值翻译成一句可读提示（经验值来自 v5 实测 gap 分布 0.06–0.25）。

    注意：这只是「提示」不是「闸门」——给模型参考，判断权仍在模型。
    """
    if gap >= 0.15:
        return "gap 较大：存在可观的改进空间，重解/重优化/知识调整都值得试。"
    if gap >= 0.10:
        return "gap 中等：有一定空间，优先找大动作（reopt / knowledge_round），小试探价值低。"
    return ("gap 较小（<0.10）：该解已接近理论上界，实测此类场景中重解类工具"
            "通常无收益——除非初始观测显示明显异常（如高价值未覆盖），"
            "直接 keep 是合理选择（可省下每轮 1~2s 的工具开销）。")


def get_state(ctx: dict) -> str:
    """读当前状态：gap（离松弛上界距离）、V（知识增益）、决策史、经验池、剩余预算。"""
    gap = float(ctx.get("gap", 0.0))
    out = {
        "规模": ctx.get("scale", "未知"),
        "P1": round(float(ctx.get("p1_E", 0.0)), 3),
        "P2_当前最优": round(float(ctx.get("best_E", 0.0)), 3),
        "已接受改进ΔE": round(float(ctx.get("best_E", 0.0)) - float(ctx.get("p1_E", 0.0)), 4),
        "gap": round(gap, 4),
        "gap_解读": _gap_hint(gap),
        "V_知识增益": round(float(ctx.get("v_gain", 0.0)), 4),
        "chosen": ctx.get("chosen", "baseline"),
        "剩余预算秒": round(_remaining(ctx), 1),
        "探测次数": len(ctx.get("probes") or []),
    }
    mem = ctx.get("memory")
    if mem is not None:
        out["本轮决策史"] = mem.recent(6)
    pool = ctx.get("pool")
    if pool is not None:
        out["经验池最近"] = pool.recent(4)
        try:
            out["经验池摘要_本规模"] = pool.summary(str(ctx.get("scale", "未知"))).get("scale_rows")
        except Exception:  # noqa: BLE001
            pass
        out["经验池_重解有效率"] = round(pool.success_rate("probe"), 2)
    try:
        import devtool.registry as op_registry
        out["可用算子"] = sorted(op_registry.list_ops().keys())
    except Exception:  # noqa: BLE001
        out["可用算子"] = []
    return _ok(out)


def recall_experience(ctx: dict, action_type: str = "", limit: int = 5) -> str:
    """跨用例经验回查：按动作类型（keep/probe/finish/disable/ops/knobs）过滤最近经验，
    返回「用例名 | gap | 动作+参数 | 收益」逐条明细。用于回答"这招在别的用例上管用吗"。"""
    pool = ctx.get("pool")
    if pool is None:
        return _err("经验池不可用")
    try:
        items = pool.recent() or []
        want = str(action_type or "").strip().lower()
        if want:
            items = [i for i in items
                     if str((i.get("action") or {}).get("type", "")).lower() == want]
        items = items[-max(1, int(limit)):]
        rows = []
        for it in items:
            st = it.get("state") or {}
            act = it.get("action") or {}
            out_o = it.get("outcome") or {}
            rows.append({
                "case": str(it.get("case", "?"))[:24],
                "gap": st.get("gap"), "V": st.get("V"),
                "action": act.get("type"),
                "params": {k: v for k, v in act.items() if k != "type"} or None,
                "accepted": out_o.get("accepted"),
                "ΔE": out_o.get("delta_E"),
            })
        try:
            summ = pool.summary(str(ctx.get("scale", "未知")))
        except Exception:  # noqa: BLE001
            summ = {"scale_rows": []}
        return _ok({"共": len(rows), "经验": rows,
                    "本规模摘要": summ.get("scale_rows")})
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


def analyze_scene(ctx: dict) -> str:
    """场景结构诊断：当前最优解视角下，哪些目标没有被打，哪些武器是哑弹。"""
    try:
        mat, val = ctx["P"], ctx["V"]
        assign = [int(x) for x in ctx["best_assign"]]
        n, m = len(mat), len(val)
        cov = [1.0] * m
        for i, j in enumerate(assign):
            cov[j - 1] *= (1.0 - mat[i][j - 1])
        uncovered = [j for j in range(m) if cov[j] >= 1.0 - 1e-12]
        thr = sorted(val)[max(0, int(m * 0.8) - 1)] if m else 0.0
        high_unc = [(j + 1, round(val[j], 2)) for j in uncovered if val[j] >= thr]
        wasted = sum(1 for j in range(m) if cov[j] < 0.05)
        potential = sum(val[j] * cov[j] * max(mat[i][j] for i in range(n))
                        for j in range(m))
        return _ok({
            "n": n, "m": m,
            "未覆盖目标数": len(uncovered),
            "高价值未覆盖目标": high_unc[:5],
            "饱和目标数": wasted,
            "大价值目标数": sum(1 for j in range(m) if val[j] >= thr),
            "边际改进潜力_估计": round(potential, 2),
        })
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


def _knowledge_features(ctx: dict) -> dict[str, float]:
    """懒加载 knowledge_v2 特征提取，避免 agent 启动时强依赖知识库。"""
    import sys

    kv2 = REPO_ROOT / "knowledge_v2"
    if str(kv2) not in sys.path:
        sys.path.insert(0, str(kv2))
    import features as feat_mod  # noqa: PLC0415
    import rethink as rethink_mod  # noqa: PLC0415

    return feat_mod.extract_features(
        ctx["P"], ctx["V"], rethink_mod.load_baseline_profile()
    )


def search_experiences(ctx: dict, limit: int = 3) -> str:
    """V2.7：检索相似历史 case 的结果（相似度/ΔE/chosen/有效规则）。"""
    try:
        kb = ctx.get("kb")
        if kb is None:
            return _err("知识库不可用（本用例未挂载）")
        from knowledge_v2.hybrid import similar_experiences  # noqa: PLC0415

        rows = similar_experiences(
            kb, _knowledge_features(ctx), limit=max(1, int(limit))
        )
        return _ok({"共命中": len(rows), "相似案例": rows})
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


def initial_observation(ctx: dict) -> dict:
    """P0：预取 get_state / analyze_scene 的关键字段，供任务简报一次注入。

    只读、确定性；返回紧凑 dict（不含决策史/经验池，避免简报膨胀）。
    单个观测失败只记 ``*_error``，不抛异常。
    """
    out: dict[str, Any] = {}
    try:
        st = json.loads(get_state(ctx))
        out["state"] = {
            k: st[k] for k in (
                "P1", "P2_当前最优", "已接受改进ΔE", "gap", "gap_解读",
                "V_知识增益", "chosen", "剩余预算秒", "探测次数", "可用算子",
            ) if k in st
        }
    except Exception as e:  # noqa: BLE001
        out["state_error"] = str(e)[:120]
    try:
        sc = json.loads(analyze_scene(ctx))
        out["scene"] = {
            k: sc[k] for k in (
                "n", "m", "未覆盖目标数", "高价值未覆盖目标", "饱和目标数",
                "大价值目标数", "边际改进潜力_估计",
            ) if k in sc
        }
    except Exception as e:  # noqa: BLE001
        out["scene_error"] = str(e)[:120]
    if ctx.get("kb") is not None:
        try:
            from knowledge_v2.hybrid import similar_experiences  # noqa: PLC0415

            out["similar"] = similar_experiences(
                ctx["kb"], _knowledge_features(ctx), limit=3
            )
        except Exception as e:  # noqa: BLE001
            out["similar_error"] = str(e)[:120]
    return out


def solve_with_params(ctx: dict, algorithm="ls", budget_s=3.0,
                      local_search_rounds=0, extra_restarts=-1,
                      iterations=0, seed=-1) -> str:
    """用指定算法+预算+旋钮重解 WTA，返回新解的 P2 与 ΔE（不修改当前解）。

    local_search_rounds / extra_restarts / iterations / seed 传 0 或 -1 = 用默认档；
    传值则按白名单钳制后生效（模型可以借此探索「同一算法不同参数」）。
    """
    try:
        def _opt(v, sentinel):
            return None if v in (sentinel, None) else v
        cand, info = solve_assign(
            ctx, algorithm, budget_s,
            local_search_rounds=_opt(local_search_rounds, 0),
            extra_restarts=_opt(extra_restarts, -1),
            iterations=_opt(iterations, 0),
            seed=_opt(seed, -1))
        cand_E = _damage(cand, ctx["P"], ctx["V"])
        return _ok({**info, "P2": round(cand_E, 3),
                    "ΔE_相对P1": round(cand_E - float(ctx.get("p1_E", cand_E)), 4)})
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


def reopt(ctx: dict, restarts=-1, local_search_rounds=0, seed=-1) -> str:
    """求解器级重优化：更高档多重启 ls → 时间富余再轮试 ga/pso/aco（各小段，只收改进）。
    旋钮同上：-1/0 = 默认档。"""
    try:
        def _opt(v, sentinel):
            return None if v in (sentinel, None) else v
        cand, info = reopt_assign(ctx,
                                  restarts=_opt(restarts, -1),
                                  local_search_rounds=_opt(local_search_rounds, 0),
                                  seed=_opt(seed, -1))
        cand_E = _damage(cand, ctx["P"], ctx["V"])
        return _ok({**info, "P2": round(cand_E, 3),
                    "ΔE_相对P1": round(cand_E - float(ctx.get("p1_E", cand_E)), 4)})
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


def try_ops(ctx: dict, names: str = "") -> str:
    """算子库精修（零 LLM）：对当前最优解跑启发式算子，返回 P2 与 ΔE、哪些算子有改进。
    names 为逗号分隔的算子名（空 = 全部）。先 get_state 的「可用算子」字段查看库内清单。"""
    try:
        use = [n.strip() for n in str(names).split(",") if n.strip()] or None
        cand, info = ops_assign(ctx, use)
        cand_E = _damage(cand, ctx["P"], ctx["V"])
        return _ok({**info, "P2": round(cand_E, 3),
                    "ΔE_相对当前最优": round(cand_E - float(ctx.get("best_E", cand_E)), 4)})
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


def search_rules(ctx: dict, query: str = "", feature_filter: str = "",
                 limit: int = 8) -> str:
    """检索知识库规则。三种用法（可组合）：
        - query 为空、filter 为空 → 列出全部 active 规则（按置信度降序）
        - feature_filter="gap,live_ratio" → 只列条件字段包含这些特征的规则
        - query="高价值" → 全文检索（FTS）
    """
    try:
        kb = ctx.get("kb")
        if kb is None:
            return _err("知识库不可用（本用例未挂载）")
        keys = ("rule_id", "condition", "action", "confidence", "evidence_count",
                "provenance", "scope")
        picked: list[dict] = []
        limit = max(1, int(limit))
        if query:
            ids = kb.search_text(str(query), top_k=limit)
            for rid in ids:
                r = kb.get_rule(str(rid))
                if r:
                    picked.append({k: r.get(k) for k in keys})
        else:
            wanted = [w.strip() for w in str(feature_filter).split(",") if w.strip()]
            for r in kb.list_rules(status="active"):
                cond = r.get("condition") or {}
                if wanted and not any(w in cond for w in wanted):
                    continue
                picked.append({k: r.get(k) for k in keys})
                if len(picked) >= limit:
                    break
        picked.sort(key=lambda r: -(float(r.get("confidence") or 0.0)))
        return _ok({"共命中": len(picked), "规则": picked[:limit]})
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


def counterfactual(ctx: dict, rule_id: str) -> str:
    """反事实回放：返回「有/无该规则」的 P2 与 ΔE。ΔE>0 表示去掉更好。只读主库。"""
    try:
        e_with, e_without, _a, info = counterfactual_eval(ctx, rule_id)
        delta = e_without - e_with
        return _ok({**info,
                    "P2_有该规则": round(e_with, 3),
                    "P2_去掉后": round(e_without, 3),
                    "ΔE_去掉后": round(delta, 4),
                    "裁决": "去掉更好" if delta > 1e-9 else
                            ("无影响" if abs(delta) <= 1e-9 else "保留更好")})
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])


# ------------------------------------------------------------------ 知识管线
def knowledge_round_assign(ctx: dict, graph_mode: str = "on") -> tuple[list[int], dict]:
    """在临时库副本上再跑一轮知识管线（以当前最优解为基线）。
    返回 (1-based assignment, info)。不写主库。异常向上抛。
    graph_mode：on/shadow/off（知识图谱扩展的三种模式，模型可探索）。"""
    from knowledge_v2.bridge import run_pipeline_1based
    from knowledge_v2.knowledge_base import KnowledgeBase
    kb = ctx.get("kb")
    if kb is None:
        raise RuntimeError("知识库不可用（本用例未挂载）")
    gm = str(graph_mode)
    if gm not in ("on", "shadow", "off"):
        gm = "on"
    remaining = _remaining(ctx)
    if remaining < 3.0:
        raise TimeoutError("剩余时间不足，放弃知识管线")
    tmp = Path(tempfile.mktemp(suffix=".db"))
    shutil.copyfile(Path(kb.path), tmp)
    kb2 = KnowledgeBase(db_path=tmp, read_only=False)
    try:
        _e, cand, trace = run_pipeline_1based(
            ctx["P"], ctx["V"], str(ctx.get("case_id", "")), kb2,
            float(ctx["best_E"]), list(ctx["best_assign"]),
            time_budget=max(0.5, min(1.0, remaining / 3)), graph_mode=gm,
            use_router=_router_enabled())
    finally:
        kb2.close() if hasattr(kb2, "close") else None
        tmp.unlink(missing_ok=True)
    return list(cand), trace


def knowledge_round(ctx: dict, graph_mode="on") -> str:
    """再跑一轮知识管线，返回新候选的 P2 与 ΔE（相对当前最优）。只报告，不落库。
    graph_mode=on/shadow/off：知识图谱扩展模式（可对比不同检索结构的效果）。"""
    try:
        cand, trace = knowledge_round_assign(ctx, graph_mode)
        cand_E = _damage(cand, ctx["P"], ctx["V"])
        return _ok({"P2": round(cand_E, 3),
                    "ΔE_相对当前最优": round(cand_E - float(ctx.get("best_E", cand_E)), 4),
                    "chosen": trace.get("chosen", "baseline"),
                    "graph_mode": graph_mode,
                    "命中规则数": len(trace.get("rules_retrieved") or [])})
    except Exception as e:  # noqa: BLE001
        return _err(str(e)[:120])
