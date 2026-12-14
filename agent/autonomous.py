#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""自主 Agent 核心 autonomous.py（v9 收官版，架构始于 v6 2026-12-06）

参考 Claude Code 的 agent loop：**模型是决策者，代码是执行器**。

    messages 只增不减 —— system + user(任务简报) + assistant(tool_calls) + tool 结果
    循环由模型终止   —— finish_reason != "tool_calls" 即模型决定收尾
    工具由模型选择   —— OpenAI tools/tool_calls 协议；无固定步骤、无固定轮数
    输出自由         —— 模型可自由思考，最后输出决策 JSON（keep / finish / probe / disable）

与 v5 确定性控制器（reflector.py）的区别：没有 observe→reflect→act 固定三段、
没有元认知闸门/确定性前置层/反事实枚举的硬编码顺序。这些「探索策略」现在都是
模型自己的事——它调哪些工具、调几次、何时收尾，由它判断。

保留的底线（赛题契约 + 数据裁判，不是死板，是裁判）：
    1. 时间预算：t_deadline 硬上限，每轮检查，超时立即收尾。
    2. 硬轮数兜底 MAX_ROUNDS：自主≠无限——防模型（或坏网关）失控空转。
    3. 空转提醒：同一工具连续 STALL_REPEAT 次 → 以 system 消息提醒收尾（不强制）。
    4. 所有工具的「方案类结果」（重解/重优化/反事实）由代码按真实 P2 仲裁落地，
       模型只收到事实数字；最终 P2 ≥ P1 是结构保证。
    5. LLM 不可用 → 打印提示，返回 degraded 标记，由 main 走知识管线降级。
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from agent import llm as llm_mod
from agent import tools as T
from agent.memories import ExperiencePool, Memory

# 兜底硬上限（防失控；正常由模型自己收尾）
MAX_ROUNDS = 8
# ★ 按规模的安全上界（2026-12-12 v9）：模型**自我收敛**为主，这里只是防失控的硬天花板。
#   大例上界放回 6——真有大空间时允许更深的探索；但靠"NoGain 自适应早停"(见下)保证
#   "没油水就早收"，故 6 是天花板而非常态，平均轮数仍低。
SAFE_ROUNDS_BY_SCALE = {"小": 3, "中": 4, "大": 6, "未知": 3}
# 自我收敛的硬提示线：连续无「显著收益」达到此数 → 代码在工具结果尾部强劝收尾（仍提示）
CONVERGE_NUDGE_STREAK = 2
# ★ 自适应早停（v9 降耗时核心）：连续无「显著收益」达到此轮数 → **下一轮不再给工具、强制收尾**。
#   有真收益（ΔE≥噪声线）会清零 streak，故有空间的例能一路跑到上界 6；没油水的例在 2~3 轮内收。
ADAPTIVE_STOP_STREAK = 3
# ★ high 档的连续无收益阈值（更耐噪，2026-12-12）：high 既然有真空间，就多容忍几轮噪声级小增益，
#   不因连续 3 次小 ΔE 就早停；只有连续 4 次才停。配合"high 豁免累计闸"，让 high 真能探得更深。
HIGH_STOP_STREAK = 4
# ★★ 累计收益门（v9，解决"单轮小增益能过线、累计没肉却跑满 6 轮"）：跑过 CUM_STOP_AFTER 轮后，
#   若【累计】agent 增益（相对进主循环时的最优）< P1 的 CUM_STOP_RATIO → 判定没肉、强制收尾。
#   阈值取 0.03% ≈ 单轮噪声(≈0.02%)的 1.5 倍：3 轮累计还不到这么多，说明被噪声主导、非真空间。
#   实测分界：scene2_1(gap 0.23, 真空间)前3轮已 +0.045%>门→继续深探；scene2_3/2_4 ≈0.008~0.01%→停。
#   ★ 注意：该门是"省的轮次 vs 真空间的收益"的取舍，阈值宁低勿高（宁可多跑一轮，别砍真增益）。
CUM_STOP_AFTER = 3
CUM_STOP_RATIO = 3e-4
# ★ 显著收益阈值：单次工具 ΔE 要 ≥ P1 的这个比例才算"有进展"、才清零无收益计数。
#   实测大例求解器/管线单轮噪声可达 P1 的 ~0.01%~0.02%，0.01% 可滤掉大部分噪声级增益。
#   ★ 教训（v8.7）：调到 0.08% 反而误伤真增益、模型更困惑——保持 0.01%，配合噪声感知反馈
#   （工具结果内联"增益评价"，让模型读数与提示一致）来引导收尾，而不是靠抬高阈值。
MEANINGFUL_GAIN_RATIO = 1e-4
# 单次 LLM 调用超时（千问关闭思维链后 3–6s；60s 留足余量）
LLM_TIMEOUT_S = 60.0
# 循环中单次 LLM 失败的重试次数（网关偶发 EOF/SSL 抖动；重试后仍失败才降级）
LLM_RETRY = 3
# 时间预算软线：剩余时间低于此值后不再发起新的 LLM 回合（留时间给仲裁与落盘）
DEADLINE_MARGIN_S = 20.0
# 同一工具连续 N 次 → 提醒收尾（不强制）
STALL_REPEAT = 3
# 模型可见的最大输出 token
MAX_TOKENS = 700
# ★ 收尾调用的输出上限（v9）：撤工具后的收尾轮只需一个决策 JSON + 一句 reason，
#   不需要长 summary。收紧到 200 可显著缩短该轮生成时间（实测收尾轮是单次最慢 3~5s）。
CLOSING_MAX_TOKENS = 200

# ------------------------------------------------------------------ 工具描述（模型看到的世界）
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "inspect",
        "description": "观测当前状态与场景结构（合并原 get_state + analyze_scene）：P1/P2、"
                       "已接受改进ΔE、gap、V、决策史、跨用例经验摘要、剩余预算、可用算子、"
                       "未覆盖/高价值未覆盖/饱和目标、边际改进潜力估计。"
                       "用于刷新状态或看结构——开局简报已含初始观测，除非解被改动过，否则不要重复调。",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "gap_profile",
        "description": "剩余空间解剖（纯数学，毫秒级）：把 gap 拆开——按目标列出'还有多少边际"
                       "增益可捞'（v·cov·max_p），并区分【交换可达】（把武器从低贡献目标挪到高贡献"
                       "目标就能拿）与【结构可达】（单件武器怎么挪都不够，需要算子/知识管线改变"
                       "整个分配结构）。回答『空间在哪、值不值得再试』。",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "solve_with_params",
        "description": "用指定算法+预算+求解器旋钮重解 WTA，返回 P2、ΔE 与结构差分（只报告）。"
                       "restarts 调到 20-30 即等价于原 reopt 的强化档。"
                       "ga/pso/aco 一般不如 ls，但分布不同，值得在 ls 停滞时一试。",
        "parameters": {"type": "object", "properties": {
            "algorithm": {"type": "string", "enum": ["ls", "ga", "pso", "aco"]},
            "budget_s": {"type": "number", "description": "时间预算秒，0.5~4"},
            "restarts": {"type": "integer", "description": "多起点重启 0~30（不传=默认档）"},
            "ls_rounds": {"type": "integer", "description": "局部搜索趟数 1~6"},
            "iterations": {"type": "integer", "description": "元启发式迭代 10~200"},
            "seed": {"type": "integer", "description": "随机种子 0~1000000"}},
            "required": ["algorithm"]}}},
    {"type": "function", "function": {
        "name": "try_ops",
        "description": "算子库精修（零 LLM、毫秒级）：对当前最优解跑离线验收的启发式算子，"
                       "只收改进，返回哪些算子有改进 + 结构差分。",
        "parameters": {"type": "object", "properties": {
            "names": {"type": "string", "description": "逗号分隔的算子名（空=全部）"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "search_rules",
        "description": "检索知识库规则（只读）：不传参=全部 active 规则；feature_filter 按条件字段过滤；"
                       "query 全文检索。用于判断规则侧是否有可疑项（配合 disable 决策）。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "feature_filter": {"type": "string"},
            "limit": {"type": "integer"}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "knowledge_round",
        "description": "以当前最优解为基线再跑一轮知识管线（规则检索→知识候选→求解器重解→真实P2仲裁），"
                       "返回新候选 P2、ΔE、结构差分。约 1~2 秒。graph_mode 可探索不同检索结构。",
        "parameters": {"type": "object", "properties": {
            "graph_mode": {"type": "string", "enum": ["on", "shadow", "off"]}},
            "required": []}}},
    {"type": "function", "function": {
        "name": "why_not",
        "description": "失败归因（毫秒级）：对最后一次失败的探测自动归因——"
                       "A 空间本就为零（该收手）/ B 动作类型够不着（换算子/知识管线）/ "
                       "C 拆东墙补西墙（换更大范围交换）/ D 无法归类。"
                       "把 ΔE≤0 从'一个数'变成'为什么'，别再盲试。",
        "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {
        "name": "hypothesize",
        "description": "假设板：登记一条假设 + 对应验证动作（claim + verify_tool + 可选 verify_args），"
                       "随后调用该验证动作时，代码会自动给假设标记 支持/推翻/未验证；"
                       "不传参=查看当前假设板。最多 5 条。"
                       "何时用：gap≥0.10 的复杂场景开口前 / 失败后仍想继续试 / 同一动作失败两次时必用。"
                       "假设板随决策进 journal，是评审可见的思考过程。",
        "parameters": {"type": "object", "properties": {
            "claim": {"type": "string", "description": "一句话假设，如'块结构场景需要2-opt级交换'"},
            "verify_tool": {"type": "string", "description": "验证动作工具名（solve_with_params/try_ops/knowledge_round）"},
            "verify_args": {"type": "string", "description": "验证动作参数（JSON 字符串，可空）"}},
            "required": []}}},
]

_RULES = """
【探索策略（经验参考，不是硬规定——你可以根据具体情况偏离）】
0. 任务简报附【初始观测】（状态+场景结构+经验先验），等价于开局调用一次 inspect；
   已有初始观测时不要重复调，除非解被改动过需要刷新。
1. ★ 空间定位：拿不准"还有没有空间"时，先调 gap_profile——它把剩余空间拆成
   【交换可达】（换分配就能拿，用 solve_with_params）和【结构缺口】（求解器够不着，
   用 try_ops / knowledge_round）。按它给的"解读"选动作类型，别盲试。
2. gap<0.10 的收敛场景实测"重解/算子/知识管线均无增益"是常态——读完初始观测，
   没有异常就直接输出决策。速度是评分项，每个盲试 1~2s 很贵。
3. gap 较大（≥0.15）时，动作顺序建议：try_ops（毫秒级）→ knowledge_round（1~2s，可换 graph_mode）
   → solve_with_params 调参（单变量对照：只改一个旋钮，如 restarts=20 或 seed=7；有效的写进 reason）。
4. 每种算法最多试一次，同类工具连续两次无收益就换思路或收尾。
   ★ 方案类工具结果都带「结构差分」：targets_lost 集中在同一批目标 = 拆东墙补西墙（换动作类型，
   不是换参数）；high_value_uncovered 一直不变 = 求解器结构够不着（用算子/知识管线）。
   把观察到的模式写进 reason。
5. 全流程有硬时间预算；简报、初始观测和每条工具结果的「▸提示」里都有剩余预算秒，
   紧张时优先收尾。
6. 跨用例经验（简报的[经验先验]）：某动作在本规模档有效率低就少花时间；有效率高的优先试。
7. ★ 失败别盲试：任一探测失败（ΔE≤0）后，先调 why_not 看归因——
   A 空间为零 → 直接收尾；B 够不着 → 换 try_ops / knowledge_round；C 拆东墙 → 提高 restarts/ls_rounds
   做更大范围交换。归因说"空间为零"还继续试 = 纯浪费预算（速度是评分项）。
8. ★ 假设板（hypothesize）的使用时机（满足其一就登记）：
   - 场景复杂（gap≥0.10 且规模为中/大）开口之前：先把你的判断写成假设；
   - 任一动作失败后你仍想继续试：先登记"这次失败说明什么、下一步该验什么"；
   - 同一类动作已失败两次：必须上板再行动（防盲目试错）。
   写法示例：hypothesize(claim="块结构场景缺 2-opt 级交换", verify_tool="solve_with_params",
   verify_args="{\"algorithm\":\"ls\",\"ls_rounds\":4}")——验证动作执行后代码会自动裁决
   支持/推翻。假设板进最终 journal，是评审看到的"思考过程"；只在 reason 里写等于没有记录。

【决策输出格式】当你认为探索够了，停止调用工具，直接输出一行 JSON：
{"decision": "keep|finish|probe|disable", "algorithm": "ls|ga|pso|aco（probe 时必填）",
 "restarts": "可选，整数", "seed": "可选，整数",
 "rule_id": "规则ID（disable 时必填）", "reason": "一句话依据", "summary": "反思总结"}
- keep    ：当前解已足够好，保持。
- finish  ：探索完成收尾（工具调用中被「已采纳:true」的改进已由代码自动收下）。
- probe   ：用指定算法（可带 restarts/seed）在更大预算下重解一次，由代码仲裁是否采纳。
- disable ：请求隔离某条拖后腿的规则（由代码在真实基线上验证，通过才生效）。
纪律：先观测再动手；绝不输出武器分配方案；不要编造 rule_id。
"""


def _prefetch_enabled() -> bool:
    """P0 开关：默认开启；AGENT_PREFETCH_OBS=0/false/off 可回退旧行为（A/B 用）。"""
    return os.environ.get("AGENT_PREFETCH_OBS", "1").strip().lower() not in {
        "0", "false", "off", "no", "n",
    }


def _experience_brief(pool, scale: str = "未知") -> str:
    """跨用例经验摘要（进任务简报）：第一个决策前，模型就带着"历史上什么动作有用"的先验。

    ★ 按规模分层：只给本用例规模档（小/中/大）的统计；该档无数据时全局回退并注明。
    动机（实测）：scene2_2（大例、gap 0.06）被"收敛档工具无效"的全局先验误杀，
    而多轮知识管线在大例上本有增量——先验必须按规模分桶，否则跨规模迁移会反向。
    """
    try:
        s = pool.summary(scale) if pool is not None else \
            {"total": 0, "by_action": [], "scale_rows": [], "fallback": True}
    except Exception:  # noqa: BLE001
        s = {"total": 0, "by_action": [], "scale_rows": [], "fallback": True}
    if not s["total"]:
        return ""
    rows = s.get("scale_rows") or s.get("by_action") or []
    head = (f"[经验先验] 本用例规模={scale}｜"
            + ("全局回退（该档暂无数据）" if s.get("fallback", True) and s["total"]
               else f"仅含{scale}规模历史")
            + f"，跨用例累计 {s['total']} 条：")
    lines = [head]
    for row in rows[:6]:
        g = f" 常见gap≈{row['常见gap档']}" if row.get("常见gap档") is not None else ""
        lines.append(f"  - {row['动作']}：尝试{row['尝试次数']}次 / 采纳{row['采纳次数']}次"
                     f" / 有效率{row['有效率']:.0%} / 平均ΔE{row['平均ΔE']:+.3f}{g}")
    return "\n".join(lines)


def _depth_advice(scale: str, gap: float) -> str:
    """按规模给探索深度建议（是建议不是闸门；模型可自由偏离）。"""
    if scale == "小":
        return ("小规模用例（≤2000 格）重解极快，但也几乎没有边际空间："
                "观测两轮后若无可测增量就收尾。")
    if scale == "大":
        return ("大规模用例（>60000 格）：单次工具已尽量便宜（knowledge_round 约 1s、算子毫秒级），"
                "而这些用例常常'大 gap 下藏着多轮知识管线的累计增量'——只要 knowledge_round / try_ops "
                "还拿到 ΔE>0，就继续连跑（实测单例最多靠多轮知识管线拿 +71）；"
                "一旦连续 2~3 次无正收益就自主收尾。不要因为'gap 档位低'就过早收尾，也别空转。")
    if scale == "中":
        return ("中等规模（2000–60000 格）介于两者之间：knowledge_round 与 try_ops "
                "优先，重解类工具只做一次对照。")
    return ("")


def _triage_message(ctx) -> str:
    """把初判结果写成一条显式消息（进入 messages，供主反思模型阅读）。

    ★ 单一决策者原则（v8.3）：初判不做最终裁决，只把「证据 + 初步判断 + 建议」交给
    主反思模型；主模型可采纳、可反驳——不同潜力档给出不同的行动指引。
    """
    tr = getattr(ctx, "triage", None)
    if not tr:
        return ""
    ev = tr.get("evidence") or {}
    pot = str(tr.get("potential"))
    conf = tr.get("confidence")
    lines = [
        "【初判结果（由另一个模型基于开局实测证据给出，供你参考；你可以采纳或反驳）】",
        f"- 潜力判定：{pot}（置信度 {conf}，来源 {tr.get('source')}）",
    ]
    # ★ 证据驱动：把三条路的实测数字和"哪几条撑起了这个档位"直接摆给模型（2026-12-12）
    kd, kd2, od = ev.get("knowledge_delta"), ev.get("knowledge_delta_shadow"), ev.get("ops_delta")
    parts = []
    if kd is not None:
        parts.append(f"知识管线={kd:.4%}")
    if kd2 is not None:
        parts.append(f"影子检索={kd2:.4%}")
    if od is not None:
        parts.append(f"算子库={od:.4%}")
    if ev.get("ls_delta") is not None:
        parts.append(f"ls强重启={ev['ls_delta']:.4%}")
    lines.append("- 三路实测：" + "｜".join(parts) if parts else "- 三路实测：无")
    ep_labels = tr.get("path_labels") or []
    if ep_labels:
        lines.append(f"- ★ 哪条路有大油水：{'、'.join(ep_labels)}"
                     "（档位主要由这些路撑起——建议优先沿这些路深入，别把功夫花在没油水的路上）")
    lines.append(f"- 初判理由：{(tr.get('reason') or '')[:160]}")
    # ⑥ 已探明的动作结果（主循环不必重复探测）
    probed = []
    if ev.get("init_candidates"):
        probed.append("初轮管线候选：" + "；".join(
            f"{c.get('strategy')} Δ={c.get('delta_ratio')}" for c in ev["init_candidates"][:4]))
    # 每次开局探针的诚实结果（正负都报）——省得主循环把同一动作再盲试一遍
    probed_cands = [pc for pc in (ev.get("probed_candidates") or [])
                    if pc.get("delta") is not None]
    if probed_cands:
        for pc in probed_cands:
            tag = "（已采纳）" if pc.get("adopted") else "（无改进）"
            extra = ""
            if pc.get("action") == "try_ops" and pc.get("improved"):
                extra = f" 有改进算子 {pc['improved']}"
            probed.append(f"{pc['action']} Δ={pc['delta']}{tag}{extra}")
    else:
        # 兼容旧证据字典（无 probed_candidates 字段时用离散信号拼装）
        if ev.get("ops_delta") is not None:
            probed.append(f"算子库扫描 ops_delta={ev['ops_delta']}"
                          + (f"（有改进：{ev.get('ops_improved')}，已采纳）"
                             if ev.get("ops_improved") else "（无改进）"))
        if ev.get("knowledge_delta_shadow") is not None:
            probed.append(f"知识 shadow 结构 kd={ev['knowledge_delta_shadow']}")
        if ev.get("ls_delta") is not None:
            probed.append(f"ls 强重启探针 ls_delta={ev['ls_delta']}")
    if ev.get("knowledge_source"):
        probed.append(f"知识探针来源：{ev['knowledge_source']}")
    if probed:
        lines.append("- 【已探明，勿重复】" + "；".join(probed))
    # ★ 不同潜力 → 不同应对（2026-12-12：证据驱动 + high 实质放开深探）
    route_tool = {"knowledge": "knowledge_round", "knowledge_shadow": "knowledge_round(graph_mode=shadow)",
                  "ops": "try_ops"}
    ep = tr.get("evidence_paths") or []
    top_route = ep[0] if ep else "knowledge"
    suggested = route_tool.get(top_route, "knowledge_round")
    if pot == "low":
        lines.append(
            "- 行动指引（low）：初判认为已无空间。若你同意，**直接输出 "
            '{"decision":"finish","reason":"..."} 立即收尾**（当前解即 P2）。'
            "若你不同意，你有 1 次工具调用机会提出反例（如 try_ops / knowledge_round 拿到 ΔE>0），"
            "随后必须收尾。不要盲试。")
    elif pot == "medium":
        lines.append(
            f"- 行动指引（medium）：有**少量**空间（撑起档位的是：{'、'.join(ep_labels) or '弱信号'}）。"
            f"建议先用 `{suggested}` 做一次实测验证——拿到 ΔE>0 就顺着这条再试 1 次；"
            "若两三次都落在噪声线内就收尾。**medium 不值得死磕**：验证一次、有肉再续、没肉就停。")
    else:  # high
        lines.append(
            f"- 行动指引（high）：有**显著**空间（撑起档位的是：{'、'.join(ep_labels) or '多路'}）。"
            f"**这是真值得深挖的例，放开探**：优先沿 `{suggested}` 这条路连续深入（如多轮 knowledge_round "
            "直到该路增量确实归零），中途即使某轮 ΔE 小也别急着停——high 的累计收益闸已豁免，"
            "只要该路还在滴增量就继续；每步用 hypothesize 登记你的判断，用 why_not 看失败的归因。"
            "但若该路**连续多次**（4 次以上）都无真收益，说明初判高估了，及时收尾。")
    return "\n".join(lines)


def _task_brief(ctx) -> str:
    """决策时刻的任务简报：把本用例的关键信号与对应的探索纪律摆在模型面前。

    ★ B 方案要点：代码不替模型判断（不拦截、不分叉），只负责"把路标和纪律说清楚"。
    ★ 经验联通（2026-12-06）：附上跨用例经验先验，让经验池真正影响第一个决策。
    ★ 按规模分层（2026-12-06）：先验只取本用例规模档；深度建议按规模给。
    模型仍有完全的偏离自由——纪律是默认路径，不是闸门。
    ★ P0：预取 get_state/analyze_scene 的关键字段，省掉开局两次 LLM 往返。
    """
    base = (f"用例 {ctx.case_id}：规模={ctx.scale}｜P1={ctx.p1_E:.3f} 初始知识管线后 "
            f"P2={ctx.best_E:.3f} gap≈{ctx.gap:.4f} V={ctx.v_gain:.4f} chosen={ctx.chosen}。")
    obs_block = ""
    if _prefetch_enabled():
        try:
            obs = T.initial_observation(ctx)
        except Exception as exc:  # noqa: BLE001  预取失败不影响简报
            obs = {"error": str(exc)[:120]}
        state = obs.get("state") or {}
        scene = obs.get("scene") or {}
        lines: list[str] = []
        if state:
            lines.append(
                f"P1={state.get('P1')} P2={state.get('P2_当前最优')} "
                f"已接受改进ΔE={state.get('已接受改进ΔE')} "
                f"gap={state.get('gap')} V={state.get('V_知识增益')} "
                f"chosen={state.get('chosen')} "
                f"剩余预算={state.get('剩余预算秒')}s"
            )
        if scene:
            lines.append(
                f"场景 n={scene.get('n')} m={scene.get('m')} "
                f"未覆盖={scene.get('未覆盖目标数')} "
                f"高价值未覆盖={scene.get('高价值未覆盖目标')} "
                f"饱和={scene.get('饱和目标数')} "
                f"边际潜力={scene.get('边际改进潜力_估计')}"
            )
        if state.get("可用算子"):
            lines.append("可用算子：" + ", ".join(
                str(x) for x in state.get("可用算子") or []
            ))
        similar = obs.get("similar") or []
        if similar:
            lines.append("相似历史 case：" + "；".join(
                f"{r.get('case_id')} ΔE={r.get('delta_E')} "
                f"chosen={r.get('chosen')} sim={r.get('similarity')}"
                for r in similar[:3]
            ))
        if obs.get("state_error"):
            lines.append(f"状态观测失败：{obs['state_error']}")
        if obs.get("scene_error"):
            lines.append(f"场景观测失败：{obs['scene_error']}")
        if obs.get("similar_error"):
            lines.append(f"相似案例检索失败：{obs['similar_error']}")
        obs_block = (
            "【初始观测（已预取，基于当前最优解；除非工具改变了最优解或预算，"
            "否则无需重复调用 get_state/analyze_scene）】\n" + "\n".join(lines)
        )
    exp = _experience_brief(ctx.pool, ctx.scale)
    adv = _depth_advice(ctx.scale, float(ctx.gap or 0.0))
    tri = ""
    is_high = False
    if getattr(ctx, "triage", None):
        tr = ctx.triage
        is_high = tr.get("potential") == "high"
        tri = (f"\n[初判摘要] 潜力={tr.get('potential')}"
               "（探索深度由你按『无正收益即收尾』自主把握；完整初判证据见下一条消息，可采纳可反驳）")
    if is_high:
        # ★ high 档纪律（2026-12-12）：不被 gap 收敛档带偏——初判已实测有显著空间，沿那条路深挖。
        tail = (
            "\n【本用例纪律】初判实测有**显著空间**（见下条初判消息的『哪条路有大油水』）。"
            "别被 gap 数值带偏：gap 小可能只是'已被吃掉的增量'，不代表没空间。"
            "优先沿初判指出的路深挖（多轮直到该路增量归零），用 hypothesize 登记判断。"
            + (("\n" + adv) if adv else ""))
    elif ctx.gap and ctx.gap < 0.10:
        tail = (
            "\n【本用例纪律】gap<0.10 属收敛场景：初始观测已给出状态与场景结构；"
            "若规模为小/中，无异常信号则尽快收尾（速度是评分项）。"
            + ("但你是大规模用例——收敛档不代表 knowledge_round 没有多轮增量，"
               "值得先跑 1–2 轮知识管线验证边际。" if ctx.scale == "大" else "")
            + (("\n" + adv) if adv else ""))
    elif ctx.gap and ctx.gap < 0.15:
        tail = (
            "\n【本用例纪律】gap 中等：先用 gap_profile 定位空间类型；"
            "优先 try_ops（毫秒级）与 knowledge_round（1~2s）；想调参就单变量对照（只改一个旋钮）。"
            + (("\n" + adv) if adv else ""))
    else:
        tail = (
            "\n【本用例纪律】gap 较大：先 gap_profile 看空间在『交换』还是『结构』上；"
            "然后把你的判断写成假设（hypothesize，挂验证动作）；再按 try_ops → knowledge_round → "
            "solve_with_params 单变量调参的顺序验证。有效的参数与假设裁决都会进 journal。"
            + (("\n" + adv) if adv else ""))
    return "\n".join(x for x in (base, obs_block, exp, tri, tail) if x)


class AgentContext:
    """一次自主反思的执行上下文。main 构建，tools 读写，Agent 生命周期内共享。

    同时支持属性访问（ctx.P）与映射访问（ctx["P"]）——tools 层用 dict 约定写成
    纯函数，这里用 __getitem__/get 做一层薄适配，两边都不必互改。
    """

    def __init__(self, P, V, case_id: str, p1_E: float, p1_assign: list[int],
                 t_deadline: float, kb=None, memory: Memory | None = None,
                 pool: ExperiencePool | None = None):
        self.P = P
        self.V = V
        self.case_id = case_id
        self.p1_E = float(p1_E)
        self.p1_assign = list(p1_assign)
        self.best_assign = list(p1_assign)   # 代码仲裁后的当前最优（只被代码写）
        self.best_E = float(p1_E)
        self.t_deadline = float(t_deadline)
        self.kb = kb
        self.memory = memory if memory is not None else Memory()
        self.pool = pool if pool is not None else ExperiencePool()
        self.gap = 0.0           # 初始知识管线的估计（main 写入）
        self.v_gain = 0.0        # 知识增益 V（main 写入；与价值向量 V 分开命名）
        self.scale = "未知"       # n×m 规模档（小/中/大；main 写入，经验先验按此取桶）
        self.chosen = "baseline"  # 初始知识管线选择
        self.probes: list[dict] = []   # 每次重解类工具的（工具, 结果）记录
        self.triage: dict | None = None    # 初判结果（main 写入；v8）
        self.hypotheses: list[dict] = []   # 假设板（hypothesize 工具写入）
        self.tool_log: list[dict] = []     # 每次工具调用的序号日志（供假设自动裁决对位）

    # ---- 映射协议：tools.py 的 dict 参数约定
    def __getitem__(self, key: str):
        return getattr(self, key)

    def get(self, key: str, default=None):
        return getattr(self, key, default)


_AGENT_SYSTEM = (
    "你是一个 WTA（武器-目标分配）指挥决策智能体的**自主反思者**。\n"
    "背景：基线求解器（局部搜索）已给出一个分配解（P1），知识管线已在其上跑过一轮给出当前最优。"
    "你的任务：通过调用工具自主探索，判断是否还有改进空间，并给出最终决策。\n"
    "你可以：观测状态与结构(inspect)、解剖剩余空间(gap_profile)、试算法/调参重解(solve_with_params)、"
    "跑算子库(try_ops)、再跑一轮知识管线(knowledge_round)、查知识规则(search_rules)。\n"
    "你看到的都是**事实数字**（P2/ΔE），看不到也无需看到具体的武器分配方案——方案归求解器。"
    "你只负责『判断该做什么』，执行与数据裁判在代码侧。\n"
    + _RULES
)


class AutonomousAgent:
    """模型驱动的自主反思 Agent。一次 run() 完成一个用例的反思决策。"""

    def __init__(self, ctx: AgentContext, llm_fn=None):
        self.ctx = ctx
        self.llm_fn = llm_fn or llm_mod.chat_tools   # 可注入假 LLM 做测试
        self.messages: list[dict] = [{"role": "system", "content": _AGENT_SYSTEM}]
        self.degraded = False
        self.degraded_reason = ""
        self.llm_calls = 0
        self.tool_calls = 0
        self.tool_seq: list[str] = []   # 工具调用序列（观测模型行为用）
        self.no_gain_streak = 0         # 连续无收益探测计数（A 方案：有采纳即清零）
        self._entry_E = None            # 进主循环时的最优 E（算累计 agent 增益，v9 累计收益门）

    # ------------------------------------------------------------ 纪律贴片（A 方案）
    def _hint(self) -> str:
        """把「剩余预算 + 连续无收益次数 + gap 档位建议」压成一行，贴在每条工具结果尾部。

        ★ 动机：纪律写在任务简报里会随上下文增长而「注意力衰减」，而 tool 结果永远
        是最新的——把纪律贴在最新观测上，模型每次读结果都会重新看到「该不该停」。
        ★ 约束：这只是提示，不拦截任何工具调用——自主性完整保留。
        只有 gap<0.10（收敛档）才催收尾；中等/大 gap 只报预算，不劝停。
        """
        ctx = self.ctx
        remaining = ctx.t_deadline - time.time()
        gap = ctx.gap
        # ★ high 档不被 gap 收敛档误催收尾（2026-12-12）：high 是真有大空间，gap 小可能是"已吃掉的增量"
        #   而非"没空间"。high 只在连续无收益达到 HIGH_STOP_STREAK 时才劝停，且措辞更克制。
        is_high = (getattr(ctx, "triage", None) or {}).get("potential") == "high"
        if is_high:
            if self.no_gain_streak >= HIGH_STOP_STREAK:
                tier, advice = "高潜力·已连续无收益", "该路可能已挖尽，可考虑收尾或换路"
            else:
                tier, advice = "高潜力", "按初判指出的路继续深挖"
        elif gap is not None and gap < 0.10:
            tier, advice = "收敛", "建议尽快收尾"
            if self.no_gain_streak >= 3:
                advice = "已多次无收益，建议立即输出决策"
        elif gap is not None and gap < 0.15:
            tier, advice = "中等", "优先大动作"
        else:
            tier, advice = "较大", "可继续探索"
        # 自我收敛强提示：连续无收益达到硬线 → 明确催收尾（不拦截，只提示）。high 用更宽容阈值。
        nudge_thr = HIGH_STOP_STREAK if is_high else ADAPTIVE_STOP_STREAK
        if self.no_gain_streak >= nudge_thr:
            advice = (f"⚠已连续 {self.no_gain_streak} 次无正收益——"
                      f"{'该路可能挖尽，可换路或收尾' if is_high else '空间大概率已尽，建议立即输出最终决策'}（速度是评分项）")
        board = ""
        if self.no_gain_streak >= 2 and not getattr(self.ctx, "hypotheses", None):
            board = "｜若还想再试：先 hypothesize 登记『失败说明了什么、下一步验什么』再行动"
        return (f"剩余预算{remaining:.0f}s｜连续无收益探测{self.no_gain_streak}次｜"
                f"gap档位：{tier}（{advice}）" + board)

    def _annotate(self, result_json: str) -> str:
        """给工具的 JSON 结果追加一行 ▸提示。非 JSON 结果原样返回。"""
        try:
            obj = json.loads(result_json)
        except (json.JSONDecodeError, TypeError):
            return result_json
        if not isinstance(obj, dict):
            return result_json
        obj["▸提示"] = self._hint()
        return json.dumps(obj, ensure_ascii=False)

    def _noise_aware(self, result_json: str, gain: float) -> str:
        """噪声感知反馈：把"这一轮到底算不算进展"直接写进工具结果，让模型读数与评价一致。

        ★ 动机（v8.7 实测教训）：模型看到 ΔE=+1.04（正数）就认为"还有收益"继续调工具，
        无视尾部"无进展请收尾"的提示——因为数值和提示打架，模型信数值。解法不是抬高
        阈值（0.08% 会误伤真增益），而是把判定**贴在数值旁边**：告诉模型"这个 +1.04
        在噪声内（<P1 的 0.01%），不算真进展"，它才会据此收尾。
        """
        try:
            obj = json.loads(result_json)
        except (json.JSONDecodeError, TypeError):
            return result_json
        if not isinstance(obj, dict):
            return result_json
        thr = self.ctx.p1_E * MEANINGFUL_GAIN_RATIO
        if gain <= 1e-12:
            verdict = "无改进（ΔE≤0，该动作没拿到更好解）"
        elif gain >= thr:
            verdict = f"有效进展（ΔE={gain:+.2f} ≥ 噪声线 {thr:.2f}，值得继续）"
        else:
            verdict = (f"噪声级（ΔE={gain:+.2f} < 噪声线 {thr:.2f}，"
                       f"≈求解器随机抖动，**不算真进展**；别把它当续跑理由）")
        obj["增益评价"] = verdict
        obj["噪声线"] = round(thr, 2)
        return json.dumps(obj, ensure_ascii=False)

    # ------------------------------------------------------------ 工具执行
    def _damage(self, assign: list[int]) -> float:
        from eval.score import expected_damage
        return float(expected_damage(assign, self.ctx.P, self.ctx.V))

    def _arbitrate(self, cand: list[int], e: float, tool: str,
                   info: dict, diff: dict | None = None) -> bool:
        """数据裁决：候选解严格优于当前最优 → 采纳。返回是否采纳。"""
        delta = e - self.ctx.best_E
        accepted = e > self.ctx.best_E + 1e-12
        merged_info = dict(info or {})
        if diff is not None:
            merged_info["diff"] = diff    # why_not 归因需要
        self.ctx.probes.append({"tool": tool, "E": e, "info": merged_info,
                                "accepted": accepted, "delta_E": delta})
        if accepted:
            self.ctx.best_assign = list(cand)
            self.ctx.best_E = e
        return accepted

    def _dispatch(self, name: str, args: dict) -> str:
        """执行模型发起的工具调用。返回给模型看的内容 = 事实数字。

        ★ 方案类工具（solve_with_params / try_ops / knowledge_round）的真实候选解
        立即过数据裁决（_arbitrate）：严格改进即采纳并刷新 ctx.best。模型看到
        的是 JSON 事实；方案本身永远不出现在 messages 里——模型提案、数据裁决。
        """
        ctx = self.ctx
        try:
            if name in ("inspect", "get_state", "analyze_scene"):
                # 兼容旧名（若模型幻觉调用旧工具名，仍能工作）
                return T.inspect_state(ctx)
            if name == "gap_profile":
                return T.gap_profile(ctx)
            if name == "solve_with_params":
                cand, info = T.solve_assign(
                    ctx, args.get("algorithm", "ls"), args.get("budget_s", 2.0),
                    local_search_rounds=args.get("ls_rounds"),
                    extra_restarts=args.get("restarts"),
                    iterations=args.get("iterations"),
                    seed=args.get("seed"))
                e = self._damage(cand)
                delta = e - ctx.best_E
                diff = T.solution_diff(ctx, cand)   # 先算差分（仲裁会更新 best_assign）
                acc = self._arbitrate(cand, e, name, info, diff)
                return json.dumps({**info, "P2": round(e, 3),
                                   "ΔE_相对当前最优": round(delta, 4),
                                   "结构差分": diff,
                                   "已采纳": acc}, ensure_ascii=False)
            if name == "reopt":
                # 兼容旧名：reopt 的强化档已并入 solve_with_params 的 restarts 旋钮；
                # 保留此分支仅为向后兼容（未在 TOOL_SPECS 声明，正常模型不会触发）。
                cand, info = T.reopt_assign(
                    ctx, restarts=args.get("restarts"),
                    local_search_rounds=args.get("ls_rounds"),
                    seed=args.get("seed"))
                e = self._damage(cand)
                delta = e - ctx.best_E
                diff = T.solution_diff(ctx, cand)
                acc = self._arbitrate(cand, e, name, info, diff)
                return json.dumps({**info, "P2": round(e, 3),
                                   "ΔE_相对当前最优": round(delta, 4),
                                   "结构差分": diff,
                                   "已采纳": acc}, ensure_ascii=False)
            if name == "try_ops":
                use = [n.strip() for n in str(args.get("names") or "").split(",") if n.strip()]
                cand, info = T.ops_assign(ctx, use or None)
                e = self._damage(cand)
                delta = e - ctx.best_E
                diff = T.solution_diff(ctx, cand)
                acc = self._arbitrate(cand, e, name, info, diff)
                return json.dumps({**info, "P2": round(e, 3),
                                   "ΔE_相对当前最优": round(delta, 4),
                                   "结构差分": diff,
                                   "已采纳": acc}, ensure_ascii=False)
            if name == "search_rules":
                return T.search_rules(ctx, args.get("query", ""),
                                      args.get("feature_filter", ""),
                                      int(args.get("limit", 8) or 8))
            # ---- 以下三条为「向后兼容别名」，**未在 TOOL_SPECS 声明**，正常模型不会触发；
            #   能力已由已声明工具/最终决策覆盖：经验检索已进任务简报(search_rules)；
            #   反事实已在最终 decision=disable 的仲裁路径执行。保留仅为兼容旧调用/测试。
            if name == "search_experiences":
                return T.search_experiences(ctx, int(args.get("limit", 3) or 3))
            if name == "recall_experience":
                return T.recall_experience(ctx, args.get("action_type", ""),
                                           int(args.get("limit", 5) or 5))
            if name == "counterfactual":
                e_with, e_without, a_without, info = T.counterfactual_eval(
                    ctx, args.get("rule_id", ""))
                acc = self._arbitrate(a_without, e_without, name, info)
                delta = e_without - e_with
                return json.dumps({**info,
                                   "P2_有该规则": round(e_with, 3),
                                   "P2_去掉后": round(e_without, 3),
                                   "ΔE_去掉后": round(delta, 4),
                                   "裁决": "去掉更好" if delta > 1e-9 else
                                           ("无影响" if abs(delta) <= 1e-9 else "保留更好"),
                                   "已采纳": acc}, ensure_ascii=False)
            if name == "why_not":
                return T.why_not(ctx)
            if name == "hypothesize":
                return T.hypothesize(ctx, args.get("claim", ""),
                                     args.get("verify_tool", ""),
                                     args.get("verify_args", ""))
            if name == "knowledge_round":
                cand, trace = T.knowledge_round_assign(ctx, args.get("graph_mode", "on"))
                e = self._damage(cand)
                delta = e - ctx.best_E          # ★ 先算 ΔE，再仲裁（仲裁会更新 best_E）
                diff = T.solution_diff(ctx, cand)
                acc = self._arbitrate(cand, e, name,
                                      {"chosen": trace.get("chosen", "baseline")}, diff)
                return json.dumps({
                    "P2": round(e, 3),
                    "ΔE_相对当前最优": round(delta, 4),
                    "chosen": trace.get("chosen", "baseline"),
                    "命中规则数": len(trace.get("rules_retrieved") or []),
                    "结构差分": diff,
                    "已采纳": acc}, ensure_ascii=False)
            return json.dumps({"error": f"未知工具 {name}"}, ensure_ascii=False)
        except Exception as e:  # noqa: BLE001
            return json.dumps({"error": str(e)[:120]}, ensure_ascii=False)

    # ------------------------------------------------------------ 最终决策解析
    @staticmethod
    def _parse_decision(text: str) -> dict | None:
        if not text:
            return None
        text = text.strip()
        obj = None
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            m = re.search(r"\{[^{}]*\"decision\"[^{}]*\}", text, re.S)
            if m:
                try:
                    obj = json.loads(m.group(0))
                except json.JSONDecodeError:
                    obj = None
        if not isinstance(obj, dict):
            return None
        d = str(obj.get("decision", "")).lower()
        if d not in ("keep", "finish", "probe", "disable"):
            return None
        out = {"decision": d,
               "reason": str(obj.get("reason", ""))[:300],
               "summary": str(obj.get("summary", ""))[:500]}
        if d == "probe":
            algo = str(obj.get("algorithm", "ls")).lower()
            if algo not in ("ls", "ga", "pso", "aco"):
                algo = "ls"
            out["algorithm"] = algo
            for k in ("restarts", "seed"):
                if obj.get(k) is not None:
                    try:
                        out[k] = int(obj[k])
                    except (TypeError, ValueError):
                        pass
        if d == "disable":
            rid = str(obj.get("rule_id") or "").strip()
            if not rid:
                return None
            out["rule_id"] = rid
        return out

    # ------------------------------------------------------------ 主循环
    def run(self) -> dict:
        """返回：
        {"decision": ..., "reason", "summary", "messages_len", "llm_calls",
         "tool_calls", "degraded": bool, "degraded_reason": str, "source": "autonomous"}
        """
        ctx = self.ctx
        self.messages.append({"role": "user", "content": _task_brief(ctx)})
        tri_msg = _triage_message(ctx)          # ★ 初判结果作为一条独立消息进入 messages
        if tri_msg:
            self.messages.append({"role": "user", "content": tri_msg})

        stall_tool, stall_count = None, 0
        decision: dict | None = None
        with_llm = 0
        # ★ 自我收敛（2026-12-11）+ 档位差异化（2026-12-12 学生修正）：
        #   - medium/low：按规模给上界，两道早停闸都启用；
        #   - **high**：真有大空间 → 给更高上界、**豁免累计收益闸**（允许一直探到有真收益为止），
        #     且连续无收益闸放宽（更耐噪）——让 high 真正比 medium 探得更深，而非只是标签。
        scale = getattr(ctx, "scale", "未知")
        tri = getattr(ctx, "triage", None) or {}
        pot = tri.get("potential")
        is_high = pot == "high"
        base_cap = max(1, min(MAX_ROUNDS, SAFE_ROUNDS_BY_SCALE.get(scale, 3)))
        if is_high:
            max_rounds = min(MAX_ROUNDS, base_cap + 2)      # high 多给 2 轮天花板
        else:
            max_rounds = base_cap
        # 档位感知的早停参数
        stop_streak_thr = HIGH_STOP_STREAK if is_high else ADAPTIVE_STOP_STREAK
        use_cum_gate = not is_high                          # high 豁免累计闸
        if pot == "low":                                    # 误进主循环的 low 仍 2 轮收
            max_rounds = min(max_rounds, 2)
        depth_note = ("初判判 high、且指明有显著空间——**放开探**：优先沿初判指出的那条路深挖，"
                      "直到该路增量确实归零再收（不会被'累计没肉'提前打断）。"
                      if is_high else
                      "按'无正收益即收尾'自主收尾，连续几轮 ΔE 落在噪声线内就尽早停。")
        self.messages.append({"role": "user", "content":
            f"[系统] 本轮为探索，**由你自主收尾**。安全上限 {max_rounds} 轮（天花板，非目标）；"
            f"速度是评分项。{depth_note}"})
        # ★ 累计收益门（v9）：记录进主循环时的最优 E，用于算"到目前为止 agent 累计捞了多少"。
        self._entry_E = ctx.best_E
        for rnd in range(1, max_rounds + 1):
            remaining = ctx.t_deadline - time.time()
            if remaining < DEADLINE_MARGIN_S:
                # 预算软线：剩余时间不足以再跑一轮完整 LLM 交互，强制收尾
                return self._finish({"decision": "keep",
                                     "reason": f"时间预算剩余 {remaining:.0f}s，代码兜底收尾",
                                     "summary": "deadline_margin"}, source="agent_deadline")
            # ★ 自适应早停：任一成立本轮就撤工具、强制收尾（省掉后续空转 LLM 往返）：
            #   (a) 连续无显著收益 ≥ 档位阈值（high 更耐噪）；
            #   (b) 累计收益闸（**仅非 high**）：跑够 CUM_STOP_AFTER 轮但累计增益仍没肉。
            cum_gain = (ctx.best_E - self._entry_E) if self._entry_E is not None else 0.0
            stop_a = self.no_gain_streak >= stop_streak_thr
            stop_b = use_cum_gate and (rnd > CUM_STOP_AFTER and cum_gain < ctx.p1_E * CUM_STOP_RATIO)
            adaptive_stop = stop_a or stop_b
            tools_now = [] if adaptive_stop else TOOL_SPECS
            # ★ 收尾轮（撤工具）只需一个决策 JSON，收紧输出上限以缩短生成时间（v9）。
            tok_now = CLOSING_MAX_TOKENS if adaptive_stop else MAX_TOKENS
            if adaptive_stop:
                why = (f"已连续 {self.no_gain_streak} 轮无显著收益" if stop_a
                       else f"已跑 {rnd-1} 轮但累计增益仅 {cum_gain:+.2f}（<噪声档 {ctx.p1_E*CUM_STOP_RATIO:.2f}）")
                self.messages.append({"role": "user", "content":
                    f"[系统] {why}，空间大概率已尽。**本轮请直接输出最终决策 JSON（一句话 reason 即可），不要再要求工具。**"})
            resp = self.llm_fn(self.messages, tools_now,
                               timeout_s=min(LLM_TIMEOUT_S, max(5.0, remaining - 3.0)),
                               max_tokens=tok_now)
            self.llm_calls += 1
            err = (resp or {}).get("error")
            for _retry in range(LLM_RETRY):
                if not err:
                    break
                # 网关偶发抖动（SSL EOF/瞬时 5xx）→ 短退避后重试一次，避免整案降级
                time.sleep(1.0)
                resp = self.llm_fn(self.messages, tools_now,
                                   timeout_s=min(LLM_TIMEOUT_S, max(5.0, remaining - 3.0)),
                                   max_tokens=tok_now)
                self.llm_calls += 1
                err = (resp or {}).get("error")
            if err:
                self.degraded = True
                self.degraded_reason = str(err)
                return self._finish({"decision": "keep",
                                     "reason": f"LLM 不可用：{err}", "summary": "degraded"},
                                    source="agent_degraded")
            msg = resp.get("message") or {}
            finish = resp.get("finish_reason")
            self.messages.append(msg)
            if finish != "tool_calls" or not msg.get("tool_calls"):
                decision = self._parse_decision(msg.get("content") or "")
                if decision is None and with_llm == 0:
                    return self._finish({"decision": "keep", "reason": "模型输出无法解析",
                                         "summary": "unparsable"}, source="agent_unparsable")
                break
            with_llm += 1
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                e_before = ctx.best_E
                result = self._dispatch(name, args)
                # 假设自动裁决：若本次工具正是某条假设的验证动作 → 按结果标记 支持/推翻
                if name in ("solve_with_params", "try_ops", "knowledge_round"):
                    try:
                        _payload = json.loads(result)
                        _accepted = bool(_payload.get("已采纳"))
                        for h in ctx.hypotheses:
                            if h.get("status") == "未验证" and h.get("verify_tool") == name:
                                h["status"] = "支持" if _accepted else "推翻"
                                h["evidence"] = {"tool": name, "ΔE": _payload.get("ΔE_相对P1",
                                               _payload.get("ΔE_相对当前最优")),
                                                 "已采纳": _accepted}
                    except (json.JSONDecodeError, TypeError):
                        pass
                self.ctx.tool_log.append({"i": len(self.ctx.tool_log), "tool": name,
                                          "accepted": (ctx.probes[-1].get("accepted")
                                                       if ctx.probes else None)})
                # A 方案 + 自我收敛：只有「显著」收益（≥P1 的 0.01%）才清零无收益计数，
                # 否则 +0.3 这种求解器噪声会一直续命、白烧到轮数上界（实测大例如此）。
                scheme_tool = name in ("solve_with_params", "reopt", "knowledge_round",
                                       "counterfactual", "try_ops", "probe")
                gain = ctx.best_E - e_before
                if scheme_tool:
                    if gain >= ctx.p1_E * MEANINGFUL_GAIN_RATIO:
                        self.no_gain_streak = 0
                    else:
                        self.no_gain_streak += 1
                    result = self._noise_aware(result, gain)   # 噪声感知：让读数与评价一致
                result = self._annotate(result)   # 纪律贴片：把最新状态贴在结果尾部
                self.messages.append({"role": "tool",
                                      "tool_call_id": tc.get("id", ""),
                                      "name": name, "content": result})
                self.tool_calls += 1
                self.tool_seq.append(name)
                stall_count = stall_count + 1 if name == stall_tool else 1
                stall_tool = name
                if stall_count >= STALL_REPEAT:
                    stall_count = 0
                    self.messages.append({"role": "user", "content":
                        f"[系统] 已连续 {STALL_REPEAT} 次调用 {name}。请停止重复，"
                        "根据已有观测输出最终决策 JSON。"})
        if decision is None:
            # ★ v9 降本（P0-A）：轮数用尽仍未收尾 → **不再额外发一次 LLM 强要决策**（实测 4~5s/次纯浪费）。
            #   已采纳的改进都在 ctx.best_E（P2 结构保证不受影响）；反思凭证靠已记录的
            #   llm_calls / tool_seq 仍完整可审计。直接以当前最优解收尾。
            return self._finish({"decision": "keep",
                                 "reason": f"已达轮数上限 {max_rounds}，以当前最优解收尾",
                                 "summary": "rounds_exhausted"}, source="agent_max_rounds")
        return self._finish(decision, source="autonomous")

    def _finish(self, decision: dict, source: str) -> dict:
        decision = dict(decision)
        decision["source"] = source
        decision["degraded"] = self.degraded
        decision["degraded_reason"] = self.degraded_reason
        decision["llm_calls"] = self.llm_calls
        decision["tool_calls"] = self.tool_calls
        decision["tool_seq"] = list(self.tool_seq)
        decision["no_gain_streak"] = self.no_gain_streak
        decision["hypotheses"] = list(self.ctx.hypotheses)   # 假设板进 journal（可审计命中率）
        if getattr(self.ctx, "triage", None):
            tr = self.ctx.triage
            decision["triage"] = {"potential": tr.get("potential"),
                                  "source": tr.get("source"),
                                  "elapsed_s": tr.get("elapsed_s"),
                                  "evidence_paths": tr.get("evidence_paths"),
                                  "path_labels": tr.get("path_labels")}
        decision["messages_len"] = len(self.messages)
        return decision


def reflect_autonomous(ctx: AgentContext, llm_fn=None) -> dict:
    """便捷入口：跑一次完整的自主反思，返回决策 dict。"""
    return AutonomousAgent(ctx, llm_fn=llm_fn).run()
