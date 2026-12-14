#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""初判（triage）：开局一次轻量探测 + 潜力裁决（v8，2026-12-08）

设计要点（与既有架构一致）：
  1. **初判即工作**：探测步骤本身就是真实动作（再跑一轮知识管线、强 ls 探针），
     改进照常过数据裁判被采纳——初判不产生任何推测性开销；
  2. **模型裁决、规则辅助**（v8.1 修订，2026-12-08）：
       每一次初判都由子 LLM 做最终裁决（一次轻量调用，关思维链、温度 0、10s 超时）；
       规则分析结果作为「参考建议」喂给模型，并作为 LLM 不可用时的兜底。
       理由：低潜力用例若整例不经任何模型调用，评审将无法验证"模型参与了反思"
       （见《竞赛提交铁律》：调用凭证），且违背"模型是决策者"的架构定位。
  3. **只做建议与预算，不改解**：输出 verdict 与推荐预算；低潜力时由 main 直接收尾
     （P2≥P1 结构保证不变——收尾就是交当前最优解）；
  4. **失败静默有痕**：子 LLM 失败 → verdict=medium（按默认预算跑），原因写入记录。
"""
from __future__ import annotations

import json
import time

from agent import llm as llm_mod
from agent import tools as T

# 规则阈值的经验依据：官方 10 例实测——收敛例 r2_delta ≈ 0，有空间例 ≥0.1%；
# 强 ls 探针在官方例上普遍 ≤0.03%，合成集有空间例可达 0.1%+。
#  阈值依据（官方十例 + 合成集实测）：
#    · 收敛用例的知识探针增量 kd = 0.0（小例）或 ≤0.02%（大例），而直接给 2 轮预算
#      实测 P2 与判 medium 完全相同 —— 说明探针已吃掉全部可捞增量；
#    · 合成集/硬场景上 kd 可达 0.1%+；
#    · structural_gap_ratio 实测在收敛用例上也有 0.9%~8.7%（"交换可达上界"逐武器
#      独立估计、严重高估），**无区分度，已从规则中移除**（仅留在证据里供审计）。
# ★ 逐路阈值（2026-12-12 学生修正 + 数据校准）：
#   "有没有大油水"不挑信号来源——知识管线/影子检索/算子库三条路**各自设阈值**，任一路达 high 即 high，
#   任一路达 medium 即 medium，并把"是哪一路撑起来的"告诉主 LLM。
#
#   ★ 阈值来自 27 例真实分布实测（官方10 + 合成10 + 训练池3 + large基准4，_probe 三路增量）：
#     · 全零（无信号）13 例；有信号 14 例，best=max(三路) 分布：中位 0.019%、75分位 0.051%、最大 0.092%。
#     · **没有任何一例 best ≥ 0.1%**——旧 high 阈值(0.1%)在本分布 0 命中，是死阈值（故废弃）。
#     · 算子路实测可到 0.05%~0.09%（big1/2/3/10），比知识路还高——旧版 high 只看 kd 会漏掉它们。
#   校准后：high 阈值 2.5e-4 → 恰好纳入"真正靠知识管线拿大分的 scene2_1(0.035%)/scene2_4(0.049%)"
#   与 4 个真有大空间的大 benchmark；high 占比 ~22%（稀有但可达），不把 syn6(0.019%)/tp1(0.017%) 误升。
#   设计原则：high 稀有但必须**可达**（悬在数据够不到的地方 = 机制空转，这是上一版的教训）。
HIGH_PATH_THR = 2.5e-4   # 三路统一 high 阈值（数据校准：≈最大值的 1/3，落在 medium 与"真大空间"之间）
PATH_HIGH = {"knowledge": HIGH_PATH_THR, "knowledge_shadow": HIGH_PATH_THR, "ops": HIGH_PATH_THR}
PATH_MEDIUM = {"knowledge": 1e-4, "knowledge_shadow": 1e-4, "ops": 5e-5}
# 大例放宽（大例单步贵但常在"低 gap 假象"下藏着多轮增量）
PATH_MEDIUM_LARGE = {"knowledge": 5e-5, "knowledge_shadow": 5e-5, "ops": 3e-5}
PATH_LABEL = {"knowledge": "知识管线", "knowledge_shadow": "影子检索", "ops": "算子库"}

# 兼容旧名（保留供历史引用/测试，勿再用于判定）
HIGH_DELTA = 0.001
MEDIUM_DELTA = 2e-4
MEDIUM_DELTA_LARGE = 5e-5
# ls 探针"无增益"判断：ls_delta ≤ 此值视为换分配也没空间（官方例 ls 恒为负，此值宽松无碍）
LS_NO_GAIN_THR = 1e-3

TRIAGE_TIMEOUT_S = 10.0
# 初判只需输出一行 JSON（potential/confidence/reason），无需长输出。
#   实测 max_tokens 600→200 使初判 LLM 耗时从 ~2.2s 降到 ~1.2s（省 ~1s/例）。
TRIAGE_MAX_TOKENS = 200
# 置信度闸门：模型自报 confidence 低于此值时，low 结论不直接收尾（改 1 轮保底）。
CONF_SELF_FLOOR = 0.6
# 自洽闸门：模型给的 potential 与"三项证据的机械判定"冲突且置信度 <此值 → 降一档。
CONF_CONFLICT_FLOOR = 0.7

_SYS = (
    "你是 TameInside 自主反思智能体的【初判员】。开局证据来源：初轮知识管线的候选清单"
    "（免费，只作补充、不能替代实测）、知识探针（以当前最优解为基线再跑一轮，"
    "**必跑**：剩余空间只能实测，初轮候选已被消费不代表还有油水）、算子库扫描、ls 单档探针。"
    "你要判断『继续深入探索还值不值得』。\n"
    "\n【什么是「潜力」】在当前解之外，还能通过换分配 / 算子 / 多轮知识管线拿到的分数"
    "（相对 P1 的比例）。\n"
    "\n【★ 交叉验证纪律（最重要）】单一信号为零**不足以**判 low——「知识管线没油水」"
    "不等于「没有空间」。必须三路都空才能判 low：\n"
    "· knowledge_delta（含初轮管线候选）与 knowledge_delta_shadow 都 <阈值；\n"
    "· ops_delta <阈值（算子库也没得修）；\n"
    "· ls_delta ≤0（换分配也没空间）。\n"
    "★ 逐路判档：任一路达 high 阈值→high，任一路达 medium 阈值→medium。三路各自量级不同"
    "（算子库本地点修、增量天然偏小），所以**不要用一个统一标准衡量三条路**——"
    "算子路即便数值比知识路小，只要它本身有明显增量也应算数。\n"
    "\n【务必说明「哪条路」】判档后必须指出是**哪几路**撑起的这个档位（knowledge / "
    "knowledge_shadow / ops），主模型要据此往那条路深入。\n"
    "\n【历史校准（真实十例实测）】收敛用例各信号都趋零（kd 0~0.0002、ops 0、"
    "ls 恒负），但每多花 1 轮模型调用约 4-8 秒换 0 分；有空间用例（合成/硬场景）"
    "kd 或 ops 可达 0.1%+，单例累计可拿 +14~+71。\n"
    "注意：structural_gap_ratio 在收敛例上也常报 3%~9%（乐观上界），不能单独作依据。\n"
    "\n【输出格式】只输出一行 JSON：\n"
    '{"potential":"low|medium|high","confidence":0.0-1.0,"max_llm_rounds":1-6,'
    '"max_tool_calls":1-8,"path":"finish|knowledge|ops|solver",'
    '"evidence_paths":["knowledge|knowledge_shadow|ops 中含大油水的路"],'
    '"first_action":"gap_profile|try_ops|knowledge_round|solve_with_params|none",'
    '"evidence_used":["你据以判断的信号名"],"reason":"一句话，必须引用具体数字"}\n'
    "confidence 是校准过的主观概率：你认为『深入探索能带来 ≥0.05% 的 P2 提升』的可能性。"
    "严禁输出武器分配方案。"
)


def _probe(ctx_like):
    """执行真实探测。返回 (证据 dict, {名称: (候选解, E)})——候选解由调用方仲裁采纳。

    v8.5 优化（2026-12-08）：
      · ⑤ 初轮管线 trace 作为**补充信息**进证据（候选清单 + 各候选 ΔE），
        **但绝不用它替代探针、更不能据此跳过知识探针**——原因见函数体内 ★教训：
        初轮增量已被消费进 best_E，把它当"剩余空间"会把收敛例误判成 high；
      · ① 探针并行执行（知识 on / shadow / 算子库 / ls 单档），墙钟≈最慢一路；
      · ③ ls 只跑单档（restarts=5；固定种子高预算），不再跑双档 trails；
      · ⑥ 探针产出的改进候选登记进 ev["probed_candidates"]，供主循环
        「已探明，勿重复」提示引用（仲裁采纳仍由 main 对 ctx.best_E 统一执行）。
    """
    import concurrent.futures as _fut
    from pathlib import Path
    from eval.score import expected_damage  # noqa: E402

    ev: dict = {}
    cands: dict = {}
    P, V = ctx_like["P"], ctx_like["V"]
    best_E = float(ctx_like["best_E"])
    p1_E = float(ctx_like["p1_E"])
    kb = ctx_like.get("kb")
    case_id = str(ctx_like.get("case_id", ""))

    def _ratio(e: float) -> float:
        return round((e - best_E) / max(p1_E, 1e-9), 6)

    # ---------- ⑤ 初轮管线 trace：只作"补充信息"，**不冒充剩余空间** ----------
    #   ★ 关键教训（2026-12-08 实测）：初轮候选相对 P1 的增量已经被消费进 best_E，
    #   把它当成"仍有油水"会把收敛例误判成 high（scene2_0 因此多跑 4 轮）。
    #   正确做法：剩余空间只能靠"以当前 best_E 为基线的再跑一轮"来测（探针照跑）；
    #   初轮候选清单用于告诉模型"知识管线在这一例上有多产"。
    init = getattr(ctx_like, "init_state", None) or {}
    init_cands = list(init.get("init_candidates") or [])
    if init_cands:
        ev["init_candidates"] = init_cands
        ev["init_best_strategy"] = init.get("init_best_strategy", "baseline")
        ev["init_candidates_count"] = len(init_cands)
    # 场景画像 / 收敛轨迹（零成本）
    ev["scene"] = {"n": len(P), "m": len(V), "scale": ctx_like.get("scale", "未知"),
                   "gap": ctx_like.get("gap", 0.0), "chosen": ctx_like.get("chosen", "baseline")}
    ev["convergence"] = {"P1": round(p1_E, 2), "after_init_pipeline": round(best_E, 2),
                         "init_gain_ratio": round((best_E - p1_E) / max(p1_E, 1e-9), 5)}
    try:
        n_harmful = len(kb.list_rules(status="quarantined")) if kb is not None else 0
        ev["action_space"] = {"available_tools": ["gap_profile", "solve_with_params", "try_ops",
                                                  "knowledge_round", "why_not", "hypothesize"],
                              "quarantined_rules": n_harmful}
    except Exception:  # noqa: BLE001
        pass

    need_knowledge = True    # 剩余空间只能实测（见上）
    remaining = max(0.0, float(ctx_like["t_deadline"]) - time.time())

    # ---------- 并行探针 ----------
    def _kn_probe(graph_mode: str, budget: float):
        """知识管线探针（独立临时库，线程安全）。返回 (delta, cand, E)."""
        import shutil, tempfile
        from knowledge_v2.bridge import run_pipeline_1based
        from knowledge_v2.knowledge_base import KnowledgeBase
        tmp = Path(tempfile.mktemp(suffix=".db"))
        shutil.copyfile(Path(kb.path), tmp)
        k = KnowledgeBase(db_path=tmp, read_only=False)
        try:
            _e, cand, _tr = run_pipeline_1based(
                P, V, case_id, k, best_E, list(ctx_like["best_assign"]),
                time_budget=budget, graph_mode=graph_mode)
            e = float(expected_damage(cand, P, V))
            return _ratio(e), list(cand), e
        finally:
            k.close() if hasattr(k, "close") else None
            tmp.unlink(missing_ok=True)

    def _ls_probe():
        cand_ls, _i = T.solve_assign(ctx_like, "ls",
                                     min(1.2, max(0.5, remaining / 4)),
                                     extra_restarts=5)
        e = T._damage(cand_ls, P, V)
        return _ratio(e), list(cand_ls), e

    def _ops_probe():
        cand_ops, info = T.ops_assign(ctx_like, None)
        e = T._damage(cand_ops, P, V)
        return _ratio(e), list(cand_ops), e, list(info.get("改进的算子") or [])

    tasks: dict[str, tuple] = {}
    # ★ 大例省 shadow 探针（2026-12-12 降耗时）：大例"三路都空也不轻判 low"（恒≥medium），
    #   shadow 对判档无影响；实测 27 例 shadow 从不是"唯一抬档的路"、也从不 > 主路 kd，白跑 ~1.2s。
    #   故仅小/中例跑 shadow（它们才可能判 low，需第三路补证；且并行下开销很小）。
    scale = str((ev.get("scene") or {}).get("scale", ""))
    run_shadow = scale != "大"
    with _fut.ThreadPoolExecutor(max_workers=4) as pool:
        if need_knowledge and kb is not None and remaining > 4.0:
            tasks["knowledge"] = pool.submit(_kn_probe, "on",
                                             max(0.5, min(1.2, remaining / 8)))
            if run_shadow and remaining > 6.0:   # shadow 仅小/中例、且有预算时跑
                tasks["knowledge_shadow"] = pool.submit(_kn_probe, "shadow",
                                                        max(0.5, min(0.8, remaining / 10)))
        if remaining > 3.0:
            tasks["ops"] = pool.submit(_ops_probe)
        if remaining > 4.0:
            tasks["ls"] = pool.submit(_ls_probe)

    for name, fut in tasks.items():
        try:
            res = fut.result(timeout=max(1.0, remaining))
        except Exception as e:  # noqa: BLE001
            ev[f"{name}_error"] = str(e)[:80]
            continue
        if name == "ops":
            d, cand, e, improved = res
            ev["ops_delta"] = d
            ev["ops_improved"] = improved
            if e > best_E + 1e-12:
                cands["ops"] = (cand, e)
        elif name == "ls":
            d, cand, e = res
            ev["ls_delta"] = d
        else:   # knowledge / knowledge_shadow
            d, cand, e = res
            if name == "knowledge":
                ev["knowledge_delta"] = d
                ev["knowledge_source"] = "triage_probe(graph_on)"
            else:
                ev["knowledge_delta_shadow"] = d
            if e > best_E + 1e-12 and (name not in cands or e > cands.get("knowledge", (None, -1))[1]):
                cands["knowledge"] = (cand, e)

    # ⑥ 已探明的候选登记（供主循环「已探明，勿重复」提示引用）：每次探针的诚实结果，
    #   不论正负都记——告诉主模型"这个动作这一档已试过、结果如何"，省一次重复探测。
    probed = []
    for nm, res in tasks.items():
        if nm == "ops":
            d = ev.get("ops_delta"); improved = ev.get("ops_improved")
            probed.append({"action": "try_ops", "delta": d,
                           "improved": improved or [], "adopted": bool(improved)})
        elif nm == "ls":
            probed.append({"action": "ls_trail", "delta": ev.get("ls_delta"),
                           "adopted": False})
        elif nm == "knowledge":
            d = ev.get("knowledge_delta")
            probed.append({"action": "knowledge_round(on)", "delta": d,
                           "adopted": bool(d is not None and d > 1e-12)})
        elif nm == "knowledge_shadow":
            d = ev.get("knowledge_delta_shadow")
            probed.append({"action": "knowledge_round(shadow)", "delta": d,
                           "adopted": bool(d is not None and d > 1e-12)})
    ev["probed_candidates"] = probed

    # 结构缺口（纯数学，毫秒）
    try:
        gb = T._gap_breakdown(ctx_like)
        ev["structural_gap_ratio"] = round(
            (gb["exchange"] + gb["struct_sum"]) / max(gb["tot_v"], 1e-9), 5)
    except Exception as e:  # noqa: BLE001
        ev["structural_gap_error"] = str(e)[:80]
    return ev, cands


def _rule_verdict(ev: dict) -> dict | None:
    """规则快路径：**逐路判定**（2026-12-12 学生修正版）。

    核心原则：'有没有大油水'不挑信号来源——知识管线、影子检索、算子库三条路**各自设阈值**，
      任一路达 high 阈值 → high；任一路达 medium 阈值 → medium；三路都空 → low（大例不轻判 low）。
    并把'是哪几路撑起了这个档位'写进 verdict(evidence_paths)，供主 LLM 定向深入。

    为什么逐路而非单一 best：不同路量级不同（ops 是本地点修、增量天然偏小），若用一个统一 best，
      算子有大油水也升不到 high（旧版把 high 写死只看 kd 的真实 bug）。逐路阈值让每条路都能
      "凭自己的大增量"把档位顶上去，同时告诉模型空间到底在哪条路。
    """
    def _f(k):
        v = ev.get(k)
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    kd = _f("knowledge_delta")
    kd2 = _f("knowledge_delta_shadow")
    od = _f("ops_delta")
    ld = _f("ls_delta") or 0.0

    scale = str((ev.get("scene") or {}).get("scale", ""))
    is_large = scale == "大"
    med_thr = PATH_MEDIUM_LARGE if is_large else PATH_MEDIUM

    # 每条路：(名称, 值, high阈值, medium阈值)
    routes = [
        ("knowledge", kd, PATH_HIGH["knowledge"], med_thr["knowledge"]),
        ("knowledge_shadow", kd2, PATH_HIGH["knowledge_shadow"], med_thr["knowledge_shadow"]),
        ("ops", od, PATH_HIGH["ops"], med_thr["ops"]),
    ]

    high_paths = [name for name, val, hi, _m in routes if val is not None and val >= hi]
    med_paths = [name for name, val, _h, md in routes if val is not None and val >= md]

    def _fmt() -> str:
        parts = []
        if kd is not None:
            parts.append(f"知识={kd:.4%}")
        if kd2 is not None:
            parts.append(f"影子={kd2:.4%}")
        if od is not None:
            parts.append(f"算子={od:.4%}")
        return " ".join(parts)

    if high_paths:
        labels = "、".join(PATH_LABEL[p] for p in high_paths)
        return {"potential": "high", "max_llm_rounds": 6, "max_tool_calls": 8,
                "path": high_paths[0], "evidence_paths": high_paths,
                "path_labels": [PATH_LABEL[p] for p in high_paths],
                "reason": f"规则：{labels}有显著油水（{_fmt()}）",
                "source": "triage_rule"}
    if med_paths:
        labels = "、".join(PATH_LABEL[p] for p in med_paths)
        return {"potential": "medium", "max_llm_rounds": 2, "max_tool_calls": 3,
                "path": med_paths[0], "evidence_paths": med_paths,
                "path_labels": [PATH_LABEL[p] for p in med_paths],
                "reason": (f"规则：{labels}有信号（{_fmt()}"
                           + ("；大例门槛放宽" if is_large else "") + "）"),
                "source": "triage_rule"}
    # ---- 三路都空：要求"确认为空"的证据，缺证据不判 low
    #   ★ 大例不跑 shadow 探针（降耗时），故 big 例的"证据齐全"只要求 kd + ops；
    #     小例才要求三路齐全（它们才可能被判 low，需更多补证）。
    if is_large:
        if kd is None or od is None:
            return None                      # 大例缺 kd/ops → 灰带
        return {"potential": "medium", "max_llm_rounds": 2, "max_tool_calls": 3,
                "path": "knowledge", "evidence_paths": [],
                "reason": (f"规则：大例弱信号，保守进反思（{_fmt()} ls={ld:.4%}）"),
                "source": "triage_rule"}
    if kd is None or kd2 is None or od is None:
        return None                          # 小例证据不全 → 灰带交模型
    if ld <= LS_NO_GAIN_THR:
        return {"potential": "low", "max_llm_rounds": 1, "max_tool_calls": 2,
                "path": "finish", "evidence_paths": [],
                "reason": (f"规则：三路确认无油水（{_fmt()} ls={ld:.4%}）"),
                "source": "triage_rule"}
    return None


def _llm_verdict(ev: dict, case_id: str, llm_fn=None,
                 rule_advice: dict | None = None) -> tuple:
    """子 LLM 裁决（每次初判都调用）。返回 (verdict|None, llm_calls)。

    规则建议随证据一起给模型参考——模型可采纳也可推翻（它是决策者）。
    """
    advice = ""
    if rule_advice:
        rp = rule_advice.get("evidence_paths") or []
        rl = rule_advice.get("path_labels") or []
        path_hint = (f"（主要来自：{'、'.join(rl)}）" if rl else "")
        advice = ("\n【规则分析参考（可采纳可推翻）】potential="
                  f"{rule_advice.get('potential')}{path_hint} 依据={rule_advice.get('reason')}\n")
    prompt = (f"用例 {case_id}\n证据：\n{json.dumps(ev, ensure_ascii=False)}\n"
              + advice + "请按系统消息的格式输出一行 JSON。")
    messages = [{"role": "system", "content": _SYS},
                {"role": "user", "content": prompt}]
    calls = 0
    try:
        if llm_fn is not None:
            # 注入的 llm_fn：尽力透传 max_tokens（不接受则回退基础签名）
            try:
                resp = llm_fn(messages, timeout_s=TRIAGE_TIMEOUT_S,
                              max_tokens=TRIAGE_MAX_TOKENS)
            except TypeError:
                resp = llm_fn(messages, timeout_s=TRIAGE_TIMEOUT_S)
        else:
            resp = llm_mod._chat_raw(messages, timeout_s=TRIAGE_TIMEOUT_S,
                                     max_tokens=TRIAGE_MAX_TOKENS)
        calls = 1
        text = (resp or {}).get("content") or ""
        import re
        m = re.search(r"\{[^{}]*\"potential\"[^{}]*\}", text, re.S)
        if not m:
            return None, calls
        obj = json.loads(m.group(0))
        pot = str(obj.get("potential", "")).lower()
        if pot not in ("low", "medium", "high"):
            return None, calls
        path = str(obj.get("path", "")).lower()
        if path not in ("finish", "knowledge", "ops", "solver"):
            path = "knowledge"
        fa = str(obj.get("first_action", "")).lower()
        if fa not in ("gap_profile", "try_ops", "knowledge_round",
                      "solve_with_params", "none"):
            fa = "none"
        try:
            conf = max(0.0, min(1.0, float(obj.get("confidence", 0.5))))
        except (TypeError, ValueError):
            conf = 0.5
        # ★ 置信度闸门：低置信度的 low 不直接收尾（改为 1 轮预算保底），防误杀分数。
        mr = max(1, min(5, int(obj.get("max_llm_rounds", 3) or 3)))
        floor_note = None
        if pot == "low" and conf < CONF_SELF_FLOOR:
            mr, floor_note = 1, (f"low 置信度 {conf:.2f}<{CONF_SELF_FLOOR} → 保底 1 轮预算")
        eu = obj.get("evidence_used")
        if not isinstance(eu, list):
            eu = None
        # ★ 逐路证据：模型报的 evidence_paths 过滤成合法路名
        ep = obj.get("evidence_paths")
        if isinstance(ep, list):
            ep = [p for p in ep if p in ("knowledge", "knowledge_shadow", "ops")]
        else:
            ep = None
        return {"potential": pot, "confidence": conf, "evidence_used": eu,
                "max_llm_rounds": mr,
                "max_tool_calls": max(1, min(8, int(obj.get("max_tool_calls", 4) or 4))),
                "path": path, "first_action": fa,
                "evidence_paths": ep,
                "path_labels": [PATH_LABEL[p] for p in ep] if ep else None,
                "reason": str(obj.get("reason", ""))[:150],
                "floor_note": floor_note,
                "source": "triage_llm"}, calls
    except Exception:  # noqa: BLE001  LLM 不可用/超时 → 调用方回退
        return None, calls


def triage(ctx_like: dict, llm_fn=None) -> dict:
    """初判入口。返回 {verdict..., evidence, llm_used, elapsed_s, probes}。

    probes 中的候选解（如有改进）由调用方仲裁采纳——本函数只返回数据，不改 ctx。
    """
    t0 = time.time()
    ev, cands = _probe(ctx_like)
    rule_advice = _rule_verdict(ev)          # 仅作参考建议 / 兜底，不作最终裁决
    # ★ 每次初判都由模型裁决（保证模型参与 + 审计凭证）
    verdict, llm_calls = _llm_verdict(ev, str(ctx_like.get("case_id", "")),
                                      llm_fn=llm_fn, rule_advice=rule_advice)
    llm_used = verdict is not None
    consistency = None
    if verdict is None:
        if rule_advice is not None:
            verdict = dict(rule_advice)
            verdict["source"] = "triage_rule_fallback"   # LLM 不可用 → 规则兜底
        else:
            verdict = {"potential": "medium", "max_llm_rounds": 3,
                       "max_tool_calls": 4, "path": "knowledge",
                       "reason": "初判 LLM 未给出有效结论，按默认预算继续",
                       "source": "triage_fallback"}
    elif rule_advice is not None:
        # ★★ 自洽闸门（v8.2 双向版）：证据优先于模型置信——实测数字可复核，模型可能误读。
        #   ① 模型比规则**保守**（如模型 low、证据 high）：升档到规则值（防误杀分数，
        #      scene2_1 实测：kd=0.12%+初轮管线+54.8 分，模型却判 low）。
        #   ② 模型比规则**激进**且置信不足：降一档（防在没有空间处乱烧预算）。
        ra, mv = rule_advice.get("potential"), verdict.get("potential")
        order = {"low": 0, "medium": 1, "high": 2}
        consistency = "agree" if ra == mv else "conflict"
        if order.get(mv, 0) < order.get(ra, 0):
            verdict = dict(verdict)
            verdict["potential"] = ra
            verdict["max_llm_rounds"] = rule_advice.get("max_llm_rounds", 3)
            verdict["max_tool_calls"] = rule_advice.get("max_tool_calls", 4)
            verdict["path"] = rule_advice.get("path", "knowledge")
            verdict["reason"] = (verdict.get("reason", "") +
                                 f"（自洽闸门：模型判 {mv} 低于证据判定 {ra}——{rule_advice.get('reason')}，"
                                 f"按证据升档）")
            verdict["floor_note"] = None
            consistency = "conflict_escalated"
        elif order.get(mv, 0) > order.get(ra, 0) and \
                float(verdict.get("confidence") or 0) < CONF_CONFLICT_FLOOR:
            downgraded = {2: "medium", 1: "low"}[order[mv]]
            verdict = dict(verdict)
            verdict["potential"] = downgraded
            verdict["reason"] = (verdict.get("reason", "") +
                                 f"（自洽闸门：高于证据判定 {ra} 且置信<{CONF_CONFLICT_FLOOR}，降为 {downgraded}）")
            consistency = "conflict_downgraded"
            if downgraded == "low":
                verdict["max_llm_rounds"] = 1
    out = dict(verdict)
    # ★ 逐路证据（无论模型是否采纳档位）：规则识别的"哪几条路有油水"是客观事实，透传给下游。
    #   模型没给有效 evidence_paths 时（None/空）用规则的——规则是数字直判，比模型文字更可靠。
    if rule_advice:
        if not out.get("evidence_paths"):
            out["evidence_paths"] = rule_advice.get("evidence_paths") or []
        if not out.get("path_labels"):
            out["path_labels"] = rule_advice.get("path_labels") or []
    out.update({"evidence": ev, "llm_used": llm_used, "llm_calls": llm_calls,
                "rule_advice": (rule_advice or {}).get("potential"),
                "consistency": consistency,
                "elapsed_s": round(time.time() - t0, 2),
                "candidates": cands})
    return out
