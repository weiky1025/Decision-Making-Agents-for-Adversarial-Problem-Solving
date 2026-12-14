#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
知识驱动的 /rethink 路径（任务 3 v1.0）

- baseline 作为候选之一，永远保留；
- 知识规则只调整贪心排序/覆盖策略，最终用真实 E 选优；
- 知识无提升时返回 baseline，保证 P2 >= P1。
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import features as feat
import wta_solver

try:  # main 分支的新 solver v2；官方壳没有该包时回退旧 wta_solver。
    from solver.solver import SolveParams as SolverV2Params
    from solver.solver import solve as solver_v2_solve
except Exception:  # pragma: no cover
    SolverV2Params = None
    solver_v2_solve = None
from extractor import extract_rules
from features import DEFAULT_BASELINE_PROFILE
from knowledge_base import KnowledgeBase
from reflection import (CONSOLIDATION_PROVENANCE, LLM_PROVENANCE,
                        LLM_VALIDATED_META, make_mock_record, make_real_record,
                        scope_matches)
from retrieval import retrieve

try:  # V2.1 KG-lite 可选；官方壳漏同步时自动退回 off。
    import kg as kg_mod
except Exception:  # pragma: no cover - 仅防御官方壳缺文件
    kg_mod = None

try:  # V2.3 混合检索可选；官方壳漏同步时退回谓词检索。
    import hybrid as hybrid_mod
except Exception:  # pragma: no cover - 仅防御官方壳缺文件
    hybrid_mod = None

try:  # V2.7 确定性路由器可选；缺文件时保持默认路径。
    import router as router_mod
except Exception:  # pragma: no cover - 仅防御官方壳缺文件
    router_mod = None

_DEFAULT_LARGE_TARGET_SPEC = {
    "value_quantile": 0.6,
    "p_quantile": 0.5,
    "p_side": "high",
    "factor": 1.10,
    "max_targets": 30,
}


def _case_hash(P: list[list[float]], v: list[float]) -> str:
    """稳定 case 身份；与 P2 训练池 manifest 的 case_hash 口径一致。"""
    payload = json.dumps([P, v], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

def _load_consolidation_rules(
    kb: KnowledgeBase,
    features: dict[str, float],
    scope_context: dict[str, Any],
) -> list[dict[str, Any]]:
    """读取匹配当前场景的 consolidation 原型规则。

    独立于 base 检索：不占用 base top-k 槽位，避免新增规则挤掉旧规则。
    """
    try:
        rows = kb.conn.execute(
            "SELECT * FROM rules WHERE provenance = ? AND status = 'active' "
            "AND is_latest = 1 ORDER BY rule_id",
            (CONSOLIDATION_PROVENANCE,),
        ).fetchall()
    except Exception:  # noqa: BLE001
        return []
    out: list[dict[str, Any]] = []
    for row in rows:
        rule = kb._row_to_rule(row)
        if not scope_matches(rule.get("scope"), scope_context):
            continue
        if not kb._matches(rule["condition"], features):
            continue
        out.append(rule)
    return out


def _validated_llm_rule_ids(
    kb: KnowledgeBase, algorithm: str = "ls"
) -> set[str]:
    """读取 holdout 验证器写入的已验证 LLM 规则集合。

    新格式为 ``{algorithm: [rule_id...]}``；旧格式为 list，按 ls 兼容。
    """
    try:
        raw = kb.get_meta(LLM_VALIDATED_META, "[]") or "[]"
        data = json.loads(raw)
        if isinstance(data, dict):
            return {str(x) for x in (data.get(algorithm) or [])}
        if isinstance(data, list):
            return {str(x) for x in data}
    except Exception:
        pass
    return set()


_HERE = Path(__file__).resolve().parent
# 仓库布局：knowledge_v2/baseline_profile.json；官方壳布局：src/../knowledge/baseline_profile.json
_BASELINE_PROFILE_PATH = (
    _HERE / "baseline_profile.json"
    if (_HERE / "baseline_profile.json").exists()
    else _HERE.parent / "knowledge" / "baseline_profile.json"
)
_BASELINE_CACHE: dict[str, float] | None = None


def load_baseline_profile() -> dict[str, float]:
    global _BASELINE_CACHE
    if _BASELINE_CACHE is None:
        profile = dict(DEFAULT_BASELINE_PROFILE)
        try:
            if _BASELINE_PROFILE_PATH.exists():
                data = json.loads(_BASELINE_PROFILE_PATH.read_text(encoding="utf-8"))
                profile.update({k: float(v) for k, v in data.items() if k in profile})
        except Exception:
            pass
        _BASELINE_CACHE = profile
    return _BASELINE_CACHE


def _high_value_indices(v: list[float], quantile: float) -> list[int]:
    m = len(v)
    if m == 0:
        return []
    vs = sorted(float(x) for x in v)
    q = vs[min(m - 1, max(0, int(quantile * (m - 1))))]
    idx = [j for j, x in enumerate(v) if float(x) >= q]
    if not idx:
        idx = list(range(m))
    return sorted(idx, key=lambda j: float(v[j]), reverse=True)


def _target_weight_vector(
    P: list[list[float]], v: list[float], params: dict[str, Any]
) -> list[float]:
    """目标级知识权重：价值分位 + 列可打性分位；不依赖目标编号。"""
    m = len(v)
    n = len(P)
    target_weight = [1.0] * m
    target_specs = params.get("target_specs") or []
    if not target_specs or n == 0 or m == 0:
        return target_weight
    col_mean = [sum(float(P[i][j]) for i in range(n)) / n for j in range(m)]
    for spec in target_specs:
        try:
            value_q = float(spec.get("value_quantile", 0.8))
            factor = max(0.5, min(1.5, float(spec.get("factor", 1.15))))
            max_targets = max(1, min(m, int(spec.get("max_targets", 20))))
            candidates = set(_high_value_indices(v, value_q))
            if "p_quantile" in spec:
                p_q = float(spec["p_quantile"])
                ordered = sorted(range(m), key=lambda j: (col_mean[j], j))
                cut = ordered[min(m - 1, max(0, int(p_q * (m - 1))))]
                if str(spec.get("p_side", "low")) == "high":
                    candidates &= {j for j in range(m) if col_mean[j] >= col_mean[cut]}
                else:
                    candidates &= {j for j in range(m) if col_mean[j] <= col_mean[cut]}
            picked = sorted(candidates, key=lambda j: (-float(v[j]), j))[:max_targets]
            for j in picked:
                target_weight[j] *= factor
        except (TypeError, ValueError):
            continue
    return target_weight


def _survival_from_assignment(P: list[list[float]], assignment: list[int]) -> list[float]:
    m = len(P[0]) if P else 0
    survival = [1.0] * m
    for i, j in enumerate(assignment):
        survival[j] *= 1.0 - float(P[i][j])
    return survival


def _survival_excluding(
    P: list[list[float]], assignment: list[int], target: int, skip_row: int
) -> float:
    """目标 target 在去掉 skip_row 后的生存概率；仅在 p=1 的退化情形使用。"""
    survival = 1.0
    for i, j in enumerate(assignment):
        if i != skip_row and j == target:
            survival *= 1.0 - float(P[i][j])
    return survival


def _swap_values(
    P: list[list[float]],
    v: list[float],
    S: list[float],
    a: list[int],
    i: int,
    k: int,
) -> tuple[float, float, float]:
    """交换 i/k 的目标后的 E 增量与新生存概率；O(1)。"""
    oi, ok = a[i], a[k]
    p_i_oi = float(P[i][oi])
    p_k_ok = float(P[k][ok])
    denom_i = 1.0 - p_i_oi
    denom_k = 1.0 - p_k_ok
    excl_i = S[oi] / denom_i if denom_i > 1e-15 else _survival_excluding(P, a, oi, i)
    excl_k = S[ok] / denom_k if denom_k > 1e-15 else _survival_excluding(P, a, ok, k)
    new_oi = excl_i * (1.0 - float(P[k][oi]))
    new_ok = excl_k * (1.0 - float(P[i][ok]))
    delta = (
        float(v[oi]) * (S[oi] - new_oi)
        + float(v[ok]) * (S[ok] - new_ok)
    )
    return delta, new_oi, new_ok


def _global_swap_polish(
    P: list[list[float]],
    v: list[float],
    a: list[int],
    S: list[float],
    rounds: int = 2,
    deadline: float | None = None,
) -> tuple[float, list[int], list[float], int, int]:
    """轻量全局 swap 精修：最多 rounds 轮，每轮 O(n²)，只接受严格改进。

    与 solver v2 的 ``_swap_pass`` 同思路，但不依赖 solver 包；用于轻量路径
    在 destroy-repair 后跳出单点局部最优。n>600 时调用方不启用。
    """
    n = len(P)
    applied = 0
    done = 0
    for _ in range(max(0, int(rounds))):
        if deadline is not None and time.perf_counter() > deadline:
            break
        improved = False
        for i in range(n - 1):
            ai = a[i]
            for k in range(i + 1, n):
                if ai == a[k]:
                    continue
                delta, new_oi, new_ok = _swap_values(P, v, S, a, i, k)
                if delta > 1e-12:
                    oi, ok = a[i], a[k]
                    S[oi], S[ok] = new_oi, new_ok
                    a[i], a[k] = ok, oi
                    ai = a[i]
                    applied += 1
                    improved = True
        done += 1
        if not improved or (deadline is not None and time.perf_counter() > deadline):
            break
    E = float(wta_solver.evaluate(P, v, a))
    return E, a, S, applied, done


def _run_lite_candidate(
    P: list[list[float]],
    v: list[float],
    params: dict[str, Any],
    baseline_E: float,
    baseline_assignment: list[int],
    seed: int = 20261116,
    time_budget: float = 0.35,
    max_kicks: int = 8,
    kick_size: int = 4,
) -> tuple[float, list[int], dict[str, Any]]:
    """大规模轻量知识路径：baseline 上做知识引导的 destroy-repair + 受限 swap。

    复杂度约为 O(K·(k·m + n·m + k·n))；最后对胜出解做最多 3 轮全局 swap
    （O(n²)，n<=600），不重新调用 solver。baseline 是起点，只有真实 E
    严格提升才替换。
    """
    n, m = len(P), len(v)
    max_kicks = max(1, min(32, int(params.get("lite_kicks", max_kicks) or max_kicks)))
    kick_size = max(1, min(32, int(params.get("lite_kick_size", kick_size) or kick_size)))
    if params.get("time_budget") is not None:
        time_budget = min(
            float(time_budget), max(0.05, float(params["time_budget"]))
        )
    meta: dict[str, Any] = {
        "attempted": True,
        "kicks": 0,
        "accepts": 0,
        "swaps": 0,
        "kick_size": kick_size,
        "polish_swaps": 0,
        "polish_rounds": 0,
        "ms": 0.0,
        "skipped": None,
    }
    if n == 0 or m == 0 or len(baseline_assignment) != n:
        meta["skipped"] = "invalid_baseline"
        return float(baseline_E), list(baseline_assignment), meta

    start = time.perf_counter()
    weights = _target_weight_vector(P, v, params)
    boost = max(1.0, float(params.get("value_boost", 1.0)))
    if boost > 1.0:
        for j in _high_value_indices(v, float(params.get("high_value_quantile", 0.75))):
            weights[j] *= boost

    rng = random.Random(int(seed))
    cur = [int(j) for j in baseline_assignment]
    cur_E = float(baseline_E)
    best = list(cur)
    best_E = cur_E

    for _ in range(max(1, int(max_kicks))):
        if time.perf_counter() - start >= time_budget:
            break
        a = list(cur)
        S = _survival_from_assignment(P, a)

        # 移除损失越小、目标知识权重越高的武器，优先作为扰动对象。
        loss = [0.0] * n
        for i in range(n):
            j = a[i]
            p = float(P[i][j])
            denom = 1.0 - p
            excl = S[j] / denom if denom > 1e-15 else _survival_excluding(P, a, j, i)
            loss[i] = float(v[j]) * (S[j] - excl)

        pool_size = min(n, max(1, kick_size * 4))
        pool = sorted(
            range(n), key=lambda i: (-weights[a[i]], loss[i], i)
        )[:pool_size]
        idx = rng.sample(pool, min(kick_size, len(pool)))
        if not idx:
            break

        for i in idx:
            j = a[i]
            denom = 1.0 - float(P[i][j])
            if denom > 1e-15:
                S[j] = S[j] / denom
            else:
                S[j] = _survival_excluding(P, a, j, i)

        order = list(idx)
        rng.shuffle(order)
        for i in order:
            row = P[i]
            best_gain = -1.0
            best_j = 0
            for j in range(m):
                gain = float(v[j]) * float(row[j]) * S[j] * weights[j]
                if gain > best_gain:
                    best_gain = gain
                    best_j = j
            a[i] = best_j
            S[best_j] *= 1.0 - float(row[best_j])

        E = float(wta_solver.evaluate(P, v, a))
        passes = max(1, min(4, int(params.get("local_passes", 2) or 2)))
        E, a, S = wta_solver.local_search(P, v, a, S, E, max_passes=passes)

        # 只对被扰动的 k 行做 swap，避免每次 kick 都做全局 O(n²) 扫描。
        for _ in range(2):
            improved = False
            for i in idx:
                best_delta = 0.0
                best_k = -1
                best_values = (0.0, 0.0)
                for k2 in range(n):
                    if k2 == i or a[i] == a[k2]:
                        continue
                    delta, new_oi, new_ok = _swap_values(P, v, S, a, i, k2)
                    if delta > best_delta + 1e-12:
                        best_delta = delta
                        best_k = k2
                        best_values = (new_oi, new_ok)
                if best_k >= 0:
                    oi, ok = a[i], a[best_k]
                    S[oi], S[ok] = best_values
                    a[i], a[best_k] = ok, oi
                    meta["swaps"] += 1
                    improved = True
            if not improved:
                break

        E = float(wta_solver.evaluate(P, v, a))
        meta["kicks"] += 1
        if E > cur_E + 1e-9:
            cur_E, cur = E, list(a)
        if E > best_E + 1e-9:
            best_E, best = E, list(a)
            meta["accepts"] += 1

    # 对胜出解做有界全局 swap 精修；n>600 时只保留 O(k·n) 的受限 swap。
    deadline = start + max(0.0, float(time_budget))
    if n <= 600 and time.perf_counter() < deadline:
        S_best = _survival_from_assignment(P, best)
        E_pol, a_pol, _, applied, rounds_done = _global_swap_polish(
            P, v, list(best), S_best, rounds=3, deadline=deadline
        )
        meta["polish_swaps"] = int(applied)
        meta["polish_rounds"] = int(rounds_done)
        if E_pol > best_E + 1e-9:
            best_E, best = E_pol, a_pol
    else:
        meta["skipped"] = "polish_time_or_size"

    meta["ms"] = (time.perf_counter() - start) * 1000.0
    return best_E, best, meta


def _run_candidate(
    P: list[list[float]],
    v: list[float],
    params: dict[str, Any],
    seed: int,
    max_local: int,
    do_local: bool = True,
    algorithm: str = "ls",
) -> tuple[float, list[int]]:
    """生成并评估一个知识候选：规则贪心 → 新 solver v2（可用时）→ 局部搜索。"""
    E, a = greedy_with_params(P, v, params, seed=seed)
    E = float(wta_solver.evaluate(P, v, a))

    # 新 solver v2 接管：把规则生成的分配作为 initial_assignment，
    # 让规则真正影响新求解器，而不是拿旧贪心去和新基线比。
    if solver_v2_solve is not None and SolverV2Params is not None:
        try:
            rounds = max(1, min(8, int(params.get("local_passes", 2) or 2)))
            extra = max(0, min(2, int(params.get("restarts", 10) or 10) - 10))
            extras: dict[str, Any] = {
                "algorithm": str(algorithm or "ls"),
                "operator": "swap",
                "time_budget_s": float(params.get("time_budget") or 1.0),
                "initial_assignment": [int(j) + 1 for j in a],
            }
            # 元启发式预算：只有显式给出时才覆盖 solver 默认值。
            for key in ("iterations", "population", "ants"):
                value = params.get(key)
                if value is not None:
                    extras[key] = int(value)
            sp = SolverV2Params(
                seed=seed,
                local_search_rounds=rounds,
                extra_restarts=extra,
                extras=extras,
            )
            cand_1based = solver_v2_solve(P, v, sp)
            cand = [int(j) - 1 for j in cand_1based]
            if len(cand) == len(P) and all(0 <= j < len(v) for j in cand):
                cand_E = float(wta_solver.evaluate(P, v, cand))
                if cand_E > E:
                    E, a = cand_E, cand
        except Exception:
            pass

    if do_local:
        S = _survival_from_assignment(P, a)
        E, a, _ = wta_solver.local_search(
            P,
            v,
            a,
            S,
            E,
            max_passes=max(1, min(max_local, int(params.get("local_passes", max_local)))),
        )
    return float(E), a


def _params_neutral(params: dict[str, Any]) -> bool:
    """参数是否未改变排序/覆盖策略；中性则跳过知识候选。"""
    return (
        not bool(params.get("coverage_first", False))
        and abs(float(params.get("value_boost", 1.0)) - 1.0) <= 1e-9
        and float(params.get("concentration_bonus", 0.0)) <= 1e-9
        and abs(float(params.get("row_downweight", 1.0)) - 1.0) <= 1e-9
        and not params.get("target_specs")
        and not params.get("row_specs")
    )


def greedy_with_params(
    P: list[list[float]],
    v: list[float],
    params: dict[str, Any],
    seed: int = 20261116,
) -> tuple[float, list[int]]:
    """带知识参数的贪心；返回 (E, assignment 0-based)。"""
    n, m = wta_solver.validate_input(P, v)
    priority = [float(x) for x in v]
    high_idx = _high_value_indices(v, float(params.get("high_value_quantile", 0.75)))
    high_set = set(high_idx)
    boost = max(1.0, float(params.get("value_boost", 1.0)))
    for j in high_set:
        priority[j] *= boost

    row_means = [sum(row) / m for row in P]
    row_median = sorted(row_means)[n // 2] if n else 0.0
    row_factor = float(params.get("row_downweight", 1.0))
    row_weight = [
        row_factor if row_means[i] < row_median else 1.0
        for i in range(n)
    ]

    # 目标级权重：按价值分位 + 列可打性分位选目标，乘到贪心 priority 上。
    target_weight = _target_weight_vector(P, v, params)

    # 武器行级权重：按行均值/行最大值分位选择武器行。
    order_weight = [1.0] * n
    row_specs = params.get("row_specs") or []
    if row_specs:
        row_maxs = [max(row) if row else 0.0 for row in P]
        for spec in row_specs:
            try:
                metric = str(spec.get("metric", "mean"))
                values = row_maxs if metric == "max" else row_means
                q = float(spec.get("quantile", 0.5))
                factor = max(0.5, min(1.5, float(spec.get("factor", 0.9))))
                max_rows = max(1, min(n, int(spec.get("max_rows", 100))))
                ordered = sorted(range(n), key=lambda i: (values[i], i))
                cut = ordered[min(n - 1, max(0, int(q * (n - 1))))]
                if str(spec.get("side", "low")) == "high":
                    picked = [i for i in range(n) if values[i] >= values[cut]]
                    picked.sort(key=lambda i: (-values[i], i))
                else:
                    picked = [i for i in range(n) if values[i] <= values[cut]]
                    picked.sort(key=lambda i: (values[i], i))
                for i in picked[:max_rows]:
                    row_weight[i] *= factor
                    order_weight[i] *= factor
            except (TypeError, ValueError):
                continue

    for j in range(m):
        priority[j] *= target_weight[j]

    assignment = [-1] * n
    survival = [1.0] * m
    E = 0.0
    used = [False] * n
    conc = max(0.0, float(params.get("concentration_bonus", 0.0)))

    # 覆盖优先：先给高价值目标各分配一件最合适的武器。
    if params.get("coverage_first", False):
        for j in high_idx:
            best_i = -1
            best_key = (-1.0, -1.0)
            for i in range(n):
                if used[i]:
                    continue
                p = float(P[i][j])
                key = (p * row_weight[i] * target_weight[j], p)
                if key > best_key:
                    best_key = key
                    best_i = i
            if best_i >= 0 and best_key[0] > 0:
                i = best_i
                p = float(P[i][j])
                gain = float(v[j]) * p * survival[j]
                E += gain
                survival[j] *= 1.0 - p
                assignment[i] = j
                used[i] = True

    # 剩余武器按优先目标贪心；行权重大者先选，避免低效武器抢占目标。
    # ★ 注意：key=(gain, p) 的元组比较已**内建 tie_break_high_p 语义**——当 gain 打平时，
    #   按 p（命中率）高者优先。故知识库里的 tie_break_high_p 动作无需单独读取即可生效。
    for i in sorted(range(n), key=lambda idx: (-order_weight[idx], idx)):
        if used[i]:
            continue
        best_j = 0
        best_key = (-1.0, -1.0)
        row = P[i]
        for j in range(m):
            p = float(row[j])
            gain = priority[j] * p * survival[j] * row_weight[i]
            if conc > 0.0 and survival[j] < 1.0 and j in high_set:
                gain *= 1.0 + conc
            key = (gain, p)
            if key > best_key:
                best_key = key
                best_j = j
        assignment[i] = best_j
        E += best_key[0]
        survival[best_j] *= 1.0 - float(row[best_j])
        used[i] = True

    # 贪心内部用的是 priority/row_weight 的启发式分数，返回前用真实 E 校正。
    return float(wta_solver.evaluate(P, v, assignment)), assignment


def rethink_solve(
    P: list[list[float]],
    v: list[float],
    baseline_E: float,
    baseline_assignment: list[int],
    kb: KnowledgeBase | None,
    time_budget: float = 1.5,
    seed: int = 20261116,
    graph_mode: str = "off",
    retrieval_mode: str = "predicate",
    use_community: bool = True,
    use_embedding: bool = True,
    advice: dict[str, Any] | None = None,
    use_llm_lite: bool = False,
    algorithm: str = "ls",
    scope_context: dict[str, Any] | None = None,
    use_router: bool = False,
    policy: dict[str, Any] | None = None,
) -> tuple[float, list[int], dict[str, Any]]:
    """baseline + 最多 3 个知识候选；真实 E 选优；记录负证据。

    ``advice``（KBA 实验）：由 kb_advise 产出的知识策略参数，
    覆盖默认 target_specs / value_boost。None 时行为与现版完全一致。

    ``use_llm_lite``：大规模是否运行独立的 ``knowledge_llm_lite`` 候选。
    默认 False；LLM 目标规则未经过训练/留出验证，先不让它挤占
    ``knowledge_lite`` 的 1.5s 预算。小规模 ``knowledge_llm`` 不受影响。
    """
    start = time.perf_counter()
    graph_mode = kg_mod.normalize_mode(graph_mode) if kg_mod is not None else "off"
    retrieval_mode = "hybrid" if str(retrieval_mode).lower() == "hybrid" else "predicate"
    trace: dict[str, Any] = {
        "features": {},
        "regime": "nominal",
        "rules_retrieved": [],
        "rules_used": [],
        "rules_effective": [],
        "rules_harmful": [],
        "candidate_attempted": False,
        "candidate_skipped": None,
        "ablation": [],
        "ablation_skipped": False,
        "candidates": [{"strategy": "baseline", "E": float(baseline_E)}],
        "chosen": "baseline",
        "retrieval_ms": 0.0,
        "solve_ms": 0.0,
        "graph_mode": graph_mode,
        "algorithm": algorithm,
        "scope_context": {},
        "graph_expanded": [],
        "graph_only_rules": [],
        "graph_rules": [],
        "graph_ms": 0.0,
        "graph_candidate_attempted": False,
        "graph_candidate_skipped": None,
        "graph_candidate_variant": None,
        "graph_only_effective": [],
        "retrieval_mode": retrieval_mode,
        "hybrid": {},
        "hybrid_candidate_attempted": False,
        "hybrid_candidate_skipped": None,
        "case_candidate_attempted": False,
        "target_candidate_attempted": False,
        "llm_candidate_attempted": False,
        "llm_candidate_skipped": None,
        "llm_target_candidate_attempted": False,
        "lite_candidate_attempted": False,
        "lite_candidate_skipped": None,
        "lite_kicks": 0,
        "lite_accepts": 0,
        "lite_swaps": 0,
        "lite_polish_swaps": 0,
        "lite_polish_rounds": 0,
        "lite_ms": 0.0,
        "lite_kick_size": 8,
        "router": {"used": False},
        "consolidation_rules": [],
        "consolidated_candidate_attempted": False,
    }
    if kb is None:
        trace["solve_ms"] = (time.perf_counter() - start) * 1000
        return baseline_E, baseline_assignment, trace

    try:
        features = feat.extract_features(P, v, load_baseline_profile())
        regime = feat.classify_regime(features, load_baseline_profile())
        t_ret = time.perf_counter()
        scale = "small" if len(P) <= 100 else "large"
        trace["scale"] = scale
        trace["case_hash"] = _case_hash(P, v)
        # V2.7：确定性路由（显式 policy 优先；其次 use_router；否则保持入参默认）。
        router_info: dict[str, Any] = {"used": False}
        if policy is not None:
            policy = (
                router_mod.normalize_policy(policy)
                if router_mod is not None else dict(policy)
            )
            retrieval_mode = str(policy.get("retrieval_mode", retrieval_mode)).lower()
            retrieval_mode = "hybrid" if retrieval_mode == "hybrid" else "predicate"
            graph_mode = str(policy.get("graph_mode", graph_mode)).lower()
            graph_mode = (
                kg_mod.normalize_mode(graph_mode) if kg_mod is not None else "off"
            )
            use_llm_lite = bool(policy.get("use_llm_lite", use_llm_lite))
            use_community = bool(policy.get("use_community", use_community))
            use_embedding = bool(policy.get("use_embedding", use_embedding))
            router_info = {"used": True, "explicit": True, **policy}
        elif use_router and router_mod is not None:
            # 默认策略继承调用方入参；只有统计支持的通道才被 router 改写。
            policy = router_mod.choose_policy(
                kb, regime, scale,
                default={
                    "retrieval_mode": retrieval_mode,
                    "graph_mode": graph_mode,
                    "use_llm_lite": bool(use_llm_lite),
                    "use_community": bool(use_community),
                    "use_embedding": bool(use_embedding),
                },
            )
            retrieval_mode = str(policy.get("retrieval_mode", retrieval_mode))
            graph_mode = (
                kg_mod.normalize_mode(policy.get("graph_mode", "off"))
                if kg_mod is not None else "off"
            )
            use_llm_lite = bool(policy.get("use_llm_lite", False))
            use_community = bool(policy.get("use_community", True))
            use_embedding = bool(policy.get("use_embedding", True))
            router_info = {"used": True, **policy}
        trace["router"] = router_info
        trace["graph_mode"] = graph_mode
        trace["retrieval_mode"] = retrieval_mode
        scope_context = dict(scope_context or {})
        scope_context.setdefault("algorithms", algorithm)
        scope_context.setdefault("regimes", regime)
        scope_context.setdefault("scales", scale)
        trace["scope_context"] = dict(scope_context)
        context = retrieve(
            kb, features, top_k=12, regime=regime, reserved_non_llm=8,
            scope_context=scope_context,
            exclude_provenance={CONSOLIDATION_PROVENANCE},
        )
        hybrid_context: dict[str, Any] | None = None
        if retrieval_mode == "hybrid" and hybrid_mod is not None:
            if len(P) <= 100:
                hybrid_context = hybrid_mod.retrieve_hybrid(
                    kb, features, regime=regime, top_k=8, max_cases=3,
                    use_community=bool(use_community),
                    use_embedding=bool(use_embedding),
                    scope_context=scope_context,
                )
                trace["hybrid"] = hybrid_context.get("hybrid", {})
            else:
                trace["hybrid_skipped"] = "large_n"
        trace["retrieval_ms"] = (time.perf_counter() - t_ret) * 1000
        trace["features"] = features
        trace["regime"] = regime
        all_rules = context.get("rules", [])
        target_types = {"target_priority", "row_priority"}
        llm_rules_all = [
            r for r in all_rules
            if str(r.get("provenance") or "") == LLM_PROVENANCE
        ]
        # V2.7/P2：consolidation 规则独立读取，不进入 base 检索/候选参数合并；
        # 否则新增原型规则会改写旧 knowledge 候选、可能丢掉已有正向。
        consolidation_rules_all = _load_consolidation_rules(
            kb, features, scope_context
        )
        base_rules_all = [
            r for r in all_rules
            if str(r.get("provenance") or "") != LLM_PROVENANCE
        ]
        target_rules = [
            r for r in base_rules_all
            if (r.get("action") or {}).get("type") in target_types
        ]
        llm_target_rules = [
            r for r in llm_rules_all
            if (r.get("action") or {}).get("type") in target_types
        ]
        scalar_rules = [
            r for r in base_rules_all
            if (r.get("action") or {}).get("type") not in target_types
        ]
        llm_scalar_rules = [
            r for r in llm_rules_all
            if (r.get("action") or {}).get("type") not in target_types
        ]
        # 旧规则保留原槽位；LLM 规则单独成候选，不参与旧候选的 top-8 竞争。
        rules = scalar_rules[:8]
        llm_rules = llm_scalar_rules[:4]
        consolidation_rules = [
            r for r in consolidation_rules_all
            if (r.get("action") or {}).get("type") not in target_types
        ][:4]
        rule_ids = [r.get("rule_id") for r in rules]
        llm_rule_ids = [r.get("rule_id") for r in llm_rules]
        target_rule_ids = [r.get("rule_id") for r in target_rules]
        llm_target_rule_ids = [r.get("rule_id") for r in llm_target_rules]
        consolidation_rule_ids = [r.get("rule_id") for r in consolidation_rules]
        trace["rules_retrieved"] = (
            rule_ids + target_rule_ids + llm_rule_ids + llm_target_rule_ids
            + consolidation_rule_ids
        )
        trace["llm_rules_retrieved"] = llm_rule_ids + llm_target_rule_ids
        trace["consolidation_rules"] = consolidation_rule_ids
        trace["retrieved_rules"] = list(trace["rules_retrieved"])  # V1.0 兼容字段
        params = kb._merge_params(rules) if rules else kb._merge_params([])
        consolidation_params: dict[str, Any] | None = None
        if consolidation_rules:
            consolidation_params = kb._merge_params(rules + consolidation_rules)
        # LLM 候选必须是“base + LLM”，不能只 merge LLM 规则：否则会丢掉
        # 种子的 coverage_first/high_value_boost 等已验证正收益，天然弱于 base。
        llm_params: dict[str, Any] | None = None
        if llm_rules:
            llm_params = kb._merge_params(rules + llm_rules)
        target_params: dict[str, Any] | None = None
        if target_rules:
            target_params = kb._merge_params(rules + target_rules)
        llm_target_params: dict[str, Any] | None = None
        if llm_target_rules:
            # 优先级 2：大规模/目标候选只吃 LLM target/row 规则。
            # solver_budget 等标量 LLM 规则不得再混入目标路径。
            llm_target_params = kb._merge_params(
                rules + target_rules + llm_target_rules
            )
        # 目标/武器级动作单独作为 knowledge_target 候选，避免加入新规则时
        # 改变原有 knowledge 候选、反而丢掉已有正向。
        base_params = dict(params)
        base_params["target_specs"] = []
        base_params["row_specs"] = []
        is_large = len(P) > 100
        # 大规模默认目标级候选：不依赖新增规则，避免挤掉原有标量规则。
        # 即使参数中性也保留，作为轻量知识路径的目标先验，不再直接跳过。
        if target_params is None and is_large:
            target_params = dict(base_params)
            target_params["target_specs"] = [dict(_DEFAULT_LARGE_TARGET_SPEC)]
            trace["target_candidate_default"] = True
        # ★ KBA 实验：LLM 知识策略参数覆盖默认目标规格。
        # advice 为 None 时以下各段不执行，行为与现版逐字节一致。
        if advice:
            adv_specs = advice.get("target_specs") or []
            if adv_specs:
                adv_params = dict(base_params)
                adv_params["target_specs"] = [dict(s) for s in adv_specs]
                adv_boost = float(advice.get("value_boost", 1.0))
                if adv_boost > 1.0:
                    adv_params["value_boost"] = max(
                        float(adv_params.get("value_boost", 1.0)), adv_boost)
                trace["advice_source"] = advice.get("advice_source", "llm_advised")
                trace["advice_specs"] = adv_specs
                trace["advice_reasoning"] = advice.get("advice_reasoning", "")
                target_params = adv_params

        if (
            not rules and not llm_rules and not consolidation_rules
            and not is_large and not advice
        ):
            trace["solve_ms"] = (time.perf_counter() - start) * 1000
            return baseline_E, baseline_assignment, trace

        graph_rules: list[dict[str, Any]] = []
        graph_only: list[dict[str, Any]] = []
        if retrieval_mode == "hybrid" and hybrid_context is not None:
            hybrid_meta = (hybrid_context or {}).get("hybrid", {}) or {}
            graph_ids = list(hybrid_meta.get("graph_rules", []))
            for rid in graph_ids:
                rule = kb.get_rule(str(rid))
                if rule and rule.get("status") == "active" and rule.get("is_latest"):
                    graph_rules.append(rule)
            known = {str(r.get("rule_id")) for r in rules}
            graph_only = [
                r for r in graph_rules if str(r.get("rule_id")) not in known
            ]
            trace["graph_expanded"] = list(graph_ids)
            trace["graph_only_rules"] = [str(r.get("rule_id")) for r in graph_only]
            trace["graph_ms"] = 0.0
        elif graph_mode != "off" and kg_mod is not None:
            t_graph = time.perf_counter()
            try:
                graph_rules = kg_mod.expand_rules(
                    kb, rule_ids, regime=regime, max_hops=2, limit=8,
                    exclude_provenance={LLM_PROVENANCE},
                    scope_context=scope_context,
                )
            except Exception as exc:
                trace["graph_error"] = str(exc)
                graph_rules = []
            trace["graph_ms"] = (time.perf_counter() - t_graph) * 1000
            known = {str(r.get("rule_id")) for r in rules}
            graph_only = [
                r for r in graph_rules if str(r.get("rule_id")) not in known
            ]
            trace["graph_expanded"] = [str(r.get("rule_id")) for r in graph_rules]
            trace["graph_only_rules"] = [str(r.get("rule_id")) for r in graph_only]

        # 大规模也不再直接跳过：改用 _run_lite_candidate 的 O(K·n·m) 轻量路径。
        # 只有连 P/v 都不可用时才会提前返回。
    except Exception as exc:
        trace["error"] = f"feature/retrieval: {exc}"
        trace["solve_ms"] = (time.perf_counter() - start) * 1000
        return baseline_E, baseline_assignment, trace

    best_E = float(baseline_E)
    best_a = list(baseline_assignment)
    best_strategy = "baseline"
    best_params: dict[str, Any] = dict(params)
    best_rules: list[str] = []

    rule_index: dict[str, dict[str, Any]] = {
        str(r.get("rule_id")): r for r in rules
    }
    graph_rule_ids: list[str] = []
    graph_params: dict[str, Any] | None = None
    graph_variant: str | None = None
    allow_graph_candidate = graph_mode == "on" or (
        retrieval_mode == "hybrid" and hybrid_context is not None
    )
    if allow_graph_candidate and graph_only:
        if len(P) > 100:
            trace["graph_candidate_skipped"] = "large_n"
        elif time_budget - (time.perf_counter() - start) < 0.25:
            trace["graph_candidate_skipped"] = "time_budget"
        else:
            seen = {str(r.get("rule_id")) for r in rules}
            union_rules = list(rules)
            for rule in graph_only:
                rid = str(rule.get("rule_id"))
                if rid not in seen:
                    seen.add(rid)
                    union_rules.append(rule)
            union_ids = [str(r.get("rule_id")) for r in union_rules]
            union_params = kb._merge_params(union_rules)
            if union_params != base_params:
                graph_params = union_params
                graph_rule_ids = union_ids
                graph_variant = "union"
            else:
                only_params = kb._merge_params(graph_only)
                if only_params != base_params:
                    graph_params = only_params
                    graph_rule_ids = [str(r.get("rule_id")) for r in graph_only]
                    graph_variant = "graph_only"
            if graph_params is None:
                trace["graph_candidate_skipped"] = "params_unchanged"
            else:
                for rule in union_rules:
                    rule_index[str(rule.get("rule_id"))] = rule
                trace["graph_rules"] = list(graph_rule_ids)
                trace["graph_candidate_variant"] = graph_variant
    elif graph_mode == "shadow":
        trace["graph_candidate_skipped"] = "shadow_mode"
    elif graph_mode == "on" or (retrieval_mode == "hybrid" and hybrid_context is not None):
        trace["graph_candidate_skipped"] = "no_expansion"

    for rule in target_rules + llm_rules + llm_target_rules + consolidation_rules:
        rule_index[str(rule.get("rule_id"))] = rule

    if is_large:
        # 200×500 只跑轻量候选：baseline 上扰动 + 受限 swap，避免重新调用 solver。
        # LLM 规则不进入 lite 的旧规则参数，避免挤占稳定候选。
        # ★ trace 显式化（避免"写了不用"的误读）：大例路径不消费 graph 规则、不跑 target/case/hybrid
        #   候选、默认不跑 knowledge_llm_lite。下面把"实际未启用"的原因写进 trace，
        #   使 AB/评估能区分"该规模本就不设计此候选"与"候选失败"。
        trace["large_lite_only"] = True
        trace["graph_applied"] = False
        if graph_mode == "on":
            trace.setdefault("graph_candidate_skipped", "large_lite_path")
        trace.setdefault("target_candidate_skipped", "large_lite_path")
        trace.setdefault("case_candidate_skipped", "large_lite_path")
        trace.setdefault("hybrid_candidate_skipped", "large_lite_path")
        trace.setdefault("llm_candidate_skipped", "large_lite_no_llm_or_disabled")
        lite_params = dict(target_params if target_params is not None else base_params)
        if not lite_params.get("target_specs"):
            lite_params["target_specs"] = [dict(_DEFAULT_LARGE_TARGET_SPEC)]
        # ★ KBA 实验：advice 在场时，轻量候选改用 LLM 建议的目标规格；
        # baseline 仍是起点、只收严格改进，P2>=P1 不受影响。
        if advice and (advice.get("target_specs") or []):
            lite_params["target_specs"] = [dict(s) for s in advice["target_specs"]]
            adv_boost = float(advice.get("value_boost", 1.0))
            if adv_boost > 1.0:
                lite_params["value_boost"] = max(
                    float(lite_params.get("value_boost", 1.0)), adv_boost)
            trace["lite_advice_applied"] = True
        candidate_params: list[tuple[str, dict[str, Any], list[str]]] = [
            ("knowledge_lite", lite_params, rule_ids + target_rule_ids),
        ]
        # LLM 目标级/武器级规则单独成 lite 候选；solver_budget 等标量规则
        # 不进入 lite，避免无意义地增加开销。
        if llm_target_params is not None and (
            llm_target_params != lite_params or llm_target_rule_ids
        ):
            if llm_rules:
                trace["llm_scalar_rules_excluded_from_lite"] = list(llm_rule_ids)
            if use_llm_lite:
                required = {str(x) for x in llm_target_rule_ids}
                validated = _validated_llm_rule_ids(kb, algorithm)
                if required and not required.issubset(validated):
                    # 优先级 4：holdout 未通过时，即使传 --llm-lite 也不运行。
                    trace["llm_candidate_skipped"] = "llm_lite_not_validated"
                    trace["llm_validated_rules"] = sorted(validated)
                else:
                    candidate_params.append((
                        "knowledge_llm_lite",
                        dict(llm_target_params),
                        rule_ids + target_rule_ids + llm_target_rule_ids,
                    ))
            else:
                # LLM 目标规则尚未通过训练/留出验证；默认不挤占基础 lite 预算。
                trace["llm_candidate_skipped"] = "llm_lite_disabled"
        elif llm_rules or llm_target_rules:
            trace["llm_candidate_skipped"] = "large_lite_no_target_rules"
    else:
        candidate_params: list[tuple[str, dict[str, Any], list[str]]] = []
        # 只有存在 base/LLM/target/advice 时才跑原 knowledge 候选；
        # 纯 consolidation 场景只加独立候选，避免改变 base 行为。
        if rules or llm_rules or target_rules or advice:
            candidate_params.append(("knowledge", dict(base_params), rule_ids))
            # 小规模才加保守候选。
            if base_params.get("coverage_first"):
                conservative = dict(base_params)
                conservative["coverage_first"] = False
                candidate_params.append(
                    ("knowledge_no_coverage", conservative, rule_ids)
                )
        # V2.7/P2：consolidation 原型规则独立成候选，base 候选保持原样。
        if consolidation_params is not None and consolidation_rules:
            cons_params = dict(consolidation_params)
            cons_params["target_specs"] = []
            cons_params["row_specs"] = []
            cons_ids = rule_ids + consolidation_rule_ids
            if cons_params != base_params or cons_ids != rule_ids:
                candidate_params.append(
                    ("knowledge_consolidated", cons_params, cons_ids)
                )
                trace["consolidated_candidate_attempted"] = True
        # LLM 规则单独成候选，不参与旧 knowledge 的槽位竞争。
        if llm_params is not None and (llm_params != base_params or llm_rule_ids):
            candidate_params.append(
                ("knowledge_llm", dict(llm_params), rule_ids + llm_rule_ids)
            )
        # 目标级/武器级动作单独成一个候选；即使变差也不会污染原 knowledge 候选。
        if target_params is not None and target_params != base_params:
            candidate_params.append(
                ("knowledge_target", dict(target_params), rule_ids + target_rule_ids)
            )
        if (
            llm_target_params is not None
            and (llm_target_params != llm_params or llm_target_rule_ids)
        ):
            candidate_params.append(
                ("knowledge_llm_target", dict(llm_target_params),
                 rule_ids + target_rule_ids + llm_target_rule_ids)
            )
    if hybrid_context is not None:
        hybrid_rules = list(hybrid_context.get("rules", []) or [])
        hybrid_ids = [str(r.get("rule_id")) for r in hybrid_rules]
        hybrid_params = hybrid_context.get("solver_params", {}) or {}
        for rule in hybrid_rules:
            rule_index[str(rule.get("rule_id"))] = rule
        if (
            hybrid_ids
            and (hybrid_params != params or hybrid_ids != rule_ids)
            and time_budget - (time.perf_counter() - start) >= 0.25
        ):
            candidate_params.append(("knowledge_hybrid", dict(hybrid_params), hybrid_ids))
        else:
            trace["hybrid_candidate_skipped"] = "params_unchanged"

        # 相似案例单独作为候选：验证案例召回本身是否优于谓词/融合候选。
        case_ids = list((hybrid_context.get("hybrid") or {}).get("case_rules", []))
        case_rules = []
        for rid in case_ids:
            rule = kb.get_rule(str(rid))
            if rule and rule.get("status") == "active" and rule.get("is_latest"):
                case_rules.append(rule)
                rule_index[str(rid)] = rule
        if case_rules and time_budget - (time.perf_counter() - start) >= 0.25:
            case_params = kb._merge_params(case_rules)
            case_ids_clean = [str(r.get("rule_id")) for r in case_rules]
            if case_params != params or case_ids_clean != rule_ids:
                candidate_params.append(("knowledge_case", case_params, case_ids_clean))
    if graph_params is not None and graph_rule_ids:
        candidate_params.append(("knowledge_graph", graph_params, graph_rule_ids))

    # 大规模局部搜索代价高；baseline 已接近最优，知识候选只做少量改进。
    has_llm_lite = any(name == "knowledge_llm_lite" for name, _, _ in candidate_params)
    # 优先级 3：显式开启 LLM lite 时，让它先跑一个固定小时间片；
    # 基础 lite 随后用剩余预算，仍由真实 E 选优。
    llm_lite_first = bool(use_llm_lite and has_llm_lite)
    if llm_lite_first:
        candidate_params.sort(
            key=lambda item: 0 if item[0] == "knowledge_llm_lite" else 1
        )
    if len(P) <= 100:
        max_local = 20
    elif len(P) <= 250:
        max_local = 6
    else:
        max_local = 3
    if time_budget - (time.perf_counter() - start) < 0.25:
        max_local = min(max_local, 2)

    for name, cand_params, cand_rules in candidate_params:
        if time.perf_counter() - start > time_budget:
            break
        try:
            trace["candidate_attempted"] = True
            if name == "knowledge_graph":
                trace["graph_candidate_attempted"] = True
            if name == "knowledge_hybrid":
                trace["hybrid_candidate_attempted"] = True
            if name == "knowledge_case":
                trace["case_candidate_attempted"] = True
            if name == "knowledge_target":
                trace["target_candidate_attempted"] = True
            if name == "knowledge_llm":
                trace["llm_candidate_attempted"] = True
            if name == "knowledge_llm_target":
                trace["llm_target_candidate_attempted"] = True
            if name in {"knowledge_lite", "knowledge_llm_lite"}:
                if name == "knowledge_llm_lite":
                    trace["llm_candidate_attempted"] = True
                    trace["llm_target_candidate_attempted"] = True
                trace["lite_candidate_attempted"] = True
                remaining = time_budget - (time.perf_counter() - start) - 0.02
                lite_budget = remaining
                if name == "knowledge_llm_lite" and llm_lite_first:
                    # 先给 LLM lite 一个固定小片；默认关闭时不会走到这里。
                    lite_budget = min(
                        0.40, max(0.10, remaining * 0.25)
                    )
                    trace["llm_lite_order"] = "first"
                    trace["llm_lite_budget_s"] = round(lite_budget, 3)
                # 兼容旧的后置模式：若以后改成 LLM lite 后置，基础 lite 预留。
                if (
                    name == "knowledge_lite"
                    and use_llm_lite
                    and has_llm_lite
                    and not llm_lite_first
                ):
                    reserve = min(0.25, max(0.0, remaining * 0.25))
                    lite_budget = remaining - reserve
                    trace["llm_lite_budget_reserved"] = round(reserve, 3)
                if lite_budget < 0.02:
                    trace["lite_candidate_skipped"] = "time_budget"
                    trace["candidates"].append(
                        {"strategy": name, "skipped": "time_budget"}
                    )
                    continue
                E, a, lite_meta = _run_lite_candidate(
                    P,
                    v,
                    cand_params,
                    baseline_E,
                    baseline_assignment,
                    seed=seed,
                    time_budget=max(0.05, min(1.30, lite_budget)),
                    max_kicks=16,
                    kick_size=8,
                )
                trace["lite_kicks"] = int(lite_meta.get("kicks", 0))
                trace["lite_accepts"] = int(lite_meta.get("accepts", 0))
                trace["lite_swaps"] = int(lite_meta.get("swaps", 0))
                trace["lite_polish_swaps"] = int(lite_meta.get("polish_swaps", 0))
                trace["lite_polish_rounds"] = int(lite_meta.get("polish_rounds", 0))
                trace["lite_ms"] = round(float(lite_meta.get("ms", 0.0)), 3)
                trace["lite_kick_size"] = int(lite_meta.get("kick_size", 8))
                # ★ anytime 标注：lite 以墙钟 time_budget 为中断，同 seed 不同负载 kick 数会变，
                #   故 lite 路径 P2 非严格确定。trace 显式标出，回归对比时按 kicks 校准、勿当确定性。
                trace["lite_anytime"] = True
                if name == "knowledge_llm_lite":
                    trace["llm_lite_kicks"] = int(lite_meta.get("kicks", 0))
                    trace["llm_lite_ms"] = round(float(lite_meta.get("ms", 0.0)), 3)
            else:
                do_local = time.perf_counter() - start < time_budget
                E, a = _run_candidate(
                    P, v, cand_params, seed=seed, max_local=max_local,
                    do_local=do_local, algorithm=algorithm,
                )
            trace["candidates"].append(
                {"strategy": name, "E": round(float(E), 6), "rules": cand_rules}
            )
            if E > best_E + 1e-9:
                best_E, best_a, best_strategy = float(E), a, name
                best_params = cand_params
                best_rules = list(cand_rules)
        except Exception as exc:
            trace["candidates"].append({"strategy": name, "error": str(exc)})

    trace["chosen"] = best_strategy
    trace["rules_used"] = list(best_rules) if best_strategy.startswith("knowledge") else []

    # 负证据：只在小规模做 top-2 规则 ablation；大规模跳过，不伪造 effective。
    if best_strategy.startswith("knowledge") and best_rules:
        if len(P) <= 100:
            best_rule_dicts = [
                rule_index[rid] for rid in best_rules if rid in rule_index
            ]
            if best_strategy == "knowledge_graph":
                # graph 规则排在上下文规则之后，必须单独测 graph-only 规则。
                graph_only_ids = [str(r.get("rule_id")) for r in graph_only]
                ablation_rules = [
                    rule_index[rid] for rid in graph_only_ids[:2] if rid in rule_index
                ]
                for rule in rules[:1]:
                    if rule not in ablation_rules:
                        ablation_rules.append(rule)
            else:
                ablation_rules = best_rule_dicts[:2]

            for rule in ablation_rules:
                rid = str(rule.get("rule_id"))
                subset = [
                    r for r in best_rule_dicts if str(r.get("rule_id")) != rid
                ]
                if not subset:
                    continue
                subset_params = KnowledgeBase._merge_params(subset)
                if subset_params == best_params:
                    trace["ablation"].append(
                        {"rule_id": rid, "delta": 0.0, "reason": "params_unchanged"}
                    )
                    continue
                if time.perf_counter() - start > time_budget:
                    trace["ablation_skipped"] = True
                    break
                try:
                    E_without, _ = _run_candidate(
                        P,
                        v,
                        subset_params,
                        seed=seed,
                        max_local=max_local,
                        do_local=time.perf_counter() - start < time_budget,
                        algorithm=algorithm,
                    )
                    delta = float(best_E) - float(E_without)
                    trace["ablation"].append(
                        {"rule_id": rid, "E_without": round(float(E_without), 6),
                         "delta": round(delta, 6)}
                    )
                    if delta > 1e-9:
                        trace["rules_effective"].append(rid)
                    elif delta < -1e-9:
                        trace["rules_harmful"].append(rid)
                except Exception as exc:
                    trace["ablation"].append({"rule_id": rid, "error": str(exc)})
        else:
            trace["ablation_skipped"] = True

    graph_only_ids = {str(r.get("rule_id")) for r in graph_only}
    graph_only_ids.update(str(x) for x in trace.get("graph_only_rules", []))
    trace["graph_only_effective"] = [
        rid for rid in trace["rules_effective"] if rid in graph_only_ids
    ]

    trace["solve_ms"] = (time.perf_counter() - start) * 1000
    trace["total_ms"] = trace["solve_ms"]
    return best_E, best_a, trace


def _normalize_validation_cases(validation_cases: list[Any]) -> list[tuple[list[list[float]], list[float]]]:
    cases: list[tuple[list[list[float]], list[float]]] = []
    for item in validation_cases or []:
        if isinstance(item, dict):
            P = item.get("P") or item.get("p")
            v = item.get("v") or item.get("V")
        else:
            P, v = item
        if P is None or v is None:
            continue
        cases.append((P, v))
    return cases


def _validation_context(
    P: list[list[float]],
    v: list[float],
    algorithm: str = "ls",
    scope_context: dict[str, Any] | None = None,
) -> tuple[dict[str, float], str, dict[str, Any]]:
    profile = load_baseline_profile()
    features = feat.extract_features(P, v, profile)
    regime = feat.classify_regime(features, profile)
    context = dict(scope_context or {})
    context.setdefault("algorithms", algorithm)
    context.setdefault("regimes", regime)
    context.setdefault("scales", "small" if len(P) <= 100 else "large")
    return features, regime, context


def _validation_base_rules(
    kb: KnowledgeBase,
    features: dict[str, float],
    regime: str,
    scope_context: dict[str, Any],
    exclude_rule_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    context = retrieve(
        kb, features, top_k=12, regime=regime, reserved_non_llm=8,
        scope_context=scope_context,
    )
    excluded = {str(x) for x in (exclude_rule_ids or set())}
    base = [
        r for r in (context.get("rules", []) or [])
        if str(r.get("provenance") or "") != LLM_PROVENANCE
        and str(r.get("rule_id") or "") not in excluded
    ]
    target_types = {"target_priority", "row_priority"}
    target = [
        r for r in base
        if (r.get("action") or {}).get("type") in target_types
    ]
    scalar = [
        r for r in base
        if (r.get("action") or {}).get("type") not in target_types
    ]
    return scalar[:8] + target


def _rule_validation_score(
    kb: KnowledgeBase,
    rule: dict[str, Any],
    cases: list[tuple[list[list[float]], list[float]]],
    seed: int,
    algorithm: str = "ls",
    exclude_rule_ids: set[str] | None = None,
) -> tuple[float, int]:
    """条件命中才应用规则；候选始终是 base + rule。

    返回 ``(固定验证集上的平均 E, 条件命中案例数)``。未命中的案例
    使用 base 参数，因此所有规则在同一验证集上可比较。
    """
    total = 0.0
    matched = 0
    for P, v in cases:
        features, regime, scope_context = _validation_context(P, v, algorithm)
        base_rules = _validation_base_rules(
            kb, features, regime, scope_context, exclude_rule_ids
        )
        params = KnowledgeBase._merge_params(base_rules)
        if (
            KnowledgeBase._matches(rule.get("condition") or {}, features)
            and scope_matches(rule.get("scope"), scope_context)
        ):
            params = KnowledgeBase._merge_params(base_rules + [rule])
            matched += 1
        E, _ = _run_candidate(
            P, v, params, seed=seed, max_local=5, do_local=True,
            algorithm=algorithm,
        )
        total += float(E)
    return total / max(1, len(cases)), matched


def _rule_mean_E(
    kb: KnowledgeBase,
    rule: dict[str, Any],
    cases: list[tuple[list[list[float]], list[float]]],
    seed: int,
    algorithm: str = "ls",
    exclude_rule_ids: set[str] | None = None,
) -> float:
    score, _ = _rule_validation_score(
        kb, rule, cases, seed, algorithm=algorithm,
        exclude_rule_ids=exclude_rule_ids,
    )
    return score


def resolve_conflicts_auto(
    kb: KnowledgeBase,
    validation_cases: list[Any],
    max_conflicts: int = 20,
    seed: int = 20261116,
    algorithm: str = "ls",
) -> list[dict[str, Any]]:
    """用验证集 E 自动消解 open conflicts：保留高 E 规则，输家 quarantine。

    validation_cases 支持 ``[(P, v), ...]`` 或 ``[{"P": ..., "v": ...}, ...]``；
    没有验证集或两条规则在该集合上均未命中时，退化为按置信度选择。
    候选统一为 ``base + rule``，并在 base 中排除冲突双方，避免自证。
    """
    cases = _normalize_validation_cases(validation_cases)
    results: list[dict[str, Any]] = []
    for conflict in kb.open_conflicts()[:max_conflicts]:
        cid = str(conflict["conflict_id"])
        rule_a = kb.get_rule(str(conflict["rule_a"]))
        rule_b = kb.get_rule(str(conflict["rule_b"]))
        if not rule_a or not rule_b or rule_a.get("status") != "active" or rule_b.get("status") != "active":
            kb.resolve_conflict(cid, "rule_not_active", status="resolved", resolved_by="validation_E")
            results.append({"conflict_id": cid, "resolution": "rule_not_active"})
            continue

        ea = eb = 0.0
        ma = mb = 0
        if cases:
            excluded = {str(rule_a["rule_id"]), str(rule_b["rule_id"])}
            ea, ma = _rule_validation_score(
                kb, rule_a, cases, seed, algorithm=algorithm,
                exclude_rule_ids=excluded,
            )
            eb, mb = _rule_validation_score(
                kb, rule_b, cases, seed, algorithm=algorithm,
                exclude_rule_ids=excluded,
            )
        if cases and ma > 0 and mb > 0:
            winner, loser = (rule_a, rule_b) if ea >= eb else (rule_b, rule_a)
            resolution = (
                f"validation_E: {winner['rule_id']} {max(ea, eb):.6f} >= "
                f"{min(ea, eb):.6f} (matched {ma}/{mb})"
            )
            mode = "validation_E"
        else:
            winner, loser = (
                (rule_a, rule_b)
                if float(rule_a.get("confidence", 0.0)) >= float(rule_b.get("confidence", 0.0))
                else (rule_b, rule_a)
            )
            resolution = (
                f"confidence: {winner['rule_id']} "
                f"{float(winner.get('confidence', 0.0)):.3f}"
            )
            mode = "confidence"

        kb.set_status(str(loser["rule_id"]), "quarantined")
        kb.resolve_conflict(cid, resolution, status="resolved", resolved_by=mode)
        results.append(
            {
                "conflict_id": cid,
                "winner": winner["rule_id"],
                "loser": loser["rule_id"],
                "resolution": resolution,
                "resolved_by": mode,
            }
        )
    return results


def run_pipeline(
    P: list[list[float]],
    v: list[float],
    file_name: str,
    kb: KnowledgeBase | None,
    baseline_E: float,
    baseline_assignment: list[int],
    time_budget: float = 1.5,
    seed: int = 20261116,
    real_reflection: dict[str, Any] | None = None,
    reflection_mode: str = "auto",
    update_kb: bool = True,
    graph_mode: str = "off",
    use_family_prior: bool = False,
    extended_conflicts: bool = False,
    retrieval_mode: str = "predicate",
    advice: dict[str, Any] | None = None,
    use_llm_lite: bool = False,
    algorithm: str = "ls",
    scope_context: dict[str, Any] | None = None,
    validation_cases: list[Any] | None = None,
    use_router: bool = False,
    policy: dict[str, Any] | None = None,
) -> tuple[float, list[int], dict[str, Any]]:
    """rethink + 反思记录 + 知识库增量更新；异常由调用方回退。

    reflection_mode:
    - ``auto``：有合法真实记录就用，否则回退 mock；
    - ``real``：优先真实记录，失败仍回退 mock 并记录 fallback；
    - ``mock``：强制 mock，用于对照实验。

    graph_mode:
    - ``off``：不查图，与 V2.0 行为一致；
    - ``shadow``：查图并记录命中，不改变候选；
    - ``on``：图扩展参与 ``knowledge_graph`` 候选。

    use_family_prior:
    - True 时用动作家族成功率收缩新规则置信度（冷启动）；默认 False。
    extended_conflicts:
    - True 时冲突检测扩展到条件区间重叠/同动作参数差异；默认 False。
    retrieval_mode:
    - ``predicate``：V2.2 谓词检索；``hybrid``：V2.3 谓词+图+相似案例 RRF。

    validation_cases:
    - 冲突自动消解使用的固定验证集；默认不使用当前用例做单例验证。
    """
    E2, a2, trace = rethink_solve(
        P,
        v,
        baseline_E,
        baseline_assignment,
        kb,
        time_budget=time_budget,
        seed=seed,
        graph_mode=graph_mode,
        retrieval_mode=retrieval_mode,
        advice=advice,
        use_llm_lite=use_llm_lite,
        algorithm=algorithm,
        scope_context=scope_context,
        use_router=use_router,
        policy=policy,
    )
    if kb is None or kb.read_only or not update_kb:
        trace["reflection_source"] = "none"
        return E2, a2, trace

    try:
        features = trace.get("features") or feat.extract_features(P, v, load_baseline_profile())
        if reflection_mode not in {"auto", "real", "mock"}:
            reflection_mode = "auto"

        record: dict[str, Any] | None = None
        if reflection_mode in {"auto", "real"} and real_reflection is not None:
            try:
                record = make_real_record(
                    real_reflection,
                    case_id=file_name,
                    features=features,
                    baseline_E=baseline_E,
                    baseline_assignment=baseline_assignment,
                    total_v=sum(float(x) for x in v),
                )
                trace["reflection_source"] = record.get("source", "task2_reflection_v1")
            except Exception as exc:
                trace["reflection_error"] = str(exc)
                record = None

        if record is None:
            record = make_mock_record(
                file_name,
                P,
                v,
                baseline_E,
                baseline_assignment,
                features,
            )
            trace["reflection_source"] = "mock_reflection_v1"
            if reflection_mode == "real":
                trace["reflection_fallback"] = "mock"

        total = sum(float(x) for x in v)
        record["after"] = {
            "E": float(E2),
            "E_over_total": float(E2 / total) if total > 0 else 0.0,
        }
        record["delta_E"] = float(E2 - baseline_E)
        record["chosen"] = trace.get("chosen", "baseline")
        record["rules_used"] = trace.get("rules_used", [])
        record["rules_effective"] = trace.get("rules_effective", [])
        record["rules_harmful"] = trace.get("rules_harmful", [])
        record["rules_retrieved"] = trace.get("rules_retrieved", [])
        record["candidate_attempted"] = bool(trace.get("candidate_attempted", False))
        record["trace"] = trace
        # V2.7：稳定 case 身份，供 experiences 去重 / evidence 按 case 计数。
        record["case_hash"] = trace.get("case_hash") or _case_hash(P, v)

        new_rules = extract_rules(record, use_llm=False)
        trace["family_prior"] = []
        for rule in new_rules:
            existing = kb.get_rule(rule["rule_id"])
            if existing is None and use_family_prior and kg_mod is not None:
                try:
                    prior = kg_mod.family_prior(
                        kb, rule["action"].get("type"), trace.get("regime", "nominal")
                    )
                    if prior.get("prior") is not None:
                        before = float(rule.get("confidence", 0.5))
                        rule["confidence"] = kg_mod.blend_confidence(
                            before, 0, prior["prior"]
                        )
                        trace["family_prior"].append({
                            "rule_id": rule["rule_id"],
                            "before": round(before, 6),
                            "after": round(float(rule["confidence"]), 6),
                            "prior": prior["prior"],
                        })
                except Exception as exc:
                    trace.setdefault("family_prior_error", str(exc))
            if existing is None:
                kb.add_rule(rule, reason="runtime_extract")
            kb.detect_conflicts(rule, extended=extended_conflicts)
        exp_id = kb.add_experience(record)
        trace["new_rules"] = [r["rule_id"] for r in new_rules]

        # V2.1/V2.3：图随经验增量更新；shadow/hybrid 也更新，off 保持 V2.0 行为。
        if (
            trace.get("graph_mode", "off") != "off"
            or trace.get("retrieval_mode") == "hybrid"
        ) and kg_mod is not None:
            try:
                trace["graph_updated"] = kg_mod.update_from_experience(kb, exp_id, record)
            except Exception as exc:
                trace["graph_update_error"] = str(exc)

        # 固定验证集优先；没有验证集时只在小规模按置信度消解，不再拿当前用例自证。
        if validation_cases:
            trace["conflicts_resolved"] = resolve_conflicts_auto(
                kb, validation_cases, max_conflicts=1, seed=seed,
                algorithm=algorithm,
            )
        elif len(P) <= 250:
            trace["conflicts_resolved"] = resolve_conflicts_auto(
                kb, [], max_conflicts=1, seed=seed, algorithm=algorithm,
            )
        else:
            trace["conflicts_resolved"] = []
    except Exception as exc:
        trace["knowledge_update_error"] = str(exc)

    return E2, a2, trace
