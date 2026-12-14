#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P/v 场景特征提取（任务 3 v1.0）

只依赖官方输入 P（n×m，武器×目标）和 v（m），不依赖任何类型/位置元数据。
输出 20—40 个标量，500×200 单例应在 50 ms 内完成。
"""

from __future__ import annotations

import math
import statistics
from typing import Any

Matrix = list[list[float]]
Vector = list[float]

# 官方名义基线的统计画像（来自 20×50 / 200×500 两个无变化用例的平均量级）。
# v_mean 仅用于 delta_v_mean 统计，不进入新规则条件；规则优先使用
# v_cv / v_gini / v_top10_share / high_value_ratio 等尺度无关特征。
DEFAULT_BASELINE_PROFILE: dict[str, float] = {
    "n_over_m": 2.5,
    "p_mean": 0.217,
    "p_zero_ratio": 0.470,
    "v_mean": 51.6,
    "v_cv": 0.570,
    "high_value_ratio": 0.28,
}

EPS = 1e-12


def _safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if abs(b) > EPS else default


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _entropy(weights: list[float]) -> float:
    total = sum(weights)
    if total <= EPS:
        return 0.0
    h = 0.0
    for x in weights:
        if x > 0:
            p = x / total
            h -= p * math.log(p + EPS)
    return h


def _gini(values: list[float]) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    n = len(xs)
    total = sum(xs)
    if total <= EPS:
        return 0.0
    # Gini = (2 * sum(i*x_i) / (n*sum(x)) - (n+1)/n)
    weighted = sum((i + 1) * x for i, x in enumerate(xs))
    return (2.0 * weighted / (n * total)) - (n + 1.0) / n


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return _safe_div(num, dx * dy, 0.0)


def extract_features(
    P: Matrix,
    v: Vector,
    baseline_profile: dict[str, float] | None = None,
) -> dict[str, float]:
    """从 P/v 提取标量特征；不修改输入。"""
    n = len(P)
    m = len(v)
    if n == 0 or m == 0:
        raise ValueError("P/v 不能为空")
    if any(len(row) != m for row in P):
        raise ValueError("P 的列数必须等于 len(v)")
    baseline = dict(DEFAULT_BASELINE_PROFILE)
    if baseline_profile:
        baseline.update({k: float(x) for k, x in baseline_profile.items() if k in baseline})

    flat: list[float] = []
    row_max: list[float] = []
    row_mean: list[float] = []
    row_sum: list[float] = []
    row_nonzero: list[int] = []
    col_max = [0.0] * m
    col_sum = [0.0] * m
    col_nonzero = [0] * m
    col_second = [0.0] * m

    for i, row in enumerate(P):
        rmax = 0.0
        rsum = 0.0
        rnz = 0
        for j, p in enumerate(row):
            x = float(p)
            flat.append(x)
            rsum += x
            if x > 0.0:
                rnz += 1
            if x > rmax:
                rmax = x
            if x > col_max[j]:
                col_second[j] = col_max[j]
                col_max[j] = x
            elif x > col_second[j]:
                col_second[j] = x
            col_sum[j] += x
            if x > 0.0:
                col_nonzero[j] += 1
        row_max.append(rmax)
        row_mean.append(_safe_div(rsum, m))
        row_sum.append(rsum)
        row_nonzero.append(rnz)

    flat_sorted = sorted(flat)
    total_v = sum(float(x) for x in v)
    vf = [float(x) for x in v]
    v_mean = statistics.fmean(vf)
    v_std = statistics.pstdev(vf) if m > 1 else 0.0
    v_cv = _safe_div(v_std, v_mean, 0.0)
    vs = sorted(vf)
    q25 = _quantile(vs, 0.25)
    q75 = _quantile(vs, 0.75)
    high_idx = [j for j, x in enumerate(vf) if x >= q75]
    low_idx = [j for j, x in enumerate(vf) if x <= q25]
    if not high_idx:
        high_idx = list(range(m))
    if not low_idx:
        low_idx = list(range(m))

    high_value_mean_p = statistics.fmean(col_max[j] for j in high_idx)
    low_value_mean_p = statistics.fmean(col_max[j] for j in low_idx)
    high_value_ratio = len(high_idx) / m

    # 理论上界：假设每列可被所有武器各打一次（比真实可行解宽松）。
    upper = 0.0
    for j in range(m):
        survival = 1.0
        for i in range(n):
            survival *= 1.0 - float(P[i][j])
        upper += vf[j] * (1.0 - survival)

    weighted_top2 = 0.0
    for j in range(m):
        p1 = col_max[j]
        p2 = col_second[j]
        weighted_top2 += vf[j] * (1.0 - (1.0 - p1) * (1.0 - p2))

    nonzero = sum(1 for x in flat if x > 0.0)
    p_mean = statistics.fmean(flat)
    p_std = statistics.pstdev(flat) if flat else 0.0
    row_max_mean = statistics.fmean(row_max)
    row_max_std = statistics.pstdev(row_max) if n > 1 else 0.0
    col_max_mean = statistics.fmean(col_max)
    col_max_std = statistics.pstdev(col_max) if m > 1 else 0.0

    row_entropy = statistics.fmean(_entropy(row) for row in P) if n else 0.0
    col_entropy = statistics.fmean(
        _entropy([P[i][j] for i in range(n)]) for j in range(m)
    ) if m else 0.0
    row_top1_share = statistics.fmean(
        _safe_div(max(row), sum(row), 0.0) for row in P
    ) if n else 0.0
    row_gap = statistics.fmean(
        _safe_div(max(row) - (sorted(row)[-2] if len(row) > 1 else 0.0), max(row), 0.0)
        for row in P
    ) if n else 0.0
    col_gap = statistics.fmean(
        _safe_div(col_max[j] - col_second[j], col_max[j], 0.0) for j in range(m)
    ) if m else 0.0
    effective_weapons = statistics.fmean(col_nonzero) if m else 0.0
    coverage = sum(1 for x in col_max if x > 0.0) / m if m else 0.0

    top1_share = _safe_div(max(vf), total_v, 0.0)
    top10_count = max(1, int(math.ceil(0.1 * m)))
    top10_share = _safe_div(sum(sorted(vf, reverse=True)[:top10_count]), total_v, 0.0)
    value_entropy = _entropy(vf)

    features: dict[str, float] = {
        "n": float(n),
        "m": float(m),
        "n_over_m": _safe_div(n, m, 0.0),
        "log_nm": math.log(max(1, n * m)),
        "p_mean": p_mean,
        "p_nonzero_mean": statistics.fmean([x for x in flat if x > 0.0]) if nonzero else 0.0,
        "p_zero_ratio": 1.0 - nonzero / len(flat),
        "p_std": p_std,
        "p50": _quantile(flat_sorted, 0.50),
        "p90": _quantile(flat_sorted, 0.90),
        "p99": _quantile(flat_sorted, 0.99),
        "p_gt_09": sum(1 for x in flat if x > 0.9) / len(flat),
        "p_lt_001": sum(1 for x in flat if x < 0.01) / len(flat),
        "row_max_mean": row_max_mean,
        "row_max_std": row_max_std,
        "row_mean_mean": statistics.fmean(row_mean) if row_mean else 0.0,
        "row_entropy": row_entropy,
        "row_top1_share": row_top1_share,
        "row_best_second_gap": row_gap,
        "col_max_mean": col_max_mean,
        "col_max_std": col_max_std,
        "col_entropy": col_entropy,
        "col_best_second_gap": col_gap,
        "effective_weapons": effective_weapons,
        "coverage": coverage,
        "v_total": total_v,
        "v_mean": v_mean,
        "v_max": max(vf),
        "v_min": min(vf),
        "v_cv": v_cv,
        "v_gini": _gini(vf),
        "v_top1_share": top1_share,
        "v_top10_share": top10_share,
        "value_entropy": value_entropy,
        "high_value_ratio": high_value_ratio,
        "high_value_mean_p": high_value_mean_p,
        "low_value_mean_p": low_value_mean_p,
        "high_low_p_ratio": _safe_div(high_value_mean_p, low_value_mean_p, 0.0),
        "weighted_colmax": _safe_div(
            sum(vf[j] * col_max[j] for j in range(m)), total_v, 0.0
        ),
        "weighted_top2": _safe_div(weighted_top2, total_v, 0.0),
        "upper_bound_ratio": _safe_div(upper, total_v, 0.0),
        "corr_v_colmax": _pearson(vf, col_max),
        "corr_v_colmean": _pearson(vf, [col_sum[j] / n for j in range(m)]),
    }

    # 与名义基线的相对差异。
    features["delta_n_over_m"] = _safe_div(
        features["n_over_m"] - baseline["n_over_m"], baseline["n_over_m"], 0.0
    )
    for key in ("p_mean", "p_zero_ratio", "v_mean", "v_cv", "high_value_ratio"):
        ref = baseline[key]
        features[f"delta_{key}"] = _safe_div(features[key] - ref, abs(ref), 0.0)

    return {k: round(float(x), 6) for k, x in features.items()}


def classify_regime(
    features: dict[str, float],
    baseline_profile: dict[str, float] | None = None,
) -> str:
    """简单态势分类；只用于规则提示，不作为硬约束。"""
    baseline = dict(DEFAULT_BASELINE_PROFILE)
    if baseline_profile:
        baseline.update({k: float(x) for k, x in baseline_profile.items() if k in baseline})

    n_over_m = features.get("n_over_m", baseline["n_over_m"])
    p_rel = features.get("delta_p_mean", 0.0)
    vcv_rel = features.get("delta_v_cv", 0.0)
    hv_delta = features.get("delta_high_value_ratio", 0.0)

    # 40 武器/30 目标等“武器变少、目标变多”的形态。
    if n_over_m < 0.8 * baseline["n_over_m"] or features.get("delta_n_over_m", 0.0) < -0.15:
        return "attrition_surge"
    # 只用尺度无关的价值分布特征；绝对 v_mean 不参与分类。
    if hv_delta > 0.08:
        return "manned_mix"
    if p_rel < -0.04 and (vcv_rel > 0.10 or hv_delta > 0.05):
        return "performance_mutation"
    if p_rel < -0.04:
        return "jamming"
    return "nominal"


def feature_fingerprint(features: dict[str, float]) -> str:
    """用于检索缓存：取关键特征的四舍五入值。"""
    keys = (
        "n_over_m", "p_mean", "p_zero_ratio", "v_mean", "v_cv",
        "high_value_ratio", "high_low_p_ratio",
    )
    return "|".join(f"{k}={features.get(k, 0.0):.4f}" for k in keys)
