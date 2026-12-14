#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三层记忆中的两层：短期记忆（本轮决策史）+ 经验池（跨用例最近 L 次）。


    🟪 短期记忆 Memory         —— 一个用例内，滚动窗口，用完即弃
    🟧 经验池 Experience Pool  —— 跨用例、滑动窗口 L=20
    🟨 知识库 Knowledge Base   —— 永久规则资产（沿用 knowledge_v2，不在此文件）

经验池条目（状态→动作→收益 三元组）：
    {
        "state":   {"gap": float, "V": float},          # observe 采样
        "action":  {"type": "keep|disable|reopt", ...},  # 反思器动作（switch 已于 E2 删除）
        "outcome": {"delta_E": float, "accepted": bool},         # 收益
        "case":    "scene1_0_50_20.json",
    }
"""
from __future__ import annotations

from collections import deque
from typing import Any

# 窗口大小取值依据：窗口过小只看眼前，过大被历史噪声淹没，
# 相关研究表明中间档位（20）在多数任务上表现最好。
DEFAULT_POOL_SIZE = 20


class Memory:
    """短期记忆：本用例内的决策史。只存最近 MAXLEN 条（默认 8 条足够）。"""

    def __init__(self, maxlen: int = 8) -> None:
        self._buf: deque[dict[str, Any]] = deque(maxlen=maxlen)

    def add(self, item: dict[str, Any]) -> None:
        self._buf.append(dict(item))

    def recent(self, k: int = 5) -> list[dict[str, Any]]:
        return list(self._buf)[-k:]

    def __len__(self) -> int:
        return len(self._buf)

    def clear(self) -> None:
        self._buf.clear()

    def to_prompt_lines(self) -> list[str]:
        """把本轮决策史拼成 prompt 用的短文本行。"""
        lines = []
        for i, item in enumerate(self._buf, 1):
            act = item.get("action") or {}
            out = item.get("outcome") or {}
            lines.append(
                f"第{i}轮 动作={act.get('type','?')} "
                f"ΔE={out.get('delta_E',0):+.4f} "
                f"{'有效' if out.get('accepted') else '无效'}"
            )
        return lines


class ExperiencePool:
    """经验池：跨用例的「状态→动作→收益」三元组，FIFO 滑动窗口。"""

    def __init__(self, maxlen: int = DEFAULT_POOL_SIZE) -> None:
        self._buf: deque[dict[str, Any]] = deque(maxlen=maxlen)

    def add(self, item: dict[str, Any]) -> None:
        """FIFO：满了淘汰最旧。"""
        self._buf.append(dict(item))

    def recent(self, k: int | None = None) -> list[dict[str, Any]]:
        k = k or len(self._buf)
        return list(self._buf)[-k:]

    def __len__(self) -> int:
        return len(self._buf)

    def to_prompt_lines(self, k: int = 10) -> list[str]:
        """拼成 prompt 用的最近 k 条经验（按时间从旧到新）。"""
        lines = []
        for item in self.recent(k):
            st = item.get("state") or {}
            act = item.get("action") or {}
            out = item.get("outcome") or {}
            lines.append(
                f"[{item.get('case','?')[:14]}] gap={st.get('gap','?'):.3f} "
                f"V={st.get('V','?'):.2f} → 动作={act.get('type','?')} "
                f"ΔE={out.get('delta_E',0):+.4f} "
                f"{'有效' if out.get('accepted') else '无效'}"
            )
        return lines

    def success_rate(self, action_type: str | None = None) -> float:
        """某类动作（或全部）的历史有效率——给反思器/闸门做先验。"""
        items = [i for i in self._buf if action_type is None
                 or (i.get("action") or {}).get("type") == action_type]
        if not items:
            return 0.5  # 无信息时中性先验
        return sum(1 for i in items if (i.get("outcome") or {}).get("accepted")) / len(items)

    def summary(self, scale: str | None = None) -> dict:
        """★ 跨用例经验摘要（进任务简报用）：按动作类型聚合"尝试/采纳/平均收益/有效率"。

        动机：原始逐条经验太长，进 prompt 会被稀释；摘要是一行一条的统计先验，
        让模型在第一个决策前就带着"历史上什么动作在什么档位有用"的知识。

        ★ 2026-12-06 按规模分档（scale）：小/大用例的有效动作完全不同——
        实测反例：scene2_2（500×200，gap 0.06）被"收敛档工具无效"的先验误杀，
        只拿 9655.31，而多轮知识管线在该例本可拿到 9658.93。
        机制：经验条目带 state.scale；summary 同时给全局（by_action）与分档（by_scale），
        scale 参数非空时，该档数据不足会自动回退全局并在结果里注明。
        """
        def _agg(items):
            by_type: dict[str, dict] = {}
            for item in items:
                act = item.get("action") or {}
                out = item.get("outcome") or {}
                t = str(act.get("type") or "?")
                if t not in by_type:
                    by_type[t] = {"tries": 0, "accepted": 0, "delta_sum": 0.0,
                                  "gaps": [], "algos": set()}
                rec = by_type[t]
                rec["tries"] += 1
                if out.get("accepted"):
                    rec["accepted"] += 1
                try:
                    rec["delta_sum"] += float(out.get("delta_E") or 0.0)
                except (TypeError, ValueError):
                    pass
                st = item.get("state") or {}
                try:
                    rec["gaps"].append(float(st.get("gap")))
                except (TypeError, ValueError):
                    pass
                if act.get("algorithm"):
                    rec["algos"].add(str(act["algorithm"]))
            rows = []
            for t, rec in sorted(by_type.items(), key=lambda kv: -kv[1]["tries"]):
                n = rec["tries"]
                rows.append({
                    "动作": t,
                    "尝试次数": n,
                    "采纳次数": rec["accepted"],
                    "有效率": round(rec["accepted"] / n, 2),
                    "平均ΔE": round(rec["delta_sum"] / n, 4),
                    "常见gap档": (round(sum(rec["gaps"]) / len(rec["gaps"]), 3)
                                 if rec["gaps"] else None),
                })
            return rows

        by_action = _agg(self._buf)
        by_scale: dict[str, list] = {}
        for sc in ("小", "中", "大", "未知"):
            items = [i for i in self._buf
                     if str((i.get("state") or {}).get("scale") or "未知") == sc]
            if items:
                by_scale[sc] = _agg(items)
        out = {"total": len(self._buf), "by_action": by_action, "by_scale": by_scale}
        if scale is not None:
            rows = by_scale.get(scale)
            if rows:
                out["scale"] = scale
                out["scale_rows"] = rows
                out["fallback"] = False
            else:
                out["scale"] = scale
                out["scale_rows"] = by_action   # 本档无数据 → 全局回退
                out["fallback"] = True
        return out


    def add_with_scale(self, item: dict, P, V) -> None:
        """带规模档位写入（自动在 state.scale 填 n×m 分档）。
        分档口径与实测场景一致：小 ≤2000 格（50×20 档）、中 ≤60000 格（200×300 档）、
        大 >60000 格（500×200=100000 格）。分界依据：solver 的重启档位也是按
        2000 格切的，且官方 10 例的自然分群正是 1–5 小 / 6–10 大。"""
        item = dict(item)
        st = dict(item.get("state") or {})
        st["scale"] = scale_bucket(P, V)
        item["state"] = st
        self.add(item)


def scale_bucket(P, V) -> str:
    """n×m 规模分档：小 ≤2000 / 中 ≤60000 / 大 >60000。"""
    try:
        cells = len(P) * len(V)
    except TypeError:
        return "未知"
    if cells <= 2000:
        return "小"
    if cells <= 60000:
        return "中"
    return "大"


def build_memory_context(memory: Memory, pool: ExperiencePool,
                         pool_k: int = 10) -> str:
    """把短期记忆 + 经验池拼成一段上下文文本，进 reflect 的 prompt。"""
    parts: list[str] = []
    mem_lines = memory.to_prompt_lines()
    if mem_lines:
        parts.append("【本轮决策史】\n" + "\n".join(mem_lines))
    pool_lines = pool.to_prompt_lines(k=pool_k)
    if pool_lines:
        parts.append("【经验池·最近 N 次状态-动作-收益】\n" + "\n".join(pool_lines))
    return "\n\n".join(parts)
