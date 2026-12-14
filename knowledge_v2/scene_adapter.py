#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""场景输入适配器：T/W/P/V、P/V、P/v 统一成内部 SceneInput。

约定：
- 内部 target/weapon 下标 0-based；
- 对外 results 仍由 bridge 转 1-based；
- T/W/meta 只保留，不参与在线数值求解；在线仍只读 P/v。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SceneInput:
    P: list[list[float]]
    v: list[float]
    targets: Any = field(default_factory=list)
    weapons: Any = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    scene_id: str = ""


def _first(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def normalize_scene(data: dict[str, Any], scene_id: str = "") -> SceneInput:
    """把不同字段风格的场景 JSON 统一成 SceneInput。"""
    if not isinstance(data, dict):
        raise ValueError("场景必须是 dict")
    P = _first(data, "P", "p", "damage_prob")
    v = _first(data, "v", "V", "value")
    if P is None or v is None:
        raise ValueError("场景缺少 P/v（或 P/V）")

    P = [[float(x) for x in row] for row in P]
    v = [float(x) for x in v]
    targets = _first(data, "T", "targets") or []
    weapons = _first(data, "W", "weapons") or []
    meta = _first(data, "meta", "metadata") or {}
    if not isinstance(meta, dict):
        meta = {"raw": meta}

    scene = SceneInput(
        P=P,
        v=v,
        targets=targets,
        weapons=weapons,
        meta=dict(meta),
        scene_id=str(scene_id or data.get("scene_id", "")),
    )
    validate_scene(scene)
    return scene


def validate_scene(scene: SceneInput) -> None:
    if not scene.P or not scene.v:
        raise ValueError("P/v 不能为空")
    m = len(scene.v)
    if any(len(row) != m for row in scene.P):
        raise ValueError("P 的列数必须等于 len(v)")
    if scene.weapons and len(scene.weapons) != len(scene.P):
        raise ValueError("W 数量必须等于 P 的行数")
    if scene.targets and len(scene.targets) != m:
        raise ValueError("T 数量必须等于 len(v)")
    for row in scene.P:
        for p in row:
            if not (0.0 <= p <= 1.0):
                raise ValueError(f"P 元素越界: {p}")
    if any(x < 0.0 for x in scene.v):
        raise ValueError("v 不能为负数")


def load_scene(path: str | Path) -> SceneInput:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return normalize_scene(data, scene_id=path.name)


def to_pv(data: dict[str, Any]) -> tuple[list[list[float]], list[float]]:
    scene = normalize_scene(data)
    return scene.P, scene.v


def to_1based_results(results: list[int]) -> list[int]:
    """内部 0-based assignment → 官方 1-based results。"""
    return [int(j) + 1 for j in results]
