"""算子库（⑤）：验收通过的算子在此登记。运行时按名加载——纯 Python、零 LLM 调用。"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

DEVTOOL_DIR = Path(__file__).resolve().parent
OPS_DIR = DEVTOOL_DIR / "ops"
META_PATH = DEVTOOL_DIR / "registry.json"

_FUNCS: dict[str, object] = {}


def admit(candidate_file: Path, name: str, record: dict) -> dict:
    """把验收通过的候选算子入库。返回注册表条目。"""
    OPS_DIR.mkdir(exist_ok=True)
    dest = OPS_DIR / f"{name}.py"
    dest.write_text(candidate_file.read_text(encoding="utf-8"), encoding="utf-8")
    meta = {"name": name, "description": record.get("description", ""),
            "admitted": record.get("admitted", ""), "gate": record}
    meta_paths = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    meta_paths[name] = meta
    META_PATH.write_text(json.dumps(meta_paths, ensure_ascii=False, indent=2), encoding="utf-8")
    _FUNCS.pop(name, None)  # 清缓存，下次按名重新加载
    return meta


def load(name: str):
    """按名加载算子（缓存）。不存在则抛 KeyError——调用方自行降级。"""
    if name in _FUNCS:
        return _FUNCS[name]
    p = OPS_DIR / f"{name}.py"
    if not p.exists():
        raise KeyError(f"算子 {name} 不在算子库")
    spec = importlib.util.spec_from_file_location(f"op_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "apply") or not callable(getattr(mod, "apply")):
        raise KeyError(f"算子 {name} 缺少 apply(...) 入口（契约不符）")
    _FUNCS[name] = mod.apply
    return mod.apply


def list_ops() -> dict:
    return json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}


if __name__ == "__main__":
    ops = list_ops()
    print(f"算子库 {len(ops)} 个:", ", ".join(ops) if ops else "（空）")
