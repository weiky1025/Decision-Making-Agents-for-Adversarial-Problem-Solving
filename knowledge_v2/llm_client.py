#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可选 LLM 客户端（官方内置 qwen3.8-27b 网关）。

- 自动读取 api_key/base_url/model、API_KEY/BASE_URL/MODEL、
  LLM_API_KEY/LLM_BASE_URL/LLM_MODEL 三套命名；
- 也支持平台挂载的 JSON/YAML/key-value 配置文件；
- 不写死模型名/地址/key；
- 标准库 urllib，不新增依赖；
- 短超时、简单缓存；失败返回 None，由调用方回退模板抽取。
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_CACHE: dict[str, str] = {}

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MAX_CONFIG_BYTES = 64 * 1024

# 平台可能把配置挂载为文件。显式环境变量优先，其次是常见挂载位置。
_CONFIG_FILE_ENV = ("LLM_CONFIG_FILE", "LLM_CONFIG_PATH")
_DEFAULT_CONFIG_PATHS = (
    Path("/input/llm_config.json"),
    Path("/input/llm_config.yaml"),
    Path("/input/llm_config.yml"),
    Path("/input/config.json"),
    Path("/input/config.yaml"),
    Path("/input/llm/config.json"),
    Path("/app/llm_config.json"),
    Path("/app/llm_config.yaml"),
    Path("/app/config/llm.json"),
    _REPO_ROOT / "llm_config.json",
    _REPO_ROOT / "llm_config.yaml",
    _REPO_ROOT / "config" / "llm.json",
    Path.cwd() / "llm_config.json",
    Path.cwd() / "config" / "llm.json",
)

# 官方文档写的是 api_key/base_url/model（配置字段名）；
# 评测容器/团队脚本历史上还使用 API_KEY/BASE_URL/MODEL 和 LLM_*。
# 环境变量在 Linux 上区分大小写，因此这里显式兼容多套命名。
_ENV_ALIASES: dict[str, tuple[str, ...]] = {
    "api_key": ("api_key", "API_KEY", "LLM_API_KEY"),
    "base_url": ("base_url", "BASE_URL", "LLM_BASE_URL"),
    "model": ("model", "MODEL", "LLM_MODEL"),
}


def _first_env(names: tuple[str, ...]) -> str:
    for name in names:
        value = os.environ.get(name)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _norm_key(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_")


def _extract_config_values(data: dict[str, Any]) -> dict[str, str]:
    """从 JSON/YAML 配置中提取三个字段；支持平铺和 llm: 嵌套。"""
    out: dict[str, str] = {}
    if not isinstance(data, dict):
        return out

    def consume(mapping: dict[str, Any]) -> None:
        for raw_key, raw_value in mapping.items():
            key = _norm_key(raw_key)
            if isinstance(raw_value, dict):
                if key in {"llm", "llm_config", "large_language_model"}:
                    consume(raw_value)
                continue
            if raw_value is None or isinstance(raw_value, (dict, list)):
                continue
            value = str(raw_value).strip().strip("'\"")
            if not value:
                continue
            if key in {"api_key", "apikey", "llm_api_key"}:
                out.setdefault("api_key", value)
            elif key in {"base_url", "baseurl", "llm_base_url"}:
                out.setdefault("base_url", value)
            elif key in {"model", "model_name", "llm_model"}:
                out.setdefault("model", value)

    consume(data)
    return out


def _parse_key_value_text(text: str) -> dict[str, Any]:
    """解析 .env / 简单 YAML 的 key:value 或 KEY=VALUE。"""
    out: dict[str, Any] = {}
    nested: dict[str, Any] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        if "=" in line and (":" not in line or line.index("=") < line.index(":")):
            key, value = line.split("=", 1)
        elif ":" in line:
            key, value = line.split(":", 1)
        else:
            continue
        key = key.strip().strip("'\"")
        value = value.strip().strip("'\"")
        if not key:
            continue
        target = nested if (indent > 0 and nested is not None) else out
        if value:
            target[key] = value
        elif _norm_key(key) in {"llm", "llm_config", "large_language_model"}:
            nested = {}
            out[key] = nested
    return out


def _read_config_file(path: Path) -> dict[str, str]:
    try:
        path = path.expanduser()
        if not path.is_file() or path.stat().st_size > _MAX_CONFIG_BYTES:
            return {}
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".json" or text.lstrip().startswith("{"):
            data = json.loads(text)
        else:
            data = _parse_key_value_text(text)
        return _extract_config_values(data)
    except (OSError, ValueError, TypeError):
        return {}


def _config_file_candidates() -> list[Path]:
    paths: list[Path] = []
    for key in _CONFIG_FILE_ENV:
        value = os.environ.get(key)
        if value and str(value).strip():
            paths.append(Path(str(value).strip()))
    paths.extend(_DEFAULT_CONFIG_PATHS)
    seen: set[str] = set()
    out: list[Path] = []
    for path in paths:
        try:
            key = str(path.expanduser().resolve())
        except OSError:
            continue
        if key not in seen:
            seen.add(key)
            out.append(path)
    return out


def _load_config_file() -> dict[str, str]:
    """按显式路径 → 常见挂载路径顺序读取，字段合并，不打印内容。"""
    merged: dict[str, str] = {}
    for path in _config_file_candidates():
        values = _read_config_file(path)
        for key, value in values.items():
            merged.setdefault(key, value)
        if all(k in merged for k in ("api_key", "base_url", "model")):
            break
    return merged


def resolve_config() -> dict[str, str] | None:
    """自动识别平台/本地注入的 LLM 配置。

    优先级：环境变量（官方小写 > 团队大写 > LLM_*）> 挂载配置文件。
    配置文件支持 JSON、简单 YAML 和 .env 风格；只返回非空且三项齐全的配置；
    不打印 key。
    """
    file_cfg = _load_config_file()
    api_key = _first_env(_ENV_ALIASES["api_key"]) or file_cfg.get("api_key", "")
    base_url = (_first_env(_ENV_ALIASES["base_url"]) or file_cfg.get("base_url", "")).rstrip("/")
    model = _first_env(_ENV_ALIASES["model"]) or file_cfg.get("model", "")
    if not (api_key and base_url and model):
        return None
    return {"api_key": api_key, "base_url": base_url, "model": model}


def _config() -> tuple[str, str, str] | None:
    cfg = resolve_config()
    if cfg is None:
        return None
    return cfg["base_url"], cfg["api_key"], cfg["model"]


def available() -> bool:
    return resolve_config() is not None


def chat(
    messages: list[dict[str, str]],
    timeout: float = 5.0,
    max_tokens: int = 512,
    temperature: float = 0.0,
) -> str | None:
    cfg = _config()
    if cfg is None:
        return None
    base, key, model = cfg
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        # 千问系网关：关闭思维链，首 token 延迟从 30s+ 降到几秒
        # （与 agent/llm.py chat_raw 同一做法；官方壳 LLM_ENABLE_THINKING 口径）
        "enable_thinking": False,
    }
    cache_key = hashlib.sha1(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        message = data["choices"][0]["message"]
        text = message.get("content")
        # 部分 OpenAI 兼容推理模型把内容放在 reasoning_content；
        # 若 content 为空则用它兜底，后续仍由 JSON 解析器校验。
        if not text:
            text = message.get("reasoning_content") or message.get("reasoning")
        if isinstance(text, str):
            _CACHE[cache_key] = text
            return text
    except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError):
        return None
    return None
