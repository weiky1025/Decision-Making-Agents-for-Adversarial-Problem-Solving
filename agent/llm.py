"""LLM 接入（v9：智能体的唯一大脑通道；Session 连接复用）

三个必填项来自环境变量或平台挂载的配置文件（本地可用 .env）：
    api_key / base_url / model（官方小写字段优先）
    兼容 API_KEY / BASE_URL / MODEL 和 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
    配置文件：$LLM_CONFIG_FILE、/input/llm_config.json、/input/config.json 等
另可选 TEMPERATURE / MAX_TOKENS / LLM_TIMEOUT_S。

两条通道：
    chat / chat_ex     —— 纯文本对话（知识库离线抽取等沿用）
    chat_tools         —— ★ v6 自主 Agent 专用：OpenAI tools/tool_calls 协议，
                          返回完整 assistant message（含 tool_calls）与 finish_reason。

约定：任何 LLM 调用必须有超时与降级。失败时返回结构化错误（error 非 None），
由调用方（autonomous）决定降级路径——绝不允许一次 API 抖动吃掉整个用例。
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

import requests

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from knowledge_v2.llm_client import resolve_config  # noqa: E402

TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "120"))

# ★ v9 连接复用：进程级 requests.Session 复用 TCP/TLS 连接（keep-alive），
#   避免每次调用重建握手（实测单次 0.2~0.5s；每例多次 LLM 调用累计可观）。
#   requests.Session 默认对同一 host 复用底层连接池；线程本地场景也安全（本 Agent 主循环单线程）。
_SESSION = requests.Session()
_HTTP_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8)
_SESSION.mount("https://", _HTTP_ADAPTER)
_SESSION.mount("http://", _HTTP_ADAPTER)


def _post_chat(url: str, body: dict, api_key: str, timeout_s: float) -> dict:
    """统一 POST 到 /chat/completions：优先复用 Session；失败回退 urllib（网关/代理兼容兜底）。"""
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    try:
        resp = _SESSION.post(url, data=payload, headers=headers, timeout=timeout_s)
        resp.raise_for_status()
        return resp.json()
    except Exception as e_session:  # noqa: BLE001  某些网关/代理对 keep-alive 不友好 → urllib 兜底
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            raise e_session  # 两个都失败 → 抛 Session 的原始异常（保留错误信息）


def _load_dotenv() -> None:
    """自动加载仓库根目录的 .env（本地开发用）。

    规则：只填充"环境中尚未存在"的键（setdefault），
    因此评测容器注入的环境变量优先级永远高于本地 .env。
    注意 .env 必须用 LF 换行；Windows 记事本保存的 CRLF 会把值带进 '\\r'。
    """
    p = Path(__file__).resolve().parents[1] / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()


def chat_ex(messages: list[dict], timeout_s: float = TIMEOUT_S) -> dict:
    """完整版调用：返回 {"content", "reasoning", "error"}。

    - content:   模型正式回复（用于解析参数 JSON）
    - reasoning: 思维链（千问系模型会返回 reasoning_content），只进日志/知识库
    - error:     失败原因；成功时为 None
    """
    cfg = resolve_config()
    if cfg is None:
        return {
            "content": None,
            "reasoning": None,
            "error": "缺少 LLM 配置（api_key/base_url/model 或 API_KEY/BASE_URL/MODEL 或 LLM_*）",
        }
    api_key, base_url, model = cfg["api_key"], cfg["base_url"], cfg["model"]

    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": float(os.environ.get("TEMPERATURE", "0.2")),
        "max_tokens": int(os.environ.get("MAX_TOKENS", "2048")),
    }
    try:
        data = _post_chat(url, body, api_key, timeout_s)
        msg = data["choices"][0]["message"]
        return {"content": msg.get("content"),
                "reasoning": msg.get("reasoning_content"),
                "error": None}
    except Exception as e:  # noqa: BLE001  超时/限流/宕机一律降级
        return {"content": None, "reasoning": None, "error": repr(e)}


def chat(messages: list[dict], timeout_s: float = TIMEOUT_S) -> str | None:
    """兼容旧接口：只返回 content，失败返回 None。"""
    return chat_ex(messages, timeout_s=timeout_s)["content"]

def _chat_raw(messages: list[dict], timeout_s: float = TIMEOUT_S,
              max_tokens: int | None = None) -> dict:
    """原始调用：允许关闭思维链（千问系 enable_thinking=false 大幅降低首 token 延迟）。

    max_tokens：调用方指定输出上限；None 时读 env MAX_TOKENS（默认 600）。
    初判只需一行 JSON，传小值（如 200）可显著缩短生成耗时（实测 2.2s→1.2s）。
    """
    cfg = resolve_config()
    if cfg is None:
        return {
            "content": None,
            "reasoning": None,
            "error": "缺少 LLM 配置（api_key/base_url/model 或 API_KEY/BASE_URL/MODEL 或 LLM_*）",
        }
    api_key, base_url, model = cfg["api_key"], cfg["base_url"], cfg["model"]
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": messages,
        "temperature": float(os.environ.get("TEMPERATURE", "0.2")),
        "max_tokens": int(max_tokens) if max_tokens is not None else int(os.environ.get("MAX_TOKENS", "600")),
        "enable_thinking": False,
    }
    try:
        data = _post_chat(url, body, api_key, timeout_s)
        msg = data["choices"][0]["message"]
        return {"content": msg.get("content"), "reasoning": msg.get("reasoning_content"), "error": None}
    except Exception as e:  # noqa: BLE001
        return {"content": None, "reasoning": None, "error": repr(e)}


def chat_tools(messages: list[dict], tools: list[dict],
               timeout_s: float = 60.0,
               temperature: float | None = None,
               max_tokens: int = 600) -> dict:
    """★ v6 自主 Agent 的 LLM 通道：OpenAI tools/tool_calls 协议。

    返回 {"message": {...}, "finish_reason": str, "error": None} 或
        {"message": None, "finish_reason": None, "error": "..."}。

    - message 原样返回（含 content / tool_calls / reasoning_content），
      由调用方回灌 messages —— 不在这里做任何裁剪。
    - temperature 默认取环境 TEMPERATURE（缺省 0.0：自主探索仍要可复现）。
    - 千问系模型必须 enable_thinking=false，否则思维链让每次请求 30s+（v2 已踩坑）。
    - 任何异常都收敛为 error 字符串，绝不抛出——降级判断属于调用方。
    """
    cfg = resolve_config()
    if cfg is None:
        return {"message": None, "finish_reason": None,
                "error": "缺少 LLM 配置（api_key/base_url/model 或 LLM_* 环境变量）"}
    api_key, base_url, model = cfg["api_key"], cfg["base_url"], cfg["model"]
    if temperature is None:
        temperature = float(os.environ.get("TEMPERATURE", "0.0"))
    body = {"model": model, "messages": messages, "tools": tools,
            "tool_choice": "auto", "temperature": temperature,
            "max_tokens": int(max_tokens), "enable_thinking": False}
    url = base_url.rstrip("/") + "/chat/completions"
    try:
        data = _post_chat(url, body, api_key, timeout_s)
        choice = data["choices"][0]
        return {"message": choice.get("message") or {},
                "finish_reason": choice.get("finish_reason"),
                "error": None}
    except Exception as e:  # noqa: BLE001  超时/限流/宕机一律降级
        return {"message": None, "finish_reason": None, "error": repr(e)[:200]}
