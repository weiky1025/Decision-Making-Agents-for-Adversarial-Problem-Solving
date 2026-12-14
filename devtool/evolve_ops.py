#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LLM4AD 离线算子进化：补 LACE Stage Two（2026-12-08，v7）

背景（LACE, Nat. Mach. Intell. 2026）：生成→验证→选择三段式。项目已有
    generator.py（生成） / gate.py（验证） / select.py（互补性选择）
但完全依赖单次生成 + 人工思路库（IDEA_LIBRARY），缺进化搜索（Stage Two），
导致 op1/op2/op3 三者 1.00× 重叠。本文件用 LLM4AD 平台的 EoH 把"生成"升级为
"进化"——变异/交叉历史最优候选，以真实 P1 增量作为适应度。

设计要点（与项目既有约束对齐）：
1. **训练集只用 data/sample（seashield 34 例）**，官方 10 例绝不参与进化（防过拟合，
   遵循 CLAUDE.md"不用官方隐藏数据调参"的纪律）；
2. 适应度 = 相对真实求解器 P1 的平均增量（与 gate.py 同口径），不劣于基线是硬约束；
3. LLM 用项目自己的 .env 网关（阿里 MaaS），不引入外部 key；
4. 产出：devtool/candidates/evo_*.py + devtool/evolution_log.json；
   之后仍走 gate.py 验收 → registry 入库 → select.py 互补性选择，与现有链路无缝衔接。

用法：
    cd TameInside_v7
    python3 -I devtool/evolve_ops.py --generations 5 --pop 4 --samples 6
    python3 -I devtool/gate.py          # 验收 candidates/ 下的新算子
    python3 -I devtool/select.py        # 互补性选择
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "knowledge_v2"))

from devtool.contract import CONTRACT  # noqa: E402

# --- llm4ad 仅 --method eoh/reevo 需要；shard 模式零依赖（见 _llm4ad_base）。
try:
    import llm4ad  # noqa: F401
except ModuleNotFoundError:
    import site
    for _sp in (site.getusersitepackages(),):
        if _sp and _sp not in sys.path and Path(_sp).exists():
            sys.path.append(_sp)
    try:
        import llm4ad  # noqa: F401
    except ModuleNotFoundError:
        llm4ad = None   # shard 模式不受影响；eoh/reevo 会在入口处报错提示

CAND_DIR = Path(__file__).resolve().parent / "candidates"
LOG_PATH = Path(__file__).resolve().parent / "evolution_log.json"


# ------------------------------------------------------------------ llm4ad 兼容层
def _llm4ad_base():
    """优先用 llm4ad 平台基类；未安装时回退到本地最小基类。

    shard 模式只需要「一个能 draw_sample 的 LLM」和「一个能 evaluate_program 的评估器」，
    与平台内部种群机制无关——所以 llm4ad 缺失不影响 shard 进化。
    """
    try:
        from llm4ad.base import LLM as _PlatformLLM, Evaluation as _PlatformEvaluation
        return _PlatformLLM, _PlatformEvaluation
    except ModuleNotFoundError:
        class _MiniLLM:
            def __init__(self, do_auto_trim=True, debug_mode=False):
                self.do_auto_trim = do_auto_trim
                self.debug_mode = debug_mode

            def draw_sample(self, prompt, *args, **kwargs):  # 由子类覆盖
                raise NotImplementedError

            def close(self):
                pass

        class _MiniEvaluation:
            def __init__(self, template_program="", task_description="",
                         timeout_seconds=30, safe_evaluate=True, **kwargs):
                self.template_program = template_program
                self.task_description = task_description
                self.timeout_seconds = timeout_seconds

        return _MiniLLM, _MiniEvaluation


# ------------------------------------------------------------------ 网关 LLM 适配
def _make_llm_adapter():
    """把项目的 agent/llm.py 包装成 LLM4AD 的 LLM 接口（draw_sample(prompt)->str）。"""
    LLM4AD_LLM, _ = _llm4ad_base()
    from agent import llm as project_llm

    class ProjectGatewayLLM(LLM4AD_LLM):
        """用项目 .env 网关（OpenAI 兼容）实现 LLM4AD 的 LLM 抽象。"""

        def __init__(self, temperature: float = 0.7, max_tokens: int = 1200):
            # EoH 需要多样性 → 比在线反思更高的温度
            super().__init__(do_auto_trim=True)
            self.temperature = temperature
            self.max_tokens = max_tokens

        def draw_sample(self, prompt, *args, **kwargs):
            # EoH 的 prompt 是完整字符串（含 system/任务描述/历史个体）
            messages = [{"role": "user", "content": str(prompt)}]
            last_err = None
            for attempt in range(3):          # 网关偶发 SSL EOF → 重试
                try:
                    # ★ 必须走 _chat_raw：chat_ex 不带 enable_thinking=False，
                    #  千问会开思维链 → 每次 30s+ 甚至超时（2026-12-08 实测根因）
                    resp = project_llm._chat_raw(
                        messages,
                        timeout_s=float(os.environ.get("LLM_TIMEOUT_S", "120")))
                    text = (resp or {}).get("content")
                    if text:
                        return text
                    last_err = "empty response"
                except Exception as e:  # noqa: BLE001
                    last_err = repr(e)[:120]
                time.sleep(2.0)
            return f"# LLM 调用失败: {last_err}"

    return ProjectGatewayLLM(
        temperature=float(os.environ.get("EVOLVE_TEMPERATURE", "0.7")),
        max_tokens=int(os.environ.get("EVOLVE_MAX_TOKENS", "1200")))


# ------------------------------------------------------------------ WTA 验收器
def _load_training_cases(n: int):
    """训练用例：只从 data/sample 取（小规模优先，进化评估快；不含官方 10 例）。"""
    src = REPO_ROOT / "data" / "sample"
    files = sorted(src.glob("*.json"))
    small = [f for f in files if "small" in f.name]
    large = [f for f in files if "large" in f.name]
    picked = (small + large)[:max(1, n)]
    cases = []
    for f in picked:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            P = d.get("P") or d.get("p")
            V = d.get("V") or d.get("v")
            if P and V:
                cases.append(([[float(x) for x in row] for row in P],
                              [float(x) for x in V], f.name))
        except (json.JSONDecodeError, ValueError, KeyError):
            continue
    return cases


def _make_evaluator(cases, timeout_s: float = 20.0):
    """LLM4AD Evaluation 子类：适应度 = 相对真实 P1 的平均增量（越大越好）。"""
    _, Evaluation = _llm4ad_base()
    from agent.main import solve_baseline
    from eval.score import expected_damage

    class WTARefineEvaluation(Evaluation):
        """把【互补精修算子】作为待进化函数。

        与项目的契约一致：apply(P, V, assigned)->list[int]，
        输入/输出均为 **0-based** 目标下标（与 devtool.ops 同口径；
        评测服与 solver 的 1-based 由 main.apply_ops 在边界处转换）。
        """

        def __init__(self):
            template = (
                "import math\n\n"
                "def apply(P: list[list[float]], V: list[float], assigned: list[int]) -> list[int]:\n"
                '    """改进当前分配解（0-based 目标下标）。只接受改进的移动。"""\n'
                "    n, m = len(assigned), len(V)\n"
                "    # 1) 用 prod[j]=Π(1-P[i][j]) 建增量结构\n"
                "    prod = [1.0] * m\n"
                "    for i in range(n):\n"
                "        prod[assigned[i]] *= (1.0 - P[i][assigned[i]])\n"
                "    best = list(assigned)\n"
                "    # 2) 在此设计你的互补精修算子……\n"
                "    return best\n"
            )
            super().__init__(
                template_program=template,
                task_description=CONTRACT,
                timeout_seconds=timeout_s,
                safe_evaluate=False,     # 本机沙箱，避免进程创建限制；靠超时兜底
            )

        def evaluate_program(self, program_str, callable_func):
            if callable_func is None:
                return None
            deltas = []
            for P, V, _name in cases:
                try:
                    base = solve_baseline(P, V, time.time() + 8.0, algo="ls")  # 1-based
                    e_before = expected_damage(base, P, V)
                    cand0 = callable_func(P, V, [int(x) - 1 for x in base])  # 0-based 入
                    if not isinstance(cand0, (list, tuple)) or len(cand0) != len(P):
                        return None
                    cand = [int(x) + 1 for x in cand0]                        # 1-based 出
                    if any(not (1 <= j <= len(V)) for j in cand):
                        return None
                    e_after = expected_damage(cand, P, V)
                    if e_after < e_before - 1e-9:
                        return None            # 变差 → 直接判不合法（契约第 4 条）
                    deltas.append(e_after - e_before)
                except Exception:  # noqa: BLE001
                    return None
            return sum(deltas) / len(deltas) if deltas else None

    return WTARefineEvaluation()


# ------------------------------------------------------------------ 主流程
def _run_sharded(args):
    """分片执行：单次进程只跑少量采样，进度写 checkpoint，下次 --resume 续跑。
    用于沙箱/CI 这类单命令有超时限制的环境；本机也可以直接不限时跑完整进化。"""
    ck = CAND_DIR / "_checkpoint.json"
    CAND_DIR.mkdir(exist_ok=True)
    state = {"done_samples": 0, "results": []}
    if args.resume and ck.exists():
        state = json.loads(ck.read_text(encoding="utf-8"))
        print(f"[续跑] 已完成 {state['done_samples']} 个采样")

    if os.environ.get("EVOLVE_FAKE") == "1":
        # 测试钩子：返回现成算子代码，验证"采样→评估→写出"全链路（不耗 LLM）
        class _FakeLLM:
            _n = 0
            def draw_sample(self, prompt, *a, **k):
                self._n += 1
                code = (REPO_ROOT / "devtool" / "ops" / "op1.py").read_text(encoding="utf-8")
                return "```python\n" + code + "\n```"
        llm = _FakeLLM()
        print("[测试] EVOLVE_FAKE=1：使用假 LLM，仅验证管线")
    else:
        llm = _make_llm_adapter()
    evaluation = _make_evaluator(_load_training_cases(args.samples))

    # 手动采样循环：简单、可控、可续跑（不用 EoH 的内部种群，先验证管线）
    from devtool.contract import CONTRACT
    base_prompt = (CONTRACT + "\n\n请设计一个与既有局部搜索【互补】的精修算子，"
                   "重点照顾高价值目标的覆盖缺口。")
    t_start = time.time()
    while state["done_samples"] < args.max_samples:
        remaining = args.time_budget - (time.time() - t_start)
        if remaining < 10:
            print(f"[分片] 本次时间用尽（已完成 {state['done_samples']} 个）")
            break
        i = state["done_samples"]
        # 进化提示：附上历史最优的分数与代码（简单 best-of-population 变异）
        hist = ""
        if state["results"]:
            best = max(state["results"], key=lambda r: r["score"])
            hist = (f"\n\n【历史最优】适应度 {best['score']:+.4f}，其代码：\n"
                    f"```python\n{best.get('code','')[:2500]}\n```\n"
                    "请在其基础上做一次改进（或提出不同思路）。")
        prompt = base_prompt + hist
        text = llm.draw_sample(prompt)
        # 解析代码块
        code = None
        if "```python" in text:
            code = text.split("```python", 1)[1].split("```", 1)[0]
        elif "```" in text:
            code = text.split("```", 1)[1].split("```", 1)[0]
        score = None
        if code and "def apply" in code:
            try:
                ns = {}
                exec(code, ns)
                score = evaluation.evaluate_program(code, ns.get("apply"))
            except Exception:  # noqa: BLE001
                score = None
        state["done_samples"] += 1
        if score is not None and score > 0:
            state["results"].append({"i": i, "score": float(score), "code": code})
            print(f"  [样本 {i}] 有效算子 适应度={score:+.4f}")
        else:
            print(f"  [样本 {i}] 无效/无增益")
        ck.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")

    # 写出有效候选
    good = sorted(state["results"], key=lambda r: -r["score"])[:5]
    written = []
    for k, r in enumerate(good):
        name = f"evo_{args.method}_{k:02d}"
        (CAND_DIR / f"{name}.py").write_text(r["code"], encoding="utf-8")
        written.append({"name": name, "score": round(r["score"], 4)})
        print(f"  [写出] {name}.py 适应度={r['score']:+.4f}")
    LOG_PATH.write_text(json.dumps({"method": args.method, "written": written,
                                    "done_samples": state["done_samples"]},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 累计采样 {state['done_samples']}，有效算子 {len(good)} 个")
    print("下一步：python3 -I devtool/gate.py 验收 → python3 -I devtool/select.py 互补选择")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="LLM4AD EoH 离线进化 WTA 精修算子")
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--pop", type=int, default=4, help="种群大小")
    ap.add_argument("--samples", type=int, default=6, help="训练用例数（data/sample）")
    ap.add_argument("--max-samples", type=int, default=40, help="LLM 采样总预算")
    ap.add_argument("--method", choices=["eoh", "reevo", "shard"], default="shard",
                    help="eoh/reevo=平台内置进化（本机长跑）；shard=分片手动采样（受限环境用）")
    ap.add_argument("--resume", action="store_true", help="shard 模式：续跑上次进度")
    ap.add_argument("--time-budget", type=float, default=35.0,
                    help="shard 模式单次运行的时间上限（秒）")
    args = ap.parse_args()

    if args.method == "shard":
        return _run_sharded(args)
    cases = _load_training_cases(args.samples)
    if not cases:
        print("[错误] data/sample 下无可用训练用例"); return 2
    print(f"[进化] 训练用例 {len(cases)} 个（data/sample，官方 10 例不参与）")

    llm = _make_llm_adapter()
    evaluation = _make_evaluator(cases)

    if llm4ad is None:
        print("[错误] --method eoh/reevo 需要 llm4ad 平台：pip install llm4ad（Python ≤3.13）。")
        print("       当前环境下请改用：--method shard（零依赖，可续跑）")
        return 3
    if args.method == "reevo":
        from llm4ad.method.reevo import ReEvo
        method = ReEvo(llm=llm, evaluation=evaluation, max_sample_nums=args.max_samples,
                       pop_size=max(4, args.pop), debug_mode=False)
    else:
        from llm4ad.method.eoh import EoH
        method = EoH(llm=llm, evaluation=evaluation,
                     max_generations=args.generations, pop_size=max(3, args.pop),
                     max_sample_nums=args.max_samples, debug_mode=False)

    t0 = time.time()
    method.run()
    print(f"[进化] 完成，耗时 {time.time()-t0:.0f}s")

    # ---- 收集种群，按分数排序，写出候选文件
    CAND_DIR.mkdir(exist_ok=True)
    pop = []
    for attr in ("_population", "population"):
        p = getattr(method, attr, None)
        if p is not None:
            pop = list(p) if isinstance(p, (list, tuple)) else list(getattr(p, "_population", []))
            break
    scored = []
    for f in pop:
        score = getattr(f, "score", None)
        if score is None or score == float("-inf"):
            continue
        try:
            code = f.to_code_without_docstring() if hasattr(f, "to_code_without_docstring") else str(f)
        except Exception:  # noqa: BLE001
            code = str(f)
        scored.append((float(score), code))
    scored.sort(key=lambda x: -x[0])

    log = {"method": args.method, "cases": [c[2] for c in cases],
           "generations": args.generations, "pop": args.pop,
           "results": [], "written": []}
    for i, (score, code) in enumerate(scored[:5]):
        if "def apply" not in code:
            continue
        name = f"evo_{args.method}_{i:02d}"
        (CAND_DIR / f"{name}.py").write_text(code, encoding="utf-8")
        log["results"].append({"name": name, "score": round(score, 4)})
        log["written"].append(str(CAND_DIR / f"{name}.py"))
        print(f"  [写出] {name}.py  适应度={score:+.4f}")
    LOG_PATH.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[写盘] {LOG_PATH}")
    print("\n下一步：python3 -I devtool/gate.py 验收 → python3 -I devtool/select.py 互补选择")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
