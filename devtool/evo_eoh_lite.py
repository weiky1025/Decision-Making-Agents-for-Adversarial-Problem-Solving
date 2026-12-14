#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""EoH-lite：轻量化进化搜索（2026-12-08，v7）

为什么要有它（vs llm4ad 平台原装 EoH）：
  1. 平台 EoH 初始化就要 pop_size 个可行样本 × 30s/样本 ≈ 2 分钟，且对
     "score=0 的合法算子"按可行性过滤 → 沙箱/低预算环境跑不动；
  2. 本项目的算子定位变了：算子不是"比 ls 更强"，而是【执行器】——
     与 ls 组合（ls→op→ls）才产生价值（knowledge_lite 的同类效应）。
     平台 EoH 的适应度接口是单函数评估，装不下"组合评估"的语义；
  3. 需要跨进程分片（沙箱 45s 窗口）→ 自带 JSON 检查点，比平台的
     population/pop_*.json + resume_eoh 简单可控。

轻量化清单：
  - 种群 = top-k 存档（k=3），不做配对/生存操作；
  - 每步一次 LLM 调用（explore 或 exploit 交替），评估 = 逐用例
    (ls→apply→ls) 相对纯 ls 的增量均值（严格 >0 才算可行）；
  - 提示短（≤ 900 字符 + 历史最优代码截断 1200 字符），单样本 ≤ 15s；
  - --time-budget 硬保护；--samples 每进程样本数；进度存 _ckpt.json 可续跑；
  - 有油水用例逐条附在 exploit 提示里（结构诊断驱动变异，
    对应 The Little Scientist 的"逐实例结构化诊断"）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "knowledge_v2"))

CKPT = REPO / "devtool" / "_eoh_lite_ckpt.json"
OUT_DIR = REPO / "devtool" / "candidates"

_BRIEF = """你是 WTA 精修算子设计者。问题：给定 P(n×m 命中概率)、V(m 目标价值)、
assigned(长度 n, 0-based 目标下标, 每件武器打一个目标)，输出改进后的解（不得变差）。
目标函数：Σ_j V[j]·(1-Π_{i:assigned[i]=j}(1-P[i][j]))。

你的算子会这样被使用（重要）：**ls 求解 → 你的 apply → ls 再精修**，
所以你不必比 ls 强——你的价值是提供 ls 的 move/swap 邻居【够不到】的
结构改动（如：成批重分布冗余武器、针对覆盖缺口重排、2-opt 级交换对）。
要求：纯标准库；确定性；不修改输入；500×200 上 <1s；代码 ≤50 行。
只输出一个 python 代码块（函数名 apply）。"""

_EXPLORE_HINTS = [
    "设计一个【destroy-repair】算子：拆除贡献最低的一批武器（用 prod 增量计算），再贪婪重建。",
    "设计一个【覆盖缺口】算子：找未覆盖/低覆盖的高价值目标，从饱和目标上搬武器过来。",
    "设计一个【2-opt 交换对】算子：找两对(武器,目标)，同时互换目标，两两 swap 看不到的改进。",
]


def _ckpt_load() -> dict:
    if CKPT.exists():
        return json.loads(CKPT.read_text(encoding="utf-8"))
    return {"done": 0, "archive": [], "history": []}


def _ckpt_save(s: dict) -> None:
    CKPT.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ 评估器
def _load_pool(pool_dir: Path) -> list[tuple[list, list, str]]:
    cases = []
    for f in sorted(pool_dir.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        P, V = d.get("P"), d.get("v") or d.get("V")
        if P and V:
            cases.append((P, V, f.stem))
    return cases


def _evaluate(apply_fn, cases) -> tuple[float, list]:
    """适应度 = 逐用例 (ls → apply → ls) 相对纯 ls 的平均增量。
    返回 (均值, 逐用例明细)。任一用例不合法 → (None, 明细)。"""
    from solver.solver import SolveParams, solve
    from eval.score import expected_damage
    details, deltas = [], []
    for P, V, name in cases:
        try:
            p = SolveParams()
            p.extra_restarts = 10 if len(P) * len(V) <= 2000 else 1
            p.extras = {"algorithm": "ls", "time_budget_s": 2.0}
            base = solve(P, V, p)                       # 1-based
            e0 = expected_damage(base, P, V)
            c0 = apply_fn(P, V, [int(x) - 1 for x in base])   # 0-based 合约
            if not isinstance(c0, (list, tuple)) or len(c0) != len(P):
                return None, [{"case": name, "error": "长度不合法"}]
            if any(not isinstance(j, int) or j < 0 or j >= len(V) for j in c0):
                return None, [{"case": name, "error": "下标非法"}]
            # solve() 从贪心起步、不接受外部初解，因此"apply 之后再过 ls"在当前
            # 求解器接口下无法直接实现；评估口径与 gate.py 一致：
            # 以真实 ls 初解为输入，评估 apply 输出的真实增量。
            e_apply = expected_damage([int(j) + 1 for j in c0], P, V)
            deltas.append(e_apply - e0)
            details.append({"case": name, "base": round(e0, 2),
                            "after_apply": round(e_apply, 2),
                            "delta": round(e_apply - e0, 4)})
        except Exception as e:  # noqa: BLE001
            return None, [{"case": name, "error": str(e)[:80]}]
    if not deltas:
        return None, details
    return sum(deltas) / len(deltas), details


def _short_diagnostics(details: list) -> str:
    """每用例一行：名字 + 增量（exploit 提示用）。"""
    lines = []
    for d in details[:4]:
        if "delta" in d:
            lines.append(f"- {d['case']}: Δ={'%+.3f' % d['delta']}")
    return "\n".join(lines)


# ------------------------------------------------------------------ LLM
def _llm(prompt: str) -> str | None:
    from agent import llm as project_llm
    messages = [{"role": "user", "content": prompt}]
    for _ in range(3):                       # 网关抖动重试
        try:
            resp = project_llm._chat_raw(messages, timeout_s=40)   # ★ 关思维链
            text = (resp or {}).get("content")
            if text:
                return text
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.5)
    return None


def _extract_code(text: str) -> str | None:
    if not text:
        return None
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if "def apply" not in code:
        return None
    return code.strip()


def _load_apply(code: str):
    ns: dict = {}
    exec(compile(code, "<candidate>", "exec"), ns)  # noqa: S102 沙箱内受控
    return ns.get("apply")


# ------------------------------------------------------------------ 主流程
def main() -> int:
    ap = argparse.ArgumentParser(description="EoH-lite：执行器型算子进化（分片）")
    ap.add_argument("--pool", default=str(REPO / "exp" / "train_pool"))
    ap.add_argument("--samples", type=int, default=4, help="本进程的 LLM 采样数")
    ap.add_argument("--time-budget", type=float, default=38.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fake", action="store_true", help="假 LLM：用现成 op1 验证管线")
    args = ap.parse_args()

    cases = _load_pool(Path(args.pool))
    if not cases:
        print(f"[错误] 训练池为空：{args.pool}（先运行训练池构建脚本）")
        return 2
    print(f"[EoH-lite] 训练池 {len(cases)} 例（执行器语义：ls→apply→评估）")

    t_start = time.time()
    state = _ckpt_load()
    rng = random.Random(args.seed + state["done"])
    OUT_DIR.mkdir(exist_ok=True)

    for _ in range(args.samples):
        if time.time() - t_start > args.time_budget - 12:
            print("[EoH-lite] 时间预算将尽，本进程结束（进度已存）")
            break
        state["done"] += 1
        # exploit/explore 交替
        use_exploit = bool(state["archive"]) and state["done"] % 2 == 0
        if use_exploit:
            best = state["archive"][0]
            prompt = (_BRIEF + "\n\n【exploit】改进这个已有算子（当前最优："
                      f"适应度 {best['score']:+.4f}）：\n```python\n{best['code'][:1200]}\n```\n"
                      f"它在各训练用例上的增量：\n{best.get('diag', '')}\n"
                      "针对增量为负或为零的用例做定向修改；只输出代码块。")
        else:
            hint = _EXPLORE_HINTS[rng.randrange(len(_EXPLORE_HINTS))]
            prompt = _BRIEF + f"\n\n【explore】{hint}\n只输出代码块。"

        if args.fake:
            code = (REPO / "devtool" / "ops" / "op1.py").read_text(encoding="utf-8")
        else:
            text = _llm(prompt)
            code = _extract_code(text or "")
        if not code:
            state["history"].append({"i": state["done"], "score": None, "note": "生成失败"})
            print(f"  [样本 {state['done']}] 生成失败/无代码")
            _ckpt_save(state)
            continue
        try:
            fn = _load_apply(code)
            if fn is None:
                raise ValueError("无 apply")
            score, details = _evaluate(fn, cases)
        except Exception as e:  # noqa: BLE001
            score, details = None, [{"error": str(e)[:80]}]
        if score is not None and score > 1e-9:
            item = {"i": state["done"], "score": round(score, 5), "code": code,
                    "diag": _short_diagnostics(details)}
            state["archive"].append(item)
            state["archive"] = sorted(state["archive"], key=lambda x: -x["score"])[:3]
            name = f"ehh_{state['done']:03d}"
            (OUT_DIR / f"{name}.py").write_text(code, encoding="utf-8")
            print(f"  [样本 {state['done']}] ★ 可行 适应度={score:+.4f} → {name}.py")
        else:
            shown = 'None' if score is None else f"{score:+.4f}"
            print(f"  [样本 {state['done']}] 未过（score={shown}）")
        state["history"].append({"i": state["done"], "score": score})
        _ckpt_save(state)

    # 结束：把最优写盘 + 打印存档
    if state["archive"]:
        best = state["archive"][0]
        (OUT_DIR / "ehh_best.py").write_text(best["code"], encoding="utf-8")
        print(f"\n[EoH-lite] 当前最优 适应度={best['score']:+.4f} → devtool/candidates/ehh_best.py")
        print("[EoH-lite] 各用例增量：\n" + (best.get("diag") or ""))
    else:
        print("\n[EoH-lite] 存档为空——尚未找到正适应度算子")
    print(f"[EoH-lite] 累计采样 {state['done']}，本进程 {time.time()-t_start:.0f}s")
    print("续跑：python -I devtool/evo_eoh_lite.py --samples 4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
