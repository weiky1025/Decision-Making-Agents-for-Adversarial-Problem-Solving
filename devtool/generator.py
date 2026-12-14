"""离线生成器（⑤）：千问读契约，按【差异化思路】批量生成候选算子。

2026-12 修订（方向一）：生成时喂入差异化的"思路提示"（IDEA_LIBRARY），
避免同一契约重复生成同质算子（旧版三次都生成了"单武器 move"）。
每条 idea 是一个启发式"邻域类型"，与现有求解器（贪心+move/swap+多起点）互补：

    ideas = [
        "成对交换型：把两件武器各自的目标整体对调（不限于单件挪动），只接受严格改进",
        "破坏重建型：把当前解里'覆盖最弱的高价值目标'卸载若干武器，再按贪心重新补位，只接受改进",
        "价值重平衡型：检测'低价值目标堆了过多武器'的失衡，把冗余武器挪去高价值未饱和目标",
        "目标聚类型：按 P 矩阵把目标分成若干簇，先决定每簇的武器配额，再在簇内分配",
        "熵感知型：用 V 分布/覆盖熵判断场景类型，对均匀价值场景加强多目标覆盖、对集中价值场景集中火力",
        "单武器 move 型：现有 op1/op2/op3 那种单件挪动（作为保底对照，一般跳过）",
    ]

用法（本地运行，需要能连千问网关的 .env）：
    python -m devtool.generator 6            # 生成 6 个候选（逐个用不同 idea）
    python -m devtool.generator 3 --only-idea swap,rebuild
"""
from __future__ import annotations

import json
import os
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import llm
from devtool.contract import CONTRACT

CAND_DIR = Path(__file__).resolve().parent / "candidates"

# ★ 差异化思路库（论文 §4.2 Helper Designer 的"先规划再实现"落地版）
IDEA_LIBRARY = [
    "成对交换型：把两件武器各自的目标整体对调（不限于单件挪动），只接受严格改进",
    "破坏重建型：把当前解里'覆盖最弱的高价值目标'卸载若干武器，再按贪心重新补位，只接受改进",
    "价值重平衡型：检测'低价值目标堆了过多武器'的失衡，把冗余武器挪去高价值未饱和目标",
    "目标聚类型：按 P 矩阵把目标分成若干簇，先决定每簇的武器配额，再在簇内分配",
    "熵感知型：用 V 分布/覆盖熵判断场景类型，对均匀价值场景加强多目标覆盖、对集中价值场景集中火力",
]


def _extract_code(text: str) -> str | None:
    """从模型回复中抽取 python 代码：优先取围栏块，无围栏则看全文是否像代码。"""
    if not text:
        return None
    m = re.search(r"```python\s*(.*?)```", text, re.S)
    if m:
        return m.group(1)
    m = re.search(r"```\s*(.*?)```", text, re.S)
    if m:
        return m.group(1)
    t = text.strip()
    if "def apply" in t:                     # 无围栏但全文就是代码：剥掉残留围栏行
        lines = [l for l in t.splitlines() if not l.strip().startswith("```")]
        return "\n".join(lines)
    return None


def generate(n: int = 1, idea: str = "", idea_index: int | None = None) -> list[dict]:
    """生成 n 个候选算子；不指定 idea 时按 IDEA_LIBRARY 轮换（保证多样性）。"""
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        if idea:
            use_idea = idea
        elif idea_index is not None:
            use_idea = IDEA_LIBRARY[idea_index % len(IDEA_LIBRARY)]
        else:
            use_idea = IDEA_LIBRARY[i % len(IDEA_LIBRARY)]
        # 直接构造请求：关思维链、低温度，压首 token 延迟
        resp = llm._chat_raw([
            {"role": "system", "content": "你是组合优化启发式算子设计者。严格按契约输出，只输出 python 代码块，代码尽量简短。"},
            {"role": "user", "content": CONTRACT + f"\n\n额外思路提示（供参考，请实现这一类邻域）：{use_idea}"},
        ], timeout_s=float(os.environ.get("LLM_TIMEOUT_S", "35")))
        code = _extract_code(resp.get("content") or "")
        rec = {"id": uuid.uuid4().hex[:8], "file": None, "code": code,
               "error": resp.get("error"), "idea": use_idea}
        if code:
            p = CAND_DIR / f"cand_{rec['id']}.py"
            p.write_text(code, encoding="utf-8")
            rec["file"] = str(p)
        out.append(rec)
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    idea = sys.argv[2] if len(sys.argv) > 2 else ""
    for r in generate(n, idea):
        if r["code"]:
            print(f"[生成] {r['id']} → {r['file']}（{len(r['code'])} 字符）idea={r['idea']}")
        else:
            print(f"[失败] {r['id']}: {r['error'] or '非 python 代码块'}  idea={r['idea']}")
