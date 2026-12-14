"""任务 3 与仓库 agent/solver 的 1-based 接口适配。

仓库约定（见 README / solver/solver.py）：
- 对外 ``results`` 长度 = 武器数 n，元素为目标编号 1..m；
- 知识模块内部沿用 0-based 下标（与官方提交壳一致）。

``run_pipeline`` 内部返回 0-based 分配；本文件把它包装成对外 1-based 接口，
供 ``agent/main.py`` 或后续集成直接调用。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# 知识模块内部使用扁平导入（from reflection import ...）；无论以包还是脚本方式
# 导入 bridge，都先把 knowledge_v2/ 放进 sys.path。
_KNOWLEDGE_DIR = Path(__file__).resolve().parent
if str(_KNOWLEDGE_DIR) not in sys.path:
    sys.path.insert(0, str(_KNOWLEDGE_DIR))

try:  # 作为包导入：from knowledge.bridge import ...
    from .rethink import run_pipeline
except ImportError:  # 作为脚本/扁平模块导入：knowledge/ 在 sys.path 上
    from rethink import run_pipeline


def run_pipeline_1based(
    P: list[list[float]],
    v: list[float],
    file_name: str,
    kb: Any,
    baseline_E: float,
    baseline_assignment: list[int],
    time_budget: float = 1.5,
    seed: int = 20261116,
    real_reflection: dict[str, Any] | None = None,
    reflection_mode: str = "auto",
    graph_mode: str = "off",
    retrieval_mode: str = "predicate",
    advice: dict[str, Any] | None = None,
    use_llm_lite: bool = False,
    algorithm: str = "ls",
    scope_context: dict[str, Any] | None = None,
    validation_cases: list[Any] | None = None,
    use_router: bool = False,
    policy: dict[str, Any] | None = None,
) -> tuple[float, list[int], dict[str, Any]]:
    """调用知识管线，输入/输出均使用 1-based 目标编号。

    ``baseline_assignment`` 必须是长度 n、元素在 1..m 的列表；
    返回值 ``results`` 同样是 1-based，可直接写入官方 ``{"results": ...}``。
    """
    n, m = len(P), len(v)
    if len(baseline_assignment) != n:
        raise ValueError(
            f"baseline_assignment 长度 {len(baseline_assignment)} != 武器数 {n}"
        )
    for j in baseline_assignment:
        if not (1 <= int(j) <= m):
            raise ValueError(f"baseline_assignment 目标编号越界（应为 1..{m}）")

    assignment_0based = [int(j) - 1 for j in baseline_assignment]
    E, best_0based, trace = run_pipeline(
        P,
        v,
        file_name,
        kb,
        baseline_E,
        assignment_0based,
        time_budget=time_budget,
        seed=seed,
        real_reflection=real_reflection,
        reflection_mode=reflection_mode,
        graph_mode=graph_mode,
        retrieval_mode=retrieval_mode,
        advice=advice,
        use_llm_lite=use_llm_lite,
        algorithm=algorithm,
        scope_context=scope_context,
        validation_cases=validation_cases,
        use_router=use_router,
        policy=policy,
    )
    results_1based = [int(j) + 1 for j in best_0based]
    return float(E), results_1based, trace
