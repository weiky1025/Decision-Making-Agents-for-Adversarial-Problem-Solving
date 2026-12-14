"""开发器 devtool —— 框架图⑤：开发期 LLM 离线设计方法（运行时零调用）。

范式来源：Nature Machine Intelligence 2026
《Large language models discover complementary heuristics for combinatorial optimization》。

四个模块（对应框架图 OFFLINE 子框）：
    contract.py   —— 问题契约（I/O/T）：只描述"问题定义"，不含任何算法推理；
    generator.py  —— 离线生成器：千问读契约，生成候选启发式算子（可反复生成）；
    gate.py       —— 验收闸门：候选必须在官方用例上实测通过（格式合规 + 不劣于基线）；
    registry.py   —— 算子库：通过的算子入库，运行时按名加载（纯 Python、零 LLM 调用）。

目录结构：
    devtool/
        contract.py / generator.py / gate.py / registry.py
        ops/            # 验收通过的算子（每个一个 .py，暴露 apply 函数）
        candidates/     # 生成器产出的候选（未验收，不入库）
        registry.json   # 算子库元数据（名字/描述/验收记录）
"""
