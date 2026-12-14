# 离线算子进化（LLM4AD / LACE Stage Two）

## 这是什么

补 LACE（Nat. Mach. Intell. 2026）三段式的 **Stage Two：进化搜索**。
原项目只有 generator（单次生成 + 人工思路库）→ op1/op2/op3 三者 1.00× 重叠；
本模块把"生成"升级为"进化"：LLM 在真实 P1 适应度上反复改进算子代码。

## 在本机跑

**Python 版本注意**：llm4ad 要求 Python ≤3.13；本机是 3.14 的话 **shard 模式零依赖**，
直接可用（进化循环/LLM 适配/评估器全部自带，只有 `--method eoh/reevo` 才需要平台）。

```bash
cd TameInside_v7

# 方式 A（推荐，零依赖，可中断续跑）：分片进化
python -I devtool/evolve_ops.py --method shard --max-samples 30 --time-budget 600
python -I devtool/evolve_ops.py --method shard --resume --max-samples 30   # 续跑

# 方式 B：LLM4AD 平台内置 EoH（需 Python ≤3.13 + pip install llm4ad）
python3 -I devtool/evolve_ops.py --method eoh --generations 5 --pop 4 --samples 6 --max-samples 40

# 之后走既有链路（任何 Python 版本都可）：
python -I devtool/gate.py          # 候选验收（真实 P1 基线、零增益拒收）
python -I devtool/select.py        # 互补性选择（贪心前向，LACE §5.1）
```

pip 超时的环境可以换国内镜像：`pip install llm4ad -i https://pypi.tuna.tsinghua.edu.cn/simple`。

## 关键纪律

- **训练集只用自造的示例/合成场景**，评测数据不参与进化——防过拟合；
  评测数据只在最终验证时用于衡量泛化。
- 适应度 = 相对**真实 ls 求解器 P1** 的平均增量（与 `devtool/gate.py` 同口径）。
- 算子契约与 `devtool/contract.py` 完全一致（0-based 下标、纯标准库、确定性、
  只收改进、单次 <1s @500×200）。
- 仅从环境变量读取模型网关配置，不引入外部 key。
- `EVOLVE_FAKE=1` 是管线自测钩子（用现成算子当假响应，不耗 LLM）。

## 产出

- `devtool/candidates/evo_*.py` —— 进化出的算子（有待 gate 验收）
- `devtool/evolution_log.json` —— 本次进化的适应度记录
- `devtool/candidates/_checkpoint.json` —— shard 模式进度（可删）
