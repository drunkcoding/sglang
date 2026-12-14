# SM120 roofline 实验集（8×RTX PRO 5000，DeepSeek-V4.1-Flash / Qwen4-35B-A3B）

2026-12-14 在 22.173.168.142 上做的一组单机微基准，产物、原始数据、报告和 InferRSI 记录都在这里。不依赖 sglang 代码，可独立重放。

## 环境

- 主机：8×NVIDIA RTX PRO 5000 72GB（SM120，110 SM，96 MB L2），PCIe Gen5 x16，无 NVLink，P2P 可用；GPU0-3 在 NUMA 节点 0，GPU4-7 在节点 1。
- 软件：venv，torch 2.15.0+cu132，flashinfer-python 0.7.7（PyPI），JIT 用 `CUDA_HOME=/usr/local/cuda-13.2`；第二轮起另装 sglang 1.0.0 python 包（不带 sgl-kernel）。
- 所有 GPU 工作都通过 MySQL 作业层认领，每卡一个实验，8 卡并行，另做单卡独占对照。
- 权重都是固定种子的假权重；数值核对只对 torch 参考做语义检查，不涉及模型质量。

## 目录

| 路径 | 内容 |
|---|---|
| `kit/` | 远端运行套件：`bench/roofbench/*.py` 是各阶段的测量代码，`ctl.sh` 是受控执行入口 |
| `data_sweep/results/` | 原始结果 JSON（sweep、calib、sdiag、fcheck、ep4/ep8、eps4/eps8、rdiag*、qwmoe*、numa、eng*） |
| `data_sweep/logs/` | 远端各阶段日志 |
| `out/report.html` | 汇总报告（结论 + 标定 + roofline + 回顾 + EP + NUMA + 后端对比） |
| `out/*.csv`、`out/summary.json` | 表格化结果 |
| `analyze.py`、`ep_section.py` | 由 `data_sweep/` 重新生成报告：`python3 analyze.py data_sweep out` |
| `inferrsi/` | InferRSI 手工 campaign `roofline-moe-142-sm120`：candidate、round 决策、profile、optimization-log v1–v6 |
| `inferrsi_record*.py` | 生成 InferRSI 记录的脚本（可重放） |

第三方库源码转储（FlashInfer / sglang 的 .py 拷贝）没有放进来；需要的函数在报告和代码注释里标了出处。

## 实验一览（报告章节对应）

1. **标定与单 expert / grouped GEMM 的 roofline**（T = token/expert，1..2048）。实测 HBM 读 1187 GB/s，稠密 GEMM 峰值 bf16 228 / fp8 505 TFLOP/s。bf16 grouped GEMM 在 T≤64 达到带宽 roofline 的 92–103%，拐点 T≈100–200，大 T 侧 55–70%；fused MoE 大 T 侧 41–48%。
2. **PCIe IPC 与 NCCL**（EP4/TP4、EP8/TP8 的隔离集合操作）。IPC all-reduce 只在约 1 MB 以下更快（EP8 小消息 0.30–0.45 倍），大消息慢 1.2–2.2 倍；pip 包里没有 all-to-all 的 IPC 内核。双缓冲 ping-pong 相对串行只省 0–25%。
3. **回顾**：fused MoE 的 fp8 数值可信（第一轮对不上是测试数据在 e4m3 上饱和）；`cute_dsl_sm12x_moe_gemm_fp8` 给靠后的 expert 返回错行且 padding 无效；MXFP4 grouped 在 SM120 上算不对；原生 FP4 一臂没有内核实测，只有推算下界。
4. **Qwen4-35B-A3B 单层 MoE 后端对比**（Triton 基线 / FlashInfer CUTLASS / Triton autotune，TP2/TP4）。FlashInfer 只在 num_tokens 1–2 更快，而且把 fc1 的后一半当 gate，与 sglang 的权重顺序相反；Triton autotune 在 num_tokens≥512 快 15–23%，对 decode 没收益。
5. **主机内存 NUMA**：大块拷贝在 8 卡并发时跨 NUMA 慢 26–29%；换成真实 engram 查找（随机 264 B 行 gather）后 NUMA 没有影响，replication 无收益。
6. **原生格式**：DeepSeek-V4.1-Flash 的路由 expert 权重是 FP4 + 每 32 个权重一个 E8M0 scale，不是 config.json 写的 fp8。

## 没有做的事

- 整机吞吐对比（需要带权重的 sglang server 和 sgl-kernel）。
- `cute_dsl_sm12x_moe_gemm_fp8` 错行的根因定位。
- shared 布局 engram 主机表的页落点复核（per_rank 分片已复核）。

## InferRSI

campaign 在 `inferrsi/`：8 轮、20 个 candidate。第 4 轮按时延采纳了 FlashInfer CUTLASS，第 5 轮因 fc1 布局不符回滚，第 6 轮采纳 Triton autotune；第 7 轮按大块拷贝采纳 replication，第 8 轮用真实 engram 模式得到 no_gain。日志里保留了这几次纠正的完整过程。
