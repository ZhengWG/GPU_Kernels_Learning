# 理论课程 v1：范围与完成检查

本仓库约定的理论范围是：从 Python 入门到能解释 H20/Hopper 与 SM100 相关 GEMM、Attention 实现的主要数据流、优化取舍和验证方法。**这一范围的章节、图解、练习答案与 CPU 演示已补齐。** 它不等于完成 GPU 实验，也不表示穷尽所有算子、指令变体和上游模板分支。

## 按顺序检查学习结果

每行入口都包含解释或对应练习；“CPU 检查”只证明该教学模型覆盖的数学、索引或协议性质。

| 阶段 | 阅读入口 | 能独立完成什么 | 检查依据 |
| --- | --- | --- | --- |
| Python 到算子 | [先修知识](prerequisites/README.md) | 解释类型、指针、shape、stride、浮点误差 | 各篇自测与答案 |
| 第一个算子 | [向量相加](../lessons/01-cuda-basics/vector-add.md) | 画出线程覆盖、尾部与启动依赖 | check_launch_and_schedule.py |
| 硬件与软件 | [执行](hardware/execution.md)、[存储](hardware/memory.md)、[软件栈](software-stack/README.md) | 分清线程层次、存储位置与编译组件 | 各篇自测 |
| 优化依据 | [资源预算](hardware/resource-budget.md)、[性能估算](methodology/performance-basics.md) | 算空间上界、总任务量和逻辑流量 | check_resource_budget.py；手算答案 |
| 转置与融合 | [经典算子入口](../lessons/02-hardware-and-profiling/README.md) | 分析地址、统计量与中间数组 | check_classic_operators.py |
| 归约、扫描、RoPE | [计算模式](../lessons/02-hardware-and-profiling/operator-patterns.md)及后续章节 | 说明跨线程合并、偏移与成对旋转 | check_patterns.py |
| GEMM 主线 | [GEMM](../lessons/03-gemm/README.md) | 推导分块、精度缩放、split-K 与输出处理 | check_theory.py、check_patterns.py、check_launch_and_schedule.py |
| Attention 前向 | [Attention](../lessons/04-attention/README.md)前四篇 | 手算 m、l、u 与最简梯度 | check_theory.py、check_attention_backward.py |
| 进阶 Attention | [变长与分页](../lessons/04-attention/05-variable-length-and-pages.md)、[合并](../lessons/04-attention/06-split-and-merge.md)、[反向](../lessons/04-attention/07-masked-gqa-backward.md) | 对齐位置、加权合并、累加共享梯度 | check_advanced_attention.py |
| Hopper 机制 | [异步交接](hardware/hopper-pipeline.md) | 区分搬完、算完、可覆盖与可见性 | check_pipeline_protocol.py；阅读题 |
| B 系列机制 | [SM100 矩阵计算](hardware/blackwell-matmul.md) | 解释 TMEM 预算与不同完成条件 | 同上；列预算与答案 |
| 源码与综合 | [逐段阅读](../case_studies/architecture-walkthrough.md)、[案例入口](../case_studies/README.md)、[作业示例](../lessons/05-capstone/worked-example.md) | 将变量和等待对应到理论，写出有边界的结论 | 固定源码链接检查；阅读答案与报告示例 |

## 一条命令检查当前仓库

```bash
python3 tools/check_all.py
```

需要 Python 3.8+ 标准库，不需要 NVIDIA GPU、PyTorch 或浏览器。它运行全部教学检查、固定源码链接结构检查、本地文档与 SVG 图源检查。不要使用 `python -O`，入口会拒绝禁用断言的运行方式。

图形生成另需维护工具；已提交的 SVG 可直接阅读。链接检查不是对所有外部网站在线可用性的保证，CPU 协议模型也不是对 CUDA 内存模型的证明。

## 理论完成后的 GPU 状态

2026-10-22 首批完成 220 个测试，2026-10-23 最终扩展到十组实验共 393 个测试，并完成固定上游的代表性路径复现。已提供设备参数、环境快照、编译资源、正确性/内存/竞争/同步检查和计时。入口见[快速开始](setup/README.md)，最新证据见[收尾报告](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23-completion/README.md)。

| 范围 | 当前 GPU 状态 |
| --- | --- |
| vector add | 完整 C++ 调用、两个 CUDA 版本、PyTorch 对照与主机传输分析已提供 |
| 经典算子 | 连续 FP32 的转置、行求和、Softmax、归一化、短行扫描、RoPE、INT8 和融合；另有 Triton FP32/FP16/BF16、stride 对照 |
| GEMM | 五阶段与 grouped/persistent/split-K 已验证；独立 FP16 TMA/WGMMA 教学实现及固定 DeepGEMM FP8/BF16 原生路径均有实际指令证据 |
| Attention | FP32/FP16 前向；FP32 反向、packed/paged、split-KV；低内存反向另支持 FP32/FP16/BF16、正 stride 布局、GQA、causal 与设备 Philox dropout |
| 上游 | 固定 DeepGEMM 和 FlashAttention-3 代表性 H20 路径已构建/验证/计时；SOLAR、KDA 仍为源码阅读 |
| B 系列 | 本轮跳过实机验证，保留 SM100 理论与源码阅读 |

单个实验的通过不扩展到未测的 dtype、布局或架构，原始报告保留更慢的输入与实现。CUDA Graph 的设备计时和含主机拷贝的程序开销分别说明。

[分片合并交互演示](../kernels/attention/advanced/interactive/index.html)可离线运行，仅展示 CPU 数学。本轮 H20 范围已完成，低内存融合反向、设备 dropout RNG、低精度/非连续布局及独立 TMA/WGMMA 均有代码和实测。各实验的支持尺寸、精度、性能代价单独说明，完成不意味着穷尽全部指令变体。多 GPU 通信、稀疏/MoE 专用算子、完整服务系统与所有硬件变体不在本轮课程范围；后续扩课单独列目标。
