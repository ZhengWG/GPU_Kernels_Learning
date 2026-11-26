# 学习路线

状态：理论课程 v1、十组 H20 GPU 实验共 393 个测试及固定上游代表性路径已验证，详见[完成清单](theory-completion.md)与[快速开始](setup/README.md)。B 系列实机验证本轮跳过。

先读 [背景知识入口](prerequisites/README.md)：C++、张量布局、算子数学、浮点数、线程执行、存储、同步、性能判断与编译流程。来源见 [资料导航](references.md)。

| 阶段 | 先学什么 | 有 GPU 后的完成标准 |
| --- | --- | --- |
| 00 必要背景 | Python 循环到 C++；指针、索引、张量形状和浮点误差 | 用 Python 写参考结果，解释元素在内存中的位置 |
| 01 CUDA 入门 | 线程分工、分配内存、拷贝、启动、同步与错误检查 | 完成向量相加并验证边界输入 |
| 02 硬件与测量 | 存储位置、连续读写、线程协作、计时 | 用转置与归约实验解释数据访问的影响 |
| 03 GEMM | 分块、复用、Tensor Core、搬运与计算重叠 | 逐版验证，解释收益与退化 |
| 04 Attention | 先学 Softmax，再学逐块更新和融合 | 完成前向计算，说明误差和中间存储变化 |
| 05 综合实践 | 真实输入、成熟实现、性能分析与版本记录 | 提交完整且可复现的优化报告 |

## 当前无 GPU 路线

1. 完成背景章节的图解与自测。
2. 阅读 [经典算子计算方式](../lessons/02-hardware-and-profiling/operator-patterns.md)，区分归约、前缀和、归一化和融合。
3. 阅读 [GEMM 理论](../lessons/03-gemm/README.md)，画出数据复用和缓冲区使用顺序。
4. 阅读 [Attention 理论](../lessons/04-attention/README.md)，手算逐块 Softmax 与加权输出。
5. 运行 `python3 tools/check_theory.py`，在 CPU 上验证公式与边界。
6. 阅读线程布局、低精度、RoPE、GQA 与反向章节，运行 `python3 tools/check_patterns.py` 和 `python3 tools/check_attention_backward.py`。
7. 按 [固定版本案例](../case_studies/README.md) 跟踪源码，完成 [无 GPU 综合作业](../lessons/05-capstone/README.md)。
8. 完成 [资源预算](hardware/resource-budget.md) 与 [经典算子逐步推导](../lessons/02-hardware-and-profiling/README.md)，运行两份配套 CPU 检查。
9. 阅读进阶 Attention 的变长/分页、跨块合并、掩码与 GQA 反向。
10. 完成 Hopper/SM100 机制和架构源码阅读题，对照综合作业示例，运行 `python3 tools/check_all.py`。
11. 进入[已验证的 H20 实验](setup/README.md)，对照各版代码、独立参考、原始计时和分析工具记录；其他设备重新核对环境后运行。

CPU 检查不能发现 CUDA 读写冲突，也不验证吞吐量；理论完成与 GPU 验证分别记录。

H20 为实际验证主线。本轮跳过 B 系列实机验证，保留相关理论与源码阅读；其设备结果另行安排。

返回 [项目首页](../README.md)。

## 理论范围与下一阶段

理论范围与 CPU 检查见[完成清单](theory-completion.md)。本轮 H20 实验已补齐 GEMM 调度、Attention 反向/分页/split-KV、Triton 精度与 stride 对照、固定上游 Hopper 路径、离线交互演示，以及低内存融合反向、设备 Philox 随机数、低精度/非连续布局和独立 TMA/WGMMA。最新原始记录见[收尾报告](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23-completion/README.md)，已验证范围按每个实验独立声明。
