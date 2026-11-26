# H20 上游复现：从源码阅读走到执行证据

2026-10-23 在 H20 运行了固定版本 DeepGEMM 的 4 组 GEMM 输入与 FlashAttention-3 的 8 组 Attention 输入，均通过独立参考与 memcheck。构建、环境、二进制摘要和每轮计时见[原始报告](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23/README.md)，逐条命令见[独立环境](../environments/upstream-h20/README.md)。B 系列本轮跳过；没有运行整个上游测试矩阵。

## DeepGEMM：先区分精度和分派

commit 为 `057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7`，构建包 `2.8.1+057ca59`。NT 接口计算 `[M,K] @ [N,K].T`。本次覆盖：

- FP8 e4m3fn，A 每行每 128 个 K 元素一个 scale，B 每 128×128 块一个 scale；scale 为 FP32，输出 BF16。
- BF16 输入/输出的默认接口路径，以及 `use_deterministic_algorithms(True)` 选择的原生 SM90 路径。
- PyTorch BF16 原始输入对照，及 FP32 解量化输入对照；TF32 与 BF16 reduced-precision reduction 关闭。

量化、scale 布局变换、JIT 编译均在计时之前。FP8 参考先对实际量化值和 scale 解量化，再转 FP64 相乘；另记录相对原始 BF16 输入的量化误差。本次该误差约为 3.64%..3.67% relative L2，不能把 FP8 与原始 BF16 的差异当作 kernel 算错。

BF16 输出对照 FP64 结果转 BF16，逐元素 `atol=.125,rtol=.01`，同时要求 relative L2 小于 .003；实际各组最大 relative L2 均小于 .00074。FP32 解量化对照使用 `5e-4,1e-4`。数值检查在计时前进行，各路径使用对应精度的参考，不用一个宽松的 FP8 量化容差同时放过所有路径。

这个版本的 [BF16 API](https://github.com/deepseek-ai/DeepGEMM/blob/057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7/csrc/apis/gemm.hpp#L518) 优先走可用的 cuBLASLt；启用上游确定性选项后才进入原生 SM90 kernel。原始记录分别保留两者，避免把库的默认分派误认成自有 kernel。

H20 CUDA Graph 设备时间中位数，µs；每图 32 调用、每轮重放 10 次、7 轮：

| M,N,K | DeepGEMM FP8 | BF16 默认 | BF16 原生 SM90 | PyTorch BF16 | PyTorch FP32 解量化 |
| --- | --- | --- | --- | --- | --- |
| 128,128,128 | 1.840 | 2.236 | 2.032 | 2.243 | 4.160 |
| 129,256,256 | 2.107 | 2.491 | 2.487 | 2.492 | 7.543 |
| 512,512,512 | 3.243 | 4.513 | 4.403 | 4.513 | 19.617 |
| 32,64,2048 | 4.201 | 4.756 | 4.788 | 4.760 | 7.547 |

BF16 原生路径没有在所有输入上超过 cuBLASLt。FP8 列与 BF16/FP32 列计算精度、量化误差和输出 dtype 不完全相同，表格展示各自成本，不据此宣称同精度加速倍数。量化和 scale 变换的端到端代价也未计入。

## H20 上确实生成了 TMA / WGMMA

开启 `DG_JIT_DEBUG=1`，日志记录 sm_90a 编译命令、加载的 cache entry、寄存器与 spill。进程退出后，对完整 JIT cache 的 PTX 进行检查并记录 PTX/CUBIN SHA256，见 [deepgemm-instructions.json](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23/deepgemm-instructions.json)。

512³ FP8 对应 `sm90_fp8_gemm_1d2d.74d162753bc65dd687afea9bd9205b42`，含 12 个 TMA load、1 个 TMA store、16 个 `wgmma.mma_async` 及 42 个 mbarrier 静态指令位置。原生 BF16 的对应 entry 含 16/1/32/28 个位置。它们是编译后代码的静态计数，受展开和分支影响，不是一次调用的动态执行次数。

正确性与 memcheck 说明这些上游路径已在 H20 实际执行；指令检查把[源码中的 full/empty 等待与缩放](architecture-walkthrough.md)连接到生成代码。本次验证上游流水线，没有把首批教学 `cp.async` 或 WMMA 称作 TMA/WGMMA，也没有单独测量各指令的延迟。

## FlashAttention-3：同样保留更慢的输入

commit 为 `94e22c906678e5483fa0e9e24d8e787bc2c0ed4c`，构建 `hopper/` 得到 `flash_attn_3 3.0.0`。本次编译范围仅为 SM90、D=Dv=64、FP16/BF16 前向与 split-KV。它不是 FlashAttention-2、CuTe DSL 或 SM100 路径的实机验证。

Q/K/V 物理布局为 `[B,L,H,D]`；传给 PyTorch SDPA 时使用同一数据的 `[B,H,L,D]` transpose view，布局转换在计时前，SDPA 内部所需的设备工作仍计时。causal 为右下对齐，矩形输入给 SDPA 显式 bool mask；独立参考使用 FP64 全分数矩阵。FP16 `atol=rtol=.002`，BF16 `.02`，实际最大 relative L2 分别小于 .00030 和 .00271。没有 dropout，不测试 backward。

FP16 中位数，µs；B=1、D=64：

| Hq/Hkv，Lq/Lk | Flash3 单分片 | Flash3 16 分片 | PyTorch SDPA |
| --- | --- | --- | --- |
| 4/4，64/64，无 causal | 9.329 | 未测 | 7.371 |
| 4/2，129/131，causal | 12.143 | 未测 | 19.824 |
| 8/2，1/1024，causal | 36.488 | 11.310 | 8.879 |
| 4/4，256/256，causal | 12.225 | 未测 | 10.020 |

BF16 全部样本见 [flash3.json](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23/flash3.json)。单查询 Decode 的 16 分片确实提高并行度，但仍慢于本环境 SDPA。这里只测固定输入、默认 pack-GQA 和指定分片，未进行上游全量调优，不外推为 FlashAttention 的统一排名。

SOLAR 与 KDA/KDA-Pilot 本轮仍作为性能建模与验证流程的源码阅读材料；没有把其 B200 设备结果改标为 H20。多 GPU、稀疏/MoE、所有布局/精度/模板组合不属于这次代表性路径验收。
