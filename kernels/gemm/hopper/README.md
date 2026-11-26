# 独立教学版 TMA / WGMMA GEMM

本节在 H20 直接执行 TMA 搬运与 WGMMA 矩阵计算，不依赖 CUTLASS、DeepGEMM 或其头文件。**TMA 版比同步搬运版快，代表性大输入仍慢于 PyTorch 库。** 原始结果见[计时数据](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23-completion/hopper.json)，指令证据见[inspection.json](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23-completion/instructions/inspection.json)。

## 一次只改变搬运方式

两个版本都计算 `C=A@B.T`，A `[M,K]`、B `[N,K]` 为连续 FP16，C 为 FP32。每 CTA 128 线程，即四个 warp，组成一个 warpgroup；它计算 64×8 的输出块，每次沿 K 前进 16 个元素：

```text
sync_wgmma：128 线程加载 A/B → shared → 代理可见性 fence → WGMMA → 等算完
tma_wgmma ：1 线程发出 4 次 TMA → mbarrier 等搬完 → WGMMA → 等算完
两者：CTA barrier 确认所有读者完成 → 才能覆盖同一 shared 缓冲
```

这里保留单缓冲和显式等待，便于区分“数据已搬完”与“矩阵计算已读完”。没有宣称实现多级预取、warp specialization 或搬运与计算重叠。下一步优化必须同时保留每个阶段的所有权和可见性约束。

## shared 布局不是简单的 64×16 行主序

WGMMA 使用 `m64n8k16.f32.f16.f16`，A/B 均为 K-major、不转置、无 swizzle。共享内存物理布局是 `[K/8, M或N, K%8]`：

| 项目 | A 块 | B 块 |
| --- | --- | --- |
| 逻辑形状 | 64×16 | 8×16 |
| 物理下标，单位 half | `(k/8)×512+m×8+k%8` | `(k/8)×64+n×8+k%8` |
| descriptor leading byte offset | 1024 | 128 |
| descriptor stride byte offset | 128 | 128 |
| TMA 每次 box，最快维在前 | `[8,64]` | `[8,8]` |

每个 K=16 步长分成两个 K=8 box，所以 A、B 各两次 TMA，共 2304 字节。同步版显式写入相同布局，确保对比只改变搬运路径。描述符字段按字节右移四位编码，shared 缓冲按 128 字节对齐。

每线程持有四个 FP32 输出。令 `warp=t/32`、`lane=t%32`，前两个元素对应 `(warp×16+lane/4, (lane%4)×2)` 及相邻列；后两个元素的行号再加 8。非对称坐标测试防止“随机数看似接近”掩盖片段映射错误。

## 谁负责等待

TMA tensor map 在 host 使用 CUDA Driver API 编码，作为 `const __grid_constant__` kernel 参数传入。全局输入是 K 连续的二维张量，host 编码不放进设备计时。

1. 初始化 mbarrier，执行 async proxy fence 和 CTA 同步。
2. 一个线程为当前阶段登记 2304 个待完成字节，并发出四次 `cp.async.bulk.tensor.2d`。
3. 所有线程等待对应 parity 完成，然后 CTA 同步；下一轮 parity 翻转。
4. 所有 128 个线程一致执行 `wgmma.fence`、`mma_async`、`commit_group`、`wait_group 0`。
5. CTA 同步后覆盖 shared。结束前使 mbarrier 失效。

同步版也需要 generic→async proxy fence，让 WGMMA 能看见普通线程写入的 shared 数据。单有 `__syncthreads` 不替代代理可见性规则；TMA 完成也不意味着 WGMMA 已停止读取。

## 支持范围与运行

仅 SM90a，实际验证 H20；M/N/K 为正且分别是 64/8/16 的倍数，输入连续 FP16、地址至少 16 字节对齐，元素索引小于 `2^31`，grid.y 不超过 65535。不支持的尾部、dtype、布局与架构明确拒绝。数据可在同一 storage 上更新，tensor map 不能套用到新的输入地址。

```python
from kernels.gemm.hopper.run import gemm, prepare

maps = prepare(a, b)
direct = gemm(a, b, tma=False)
copied = gemm(a, b, maps=maps)
```

```bash
python3 tools/check_gpu.py --suite hopper
python3 tools/check_gpu.py --suite hopper --sanitizer memcheck
python3 tools/check_gpu.py --suite hopper --sanitizer racecheck
python3 tools/check_gpu.py --suite hopper --sanitizer synccheck
GKL_BASE_COMMIT=$(git rev-parse HEAD) python3 -m kernels.gemm.hopper.benchmark --output results/local/hopper.json
python3 -m kernels.gemm.hopper.inspect --output-dir results/local/instructions
```

编译显式使用 `-arch=compute_90a -code=sm_90a` 和 `-lcuda`。CUDA 13 的 `-arch=sm_90a` 简写还生成不含架构专有特性的 compute_90 fallback；未加特性条件保护的 WGMMA PTX 会在该路径被拒绝。本实验只生成实际要求的 sm_90a 二进制，缓存键包含编译目标。

## 如何验证确实使用了这些指令

12 项 GPU 测试对照量化后输入的 FP64 GEMM，覆盖多 CTA、多 K 阶段、非对称坐标、Graph、非默认 stream、tensor map 复用与参数拒绝。误差容差 `2e-4`（绝对/相对），基准大尺寸绝对容差为 `5e-4`；累加为 FP32。

`inspect.py` 对实际加载的共享库运行 cuobjdump，保存二进制摘要、构建命令、SASS 和资源信息；另生成 PTX 方便逐条阅读。记录中有 2 条 WGMMA MMA、4 条 TMA copy 的静态 PTX 行，实际 SASS 有 2 条 HGMMA、4 条 UTMALDG。它们是静态代码证据，结合实际测试验证对应 kernel；不把条数当作运行时执行次数或性能计数器。

资料：[PTX 的 shared 布局与描述符](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-shared-memory-layout)、[TMA 与 barrier](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)、[nvcc 架构选项](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#gpu-architecture-arch)。实现为本仓库教学代码，未复制上游 kernel。
