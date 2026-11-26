# GEMM：保留五个可比较的 CUDA 版本

状态：2026-10-22 在 H20 完成 51 个正确性测试，以及 memcheck、racecheck、synccheck；均无错误或竞争报告。数学目标为 `C=A@B`，无 bias、激活或旧 C 累加，不提供自动求导。

输入 A 为连续 `[M,K]`，B 为连续 `[K,N]`，输出为独立连续 `[M,N]`。同一调用的张量位于当前 CUDA 设备；维度不超过 65535，任一矩阵元素数小于 2^31。M/N/K 为零和不能整齐分块的尺寸均有定义。错误 dtype、形状、步长、版本和输出别名由接口拒绝。

## 逐版读代码

[gemm.cu](gemm.cu) 保留所有版本，方便直接比较循环和数据位置；[run.py](run.py) 提供相同调用接口。

| 版本 | 每块输出 | 主要改动 | 输入 / 累加 / 输出 |
| --- | --- | --- | --- |
| direct | 16×16 | 每线程一个结果，直接读取全局输入 | FP32 / FP32 / FP32 |
| shared | 16×16 | A/B 按 K=16 搬入共享内存，块内复用 | FP32 / FP32 / FP32 |
| register | 32×32 | 每线程累加 2×2 个结果，复用已读输入 | FP32 / FP32 / FP32 |
| async | 16×16 | 两组共享缓冲，预取下一 K 块 | FP32 / FP32 / FP32 |
| wmma | 32×32 | 四个 warp 各计算一个 16×16 片段 | FP16 / FP32 / FP32 |

每轮搬运的越界输入补零，输出写入按实际行列保护。WMMA 同样通过共享内存补齐片段，因此不要求输入尺寸为 16 的整数倍。所有参与 warp 的线程共同执行矩阵 API，不能按输出是否越界提前退出。

async 使用 `__pipeline_memcpy_async` 发出 4 字节搬运，提交后等待本线程的搬运完成，再通过块内屏障交接给其他读取者；覆盖旧槽前也有块内屏障。下一块搬运发出后，线程计算当前块。对应规则见 [NVIDIA 异步搬运文档](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)。这是 LDGSTS 教学路径，尚未实现 Hopper TMA/WGMMA 的专用流水线。

## 运行与参考精度

```bash
python3 tools/check_gpu.py --suite gemm
python3 tools/check_gpu.py --suite gemm --sanitizer memcheck
python3 tools/check_gpu.py --suite gemm --sanitizer racecheck
python3 tools/check_gpu.py --suite gemm --sanitizer synccheck
python3 -m kernels.gemm.stages.benchmark --output results/local/gemm.json
```

[测试](test_gemm.py)覆盖空维度、1×1、矩形、三个方向的尾块、长 K、输出前后哨兵与非默认 stream；用原输入转 FP64 后独立相乘，再转 FP32 作参考。测试容差为 atol=2e-4、rtol=5e-5；计时输入增加到 K=2048，使用显式的 atol=5e-4、rtol=1e-4，并在计时前检查所有版本。

FP32 对照禁用 TF32，FP16 对照禁用低精度归约，均输出 FP32；FP16 使用 `torch.mm(..., out_dtype=torch.float32)`，避免拿 FP16 输出与 FP32 输出直接比较。编译未启用 `--use_fast_math`。FP32 与 FP16 分组报告，不将两组时间差全部归因于某一个优化步骤。

## H20 实测

7 轮中位数，单位微秒；完整样本见 [gemm.json](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/gemm.json)。

| 输入精度与 M×N×K | direct | shared | register | async | wmma | torch.mm |
| --- | --- | --- | --- | --- | --- | --- |
| FP32，32×32×32 | 1.921 | 1.456 | 2.315 | 1.431 | — | 2.447 |
| FP32，129×127×65 | 3.307 | 2.589 | 4.408 | 2.329 | — | 3.270 |
| FP32，512×512×512 | 95.469 | 63.129 | 42.590 | 77.916 | — | 17.742 |
| FP32，32×64×2048 | 68.711 | 42.216 | 91.429 | 33.572 | — | 6.828 |
| FP16，32×32×32 | — | — | — | — | 3.921 | 2.089 |
| FP16，512×512×512 | — | — | — | — | 44.699 | 4.679 |
| FP16，32×64×2048 | — | — | — | — | 171.810 | 4.822 |

寄存器复用在 512³ 上改善明显，却在小输出、长 K 上退步。双缓冲也并非处处有效：它增加共享内存和提交/等待工作，512³ 上慢于 shared。WMMA 版完成了实际矩阵硬件路径，但块复用、搬运、寄存器布局和流水线仍很简单，远未达到成熟库的性能；不能据此归纳 Tensor Core 的性能潜力。

## 编译资源与指令证据

[ptxas 原始输出](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/gemm-resources.txt)在相同 sm_90、O3 编译设置下给出：

| 版本 | 寄存器/线程 | 静态共享内存 | spill |
| --- | --- | --- | --- |
| direct | 32 | 0 | 0 |
| shared | 32 | 2 KiB | 0 |
| register | 40 | 4 KiB | 0 |
| async | 32 | 4 KiB | 0 |
| wmma | 48 | 8 KiB | 0 |

[静态指令摘要](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/gemm-instructions.json)确认 async 含 LDGSTS，wmma 含 HMMA。它是反汇编中的静态指令位置计数，不是执行次数或吞吐量；正确性测试另行执行对应版本。

继续对照[资源预算](../../../docs/hardware/resource-budget.md)与[调度理论](../../../lessons/03-gemm/05-scheduling-and-output.md)。[高级调度](../scheduling/README.md)已提供 split-K、grouped/persistent 的实际 CUDA 实验；[DeepGEMM 复现](../../../case_studies/h20-reproduction.md)补充 H20 的 TMA/WGMMA 上游执行证据，区别于本目录的 WMMA/cp.async 教学实现。
