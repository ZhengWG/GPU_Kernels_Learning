# 从实际报告解释一次 H20 优化

本页只分析 [2026-10-22 实测](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/README.md)，示例数字来自已保存的数据。输入、硬件与计时口径均有边界，不由算子名字直接推断瓶颈。

## 1. 先把比较口径固定

四组基准使用 CUDA Graph：预热与捕获在计时前完成，每图 32 次调用，每轮重放 10 次，7 轮交错顺序，CUDA Events 记录每轮设备时间。报告保存全部样本，而非只留下最快的一次。

这回答的是“数据已在 GPU、输出与工作空间已准备好时，设备工作花多久”。普通 Python 调用、编译、输入生成、设备分配和主机拷贝需要另算。固定数据反复访问还会产生缓存复用，不能把逻辑字节量除以时间直接称作 HBM 带宽。

## 2. 转置：数学读写量没变，地址安排变了

[classic.json](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/classic.json)中，FP32 1024×1024 转置的 direct/shared/padded 分别约 16.801/9.341/2.686 微秒。三者逻辑上都读、写各一份矩阵；因此不能用“少传了几个矩阵”解释差异。

direct 的输出写入跨行，共享块交换读写分工，而加一列改变共享内存列访问的 bank 分布。当前数据支持“本次输入上，布局改变与更短时间相关”；如要量化每种冲突的占比，还需对对应 kernel 采集计数器，不能从时间比直接算出 bank 冲突数。

## 3. GEMM：增加资源后，也可能退步

FP32 512³ 的 shared/register/async 分别约 63.129/42.590/77.916 微秒。[ptxas 报告](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/gemm-resources.txt)中，register 使用 40 个寄存器/线程、4 KiB 共享内存，shared 使用 32 个、2 KiB；二者均无 spill。更多资源在该输入上换来复用收益。

async 同样需要 4 KiB 共享内存，仍保留逐线程计算与提交、等待、双缓冲管理，其时间更长。反汇编中的 LDGSTS 证明编译器生成了该搬运路径，不能证明搬运已完美隐藏。FP16 WMMA 的 HMMA 指令也不能单独证明实现高效；本次 512³ 为 44.699 微秒，同精度 torch.mm 为 4.679 微秒。

下一步应固定尺寸，分别观察访存、指令与等待，再改变一个主要因素；当前证据不支持只增加缓冲区或替换矩阵 API 就会持续变快。

## 4. Attention：省掉中间矩阵，还需要足够的并行工作

FP16、4 个头、256×256 的 causal 输入，split/tiled 分别约 102.018/68.800 微秒。tiled 省去显存中的完整分数矩阵，并让四条查询共享 K/V，但仍慢于本次 SDPA 的 9.692 微秒。

Decode 输入只有一条查询、8 个 Q 头、2 个 KV 头和 1024 个键。当前 tiled 只产生很少的查询块，约 176.840 微秒；库对照为 5.040 微秒。这个差异提示继续研究沿 KV 分段的并行机会，而不是把 Prefill 分块直接当作 Decode 最优方案。

[operator 分派记录](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/sdpa-dispatch.json)显示本次 FP16 为 cuDNN attention、FP32 为 efficient attention。比较表写的是实际 SDPA 对照，不能把它自动记成固定版本 FlashAttention-3 复现。

## 5. 把主机传输放回程序里

[Nsight Systems 原始输出](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/vector-nsys.txt)中，独立 C++ 程序处理 1,048,583 个元素，一次 kernel 约 5.056 微秒，两次 H2D 共约 707.714 微秒，一次 D2H 约 287.649 微秒。输入为普通主机 vector，程序顺序拷贝后执行。

同尺寸 CUDA Graph 中 direct 约 3.707 微秒。两者有预热、缓存、采集与调用次数差异，不应强行对齐；它们共同说明 kernel 时间和包含必要传输的程序开销需要分别报告。

[Nsight Compute CSV](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/vector-ncu.csv)另采集了较大输入的实际设备计数器。分析器可能重放与刷新缓存，其运行条件不替代正常基准。原始记录中的时间单位为纳秒；换算到微秒后再与表格比较。

## 查看与重新绘图

![实际 H20 结果概览](figures/h20-overview.svg)

图的四个面板分别取自各 JSON 文件，误差线显示 7 轮的最小/最大值，并非统计置信区间。[绘图脚本](../../tools/plot_gpu_results.py)只需额外安装 Matplotlib；读者查看已提交 SVG 和运行 CPU 检查无需安装。

```bash
h20_plot_inputs=results/local/h20-2026-10-22
mkdir -p "$h20_plot_inputs"
for benchmark in vector_add classic gemm attention; do
  git show f850257f6b100241d1d9c6bda51bfcc00ace21a6:results/h20-2026-10-22/"$benchmark.json" > "$h20_plot_inputs/$benchmark.json"
done
python3 tools/plot_gpu_results.py --results "$h20_plot_inputs"
```
