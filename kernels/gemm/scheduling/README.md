# GEMM 调度：Grouped、Persistent 与 Split-K

状态：2026-10-23 在 H20 上通过 21 个 GPU 测试及三种 Sanitizer，完成三组计时。代码为自包含 FP32 教学实现，沿用 16×16 共享内存分块。它不使用 Tensor Core；现代上游实现另行对照。

从仓库根目录运行：

```bash
python3 tools/check_gpu.py --suite gemm-scheduling
python3 tools/check_gpu.py --suite gemm-scheduling --sanitizer memcheck
python3 tools/check_gpu.py --suite gemm-scheduling --sanitizer racecheck
python3 tools/check_gpu.py --suite gemm-scheduling --sanitizer synccheck
GKL_BASE_COMMIT=$(git rev-parse HEAD) python3 -m kernels.gemm.scheduling.benchmark --output results/local/gemm-scheduling.json
```

## 相同计算，改变任务分配

[`run.prepare`](run.py) 接收 1..64 组连续 CUDA FP32 `A[M,K]`、`B[K,N]`，为每组分配独立 C，并把指针、M/N/K、累计 tile 数写入 GPU int64 描述符。输入和输出由 workspace 持有，准备后不能替换、resize 或释放底层存储；复用时可以修改原张量内容，不能跨 stream 并发复用输出。CPU 分配与描述符传输在计时之前完成。

[`scheduling.cu`](scheduling.cu) 保留三种策略：

| 策略 | 一个 CTA 做什么 | 需要额外存储吗 |
| --- | --- | --- |
| grouped grid | 找到属于哪一组，计算一个 16×16 输出 tile | 每组 7 个 int64 描述符 |
| persistent | 启动固定数量 CTA，以 `task += gridDim.x` 遍历全部 tile | 同上 |
| split-K | 一个 CTA 只计算某 tile 的一段 K，另一 kernel 合并所有分段 | `splits*M*N*4` 字节 |

Persistent 是静态步进，不含动态原子任务队列。可选 `swizzle=True` 把相邻任务按最多 8 个 M tile 组织，试图让它们复用相同 N/K 范围；最后一组按实际剩余 M tile 数重新映射。

Split-K 限定一组 GEMM、2..64 份，按 `floor(K*s/splits)` 划分 K，因此支持不等长分片和空分片。它改变累加顺序；测试与 FP64 参考比较，含 K=0、K=19/1025、M/N=0、边界哨兵及非默认 stream。单维不超过 65535、元素/scratch 偏移小于 2³¹。正确性容差 `atol=2e-4,rtol=5e-5`，性能样例 K=2048 使用 `5e-4,1e-4`，与首批 GEMM 一致。

## H20 测量

单位 µs；与其他实验相同的 CUDA Graph 预热和 7 轮计时，输出预分配，TF32 关闭。完整样本见[原始 JSON](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23/gemm-scheduling.json)。

| M,N,K / 输入组 | 普通 grouped | persistent 78 CTA | persistent + swizzle | split-K 16 | PyTorch mm 循环 |
| --- | --- | --- | --- | --- | --- |
| 32,64,2048 | 42.321 | 42.344 | 42.447 | 5.901 | 6.709 |
| 512,512,512 | 64.401 | 149.931 | 152.560 | 82.286 | 17.701 |
| 16 组不同 M，N=64,K=128 | 7.705 | 13.360 | 13.851 | 不适用 | 65.767 |

第三行 M 为 `17+3*i, i=0..15`；16 次原共享内存 CUDA 调用为 54.251 µs。grouped 一次启动减少小问题的启动次数。但 persistent 的 78 个 CTA 在这组 kernel 上限制了驻留并行度，也增加组查找和任务循环成本；本次没有带来收益。512³ 已有大量输出 tile，split-K 的中间写入与归约使 16 分片更慢。

32×64 的输出只有 8 个 tile，长 K 串行计算让大多数 SM 没有任务。16 分片增加到 128 个 CTA，尽管多了一次合并仍明显变快。这个例子解释 split-K 的使用条件，不能据此推广为替代 cuBLAS 的通用实现。
