# 经典算子：从地址与归约到融合

状态：2026-10-22 在 H20 完成 54 个 GPU 测试及 memcheck、racecheck、synccheck，均无错误或竞争报告。[源代码](classic.cu)、[接口](run.py)、[测试](test_classic.py)、[计时](benchmark.py)与本说明放在同一目录。

## 支持范围

除量化输出外，输入输出均为连续 CUDA FP32，不提供自动求导。矩阵为 `[rows, D]`，`0<=rows<=65535`、`D>0`、元素总数小于 2^31；同一调用的张量必须在当前 CUDA 设备，输出不与输入共用存储。接口拒绝错误 shape、dtype、步长、参数长度和输出别名。D 非整齐分块、D=1 和空行批次通过边界保护处理。

| 算子 | 输入与输出 | 实现/限制 |
| --- | --- | --- |
| 转置 | `[M,N] → [N,M]` | direct、32×32 shared、32×33 padded；各自保护读写边界 |
| 行求和 | `[rows,D] → [rows]` | 单线程一行与 256 线程块归约 |
| Softmax | `[rows,D] → [rows,D]` | 最大值、指数和、输出三遍读取；整行 -inf 约定为零 |
| LayerNorm | x、逐列 gamma/beta → y | 两遍中心化统计，再写输出；epsilon 显式传入 |
| RMSNorm | x、逐列 gamma → y | 平方和与输出两遍读取，无 beta |
| 残差 RMSNorm | x、r、gamma → y | 不返回中间 u；融合版在统计和输出阶段分别计算 FP32 的 x+r |
| bias + ReLU | x、逐列 bias → y | 一次 kernel，不保存中间数组 |
| 包含自身的前缀和 | `[rows,D] → [rows,D]` | Hillis–Steele 块内扫描；当前 D<=256，超出明确拒绝 |
| RoPE | x、`[rows,D/2]` 的 cos/sin → y | D 为正偶数，相邻或前后半配对；所有维度参与旋转 |
| 对称 INT8 量化 | x → q、每行 scale | q 为 int8，范围 [-127,127]；全零行 scale=1，不模拟 FP8 |

数值检查使用有限、小幅值教学输入；Softmax 另覆盖有限大分数和 -inf 掩码。平方、求和和输出按 FP32 计算，未承诺任意大有限输入都不会溢出。量化缩放按 FP32 的 `max_abs*(1.0f/127.0f)` 计算，编码使用最近偶数舍入并裁剪；改变除法与乘倒数的写法可能造成一个 ULP 的差异。

## 运行

从仓库根目录执行，环境见[快速开始](../../../docs/setup/README.md)：

```bash
python3 tools/check_gpu.py --suite classic
python3 tools/check_gpu.py --suite classic --sanitizer memcheck
python3 tools/check_gpu.py --suite classic --sanitizer racecheck
python3 tools/check_gpu.py --suite classic --sanitizer synccheck
python3 -m kernels.operators.classic.benchmark --output results/local/classic.json
```

测试覆盖矩形、warp/block 尾部、常数行、全零、非均匀 gamma/beta、部分和整行屏蔽、两种 RoPE 配对、量化误差及非默认 stream。转置、整数扫描、bias/ReLU 和量化编码要求精确一致；求和与归一化对照 FP64 独立计算，容差分别写在测试与原始结果中。归约顺序改变允许舍入差异，不以放宽标准掩盖索引错误。

## 逐步读什么

1. 转置：看输入列连续如何变成输出列连续，再比较有无一列 padding。对应[理论](../../../lessons/02-hardware-and-profiling/transpose.md)。
2. 归约与 Softmax：跟踪每线程局部值、warp 合并、共享内存交接以及所有线程共同经过的屏障。对应[归约](../../../lessons/02-hardware-and-profiling/reduction-and-scan.md)。
3. 归一化：先得到统计量，再重读输入输出；本版未在寄存器中保留整行。对应[数值推导](../../../lessons/02-hardware-and-profiling/normalization.md)。
4. 融合：区分省掉中间数组与省掉输入读取。残差 RMSNorm 当前是“重新计算 u”版本，仍有两遍 x/r 读取。对应[流量推导](../../../lessons/02-hardware-and-profiling/fusion.md)。

## H20 的代表性结果

7 轮中位数，单位微秒；全部输入、版本和样本见 [classic.json](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/classic.json)。

| 算子与输入 | 教学版本 | 对照版本 | 时间 |
| --- | --- | --- | --- |
| 转置 1024×1024 | direct / shared / padded | torch.copy_(x.T) | 16.801 / 9.341 / 2.686 / 9.452 |
| 转置 4096×4096 | direct / shared / padded | torch.copy_(x.T) | 261.615 / 137.202 / 48.134 / 132.037 |
| 求和 1024×1024 | serial / block | torch.sum | 26.654 / 3.412 / 3.303 |
| Softmax 1024×1024 | block | torch.softmax | 7.113 / 5.139 |
| RMSNorm 1024×1024 | block | F.rms_norm | 5.243 / 4.548 |
| 残差 RMSNorm 1024×1024 | fused_recompute | torch.add + 同一 CUDA RMSNorm | 5.653 / 7.698 |
| bias + ReLU 1024×1024 | fused | torch.add + clamp_min | 4.388 / 6.823 |
| 扫描 1024×255 | block | torch.cumsum | 3.437 / 8.282 |
| RoPE 4096×128 | fused | 显式 PyTorch 逐元素组合 | 2.429 / 11.311 |

共享块加一列在本次转置输入上有明显收益；求和接近 PyTorch，而 Softmax 和中等行宽 RMSNorm 更慢，说明融合或手写代码不保证胜过成熟实现。LayerNorm、RMSNorm 同时保留 functional、native out 或显式组合基线，不能把“胜过多 kernel 组合”写成“胜过最佳融合库”。INT8 量化目前保存自身计时和独立正确性检查，未提供优化库对照或量化 GEMM 的端到端结论。

计时中输入固定、CUDA Graph 捕获发生在计时之前；functional PyTorch 的输出由图内存池预留，显式组合基线使用预分配缓冲。所有版本排除 Python 提交、编译和分配。小于 L2 的数据会被反复访问，时间不等于冷缓存或完整算子端到端延迟。完整条件见[实测记录](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/README.md)。
