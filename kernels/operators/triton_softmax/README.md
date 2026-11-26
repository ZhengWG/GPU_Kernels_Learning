# Triton 对照：行 Softmax

状态：H20 / Triton 3.8.0 上通过 35 个 GPU 测试，memcheck、racecheck、synccheck 均无错误，完成 12 组计时。作为 CUDA 三遍扫描 Softmax 的对照，本实验让一个 Triton program 加载整行、做 FP32 归约，再存储结果。

```bash
python3 tools/check_gpu.py --suite triton-softmax
python3 tools/check_gpu.py --suite triton-softmax --sanitizer memcheck
python3 tools/check_gpu.py --suite triton-softmax --sanitizer racecheck
python3 tools/check_gpu.py --suite triton-softmax --sanitizer synccheck
GKL_BASE_COMMIT=$(git rev-parse HEAD) python3 -m kernels.operators.triton_softmax.benchmark --output results/local/triton-softmax.json
```

[`run.py`](run.py) 支持当前 CUDA 设备上的 FP32/FP16/BF16 矩阵、正的行列 stride、1..8192 列及空行数，输出连续且保持输入 dtype。列数补到下一个 2 的幂，加载和存储分别屏蔽尾部；padding 加载为 -inf，不参与分母。整行 -inf 输出 0，其余输入要求为有限值或 -inf，不定义 NaN/+inf 的语义。不提供 autograd。

行内减最大值、指数和分母均为 FP32。Triton `tl.exp` 为近似指数，不要求与 CUDA `expf` 逐位相同。测试参考是输入先转 FP64，再做 Softmax 并转回原 dtype：

| dtype | atol | rtol |
| --- | --- | --- |
| FP32 | 2e-7 | 2e-5 |
| FP16 | 2e-6 | 2e-3 |
| BF16 | 2e-5 | 8e-3 |

测试包含 0 行、单元素、65/781 列的尾块、8192 列、`[::2,::2]` 的行列非连续切片、较大分数、全屏蔽行、输出哨兵和非默认 stream。4/8 warps 为手动对照参数，没有用结果选择最佳配置再隐去其余版本。

行/列编号在乘 stride 前转换为 int64，防止逻辑 numel 很小、物理跨度却很大时溢出。新增 `shape=(3,17), stride=(2^30+256,1)` 的回归：仅 51 个逻辑元素，最后一行的元素偏移超过 `2^31`，FP16 storage 约 4 GiB。修复前 [memcheck 失败记录](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23-completion/checks/triton-large-offset-before.txt)包含 invalid read；修复后[三种 Sanitizer](https://github.com/ZhengWG/GPU_Kernels_Learning/tree/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23-completion/checks)通过。此大偏移测试需要额外显存。

H20 设备时间中位数，µs；预热 20 次、每图 32 次、每轮 10 次 graph 重放、7 轮：

| shape / dtype | Triton 4 warps | Triton 8 warps | PyTorch softmax(out=) | CUDA 三遍扫描 |
| --- | --- | --- | --- | --- |
| 1024² FP32 | 2.671 | 3.401 | 5.112 | 7.085 |
| 4096² FP32 | 38.941 | 39.204 | 89.225 | 107.460 |
| 4096² FP16 | 21.202 | 22.820 | 89.887 | 不支持 |
| 4096² BF16 | 22.898 | 23.955 | 89.305 | 不支持 |
| 511×781 FP32，非连续 | 2.227 | 2.402 | 6.020 | 不支持 |

原始 7 轮样本与全部形状见[修复后结果](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23-completion/triton-softmax.json)，[上一版结果](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23/triton-softmax.json)独立保留。CUDA 基线为原有 FP32 实现；PyTorch 使用同 dtype、预分配 out，非连续输入路径可能包含内部拷贝，这些设备工作包含在时间中。结果只针对记录的版本与调用形式，不推断所有 PyTorch Softmax 路径都有相同性能。

CUDA 三遍版本需要多次读取输入和块内同步；此实现把整行保留在 program 内，减少这些工作。8 warps 没有提高本次输入的速度，增加线程可能增加归约与调度成本。宽度继续增加时，寄存器与片上存储压力会改变收益，故本实验明确限制宽度。

设计参照 [Triton 官方 Fused Softmax 教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)，这里采用每行一个 program、显式 stride 与全屏蔽行约定，没有照搬教程的 persistent 资源估算。运行版本固定在环境记录中。
