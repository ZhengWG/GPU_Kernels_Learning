# 可重算的 GPU dropout 随机数

状态：H20 上 **24 个 GPU 测试通过**，memcheck、racecheck、synccheck 均为零错误。检查记录见[归档日志](https://github.com/ZhengWG/GPU_Kernels_Learning/tree/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23-completion/checks)。本节验证随机序列与 mask 正确性，不声明吞吐收益。

## 为什么不用保存整张 mask

Attention 反向需要使用前向同一张 dropout mask。保存它需要 `B×Hq×Lq×Lk` 个字节；如果随机数由 seed 和逻辑位置唯一决定，就可以在反向重新生成。

```text
seed ───────────────────────┐
offset + 逻辑元素编号 → Philox4x32-10 → uint32 → 与 threshold 比较 → keep
前向和反向使用同一编号规则 ───┘
```

这是独立实现的 Philox4x32-10。每四个 draw 对应一个 128 位 counter；`counter=(draw/4 的低32位, 高32位, 0, 0)`，`key=(seed 的低32位, 高32位)`，结果选择 `draw%4` 对应的 word。十轮整数乘法与异或在 [公共头文件](../../../common/philox.cuh)中展开；不依赖线程编号或启动尺寸。

`threshold=floor(p×2^32)`，当 `word>=threshold` 时保留，保留值乘 `1/(1-p)`。实际丢弃概率量化为 `threshold/2^32`；它与 p 的差小于 `2^-32`。p=0 直接全保留。没有 CPU 随机数、全局 RNG 状态或主机到设备 mask 拷贝。

## 支持范围与调用

输入 seed、offset 为 Python 无符号 64 位整数；`offset+元素数-1` 不得溢出。p 有限且 `0≤p<1`。输出是当前 CUDA 设备上的连续 uint8，支持空张量和尾部，元素数小于 `2^31`。

```python
from kernels.operators.dropout_philox.run import mask

keep = mask((1, 4, 17, 23), seed=123, offset=0, dropout_p=0.2)
```

调用者负责推进 offset。同一 seed/offset 每次生成相同序列，CUDA Graph 重放也相同；这不是自动推进的 PyTorch 全局 RNG，不保证与 `torch.dropout` 的 mask 相同。将一段生成拆成多段时，每段 offset 加上前面已消耗的 draw 数，拼接结果逐字一致。

## 独立验证

- [Random123 已知答案](https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors)：零 counter/key 的四个 word 为 `6627e8d5 e169c58d bc57ac4c 9b00dbd8`。
- [cuRAND device API](https://docs.nvidia.com/cuda/curand/device-api-overview.html)：使用 `curand_init(seed,0,offset)` 后读取 `curand()`，覆盖三个 seed、五个 offset，包括超过 `2^32` 的位置，259 个 word 逐字相同。
- 测试分段生成、不同 seed、概率边界、200003 个 draw 的经验保留率、非默认 stream、CUDA Graph、空输入和非法参数。

```bash
python3 -m pytest kernels/operators/dropout_philox -q
compute-sanitizer --tool memcheck --error-exitcode 1 python3 -m pytest kernels/operators/dropout_philox -q
compute-sanitizer --tool racecheck --error-exitcode 1 python3 -m pytest kernels/operators/dropout_philox -q
compute-sanitizer --tool synccheck --error-exitcode 1 python3 -m pytest kernels/operators/dropout_philox -q
```

环境：NVIDIA H20 SM90、CUDA 13.0.48、驱动 570.124.06、PyTorch 2.14.1+cu130。种子映射和整数比较均为本节明确的接口约定。
