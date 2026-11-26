# Attention 前向：从保存分数到分块融合

状态：2026-10-22 在 H20 完成 94 个 GPU 测试，以及 memcheck、racecheck、synccheck，均无错误或竞争报告。支持 FP32/FP16、连续 GQA 分组、变长有效范围、Prefill、Decode 和右下对齐的因果掩码。当前只实现前向，不提供自动求导。

## 接口与约定

Q 为 `[B,Hq,Lq,D]`，K 为 `[B,Hkv,Lk,D]`，V 为 `[B,Hkv,Lk,Dv]`，输出为 `[B,Hq,Lq,Dv]`。同一调用使用相同 dtype、当前 CUDA 设备、连续存储，输出不与输入共用存储。

- `Hq` 是 `Hkv` 的正整数倍，头 h 使用 `h//(Hq/Hkv)` 对应的 K/V。
- `1<=D,Dv<=128`，`B*Hq<=65535`，所有输入与分数矩阵的元素偏移小于 2^31。
- Q/K/V 输入及输出可以是 FP16 或 FP32；点积、Softmax 统计和输出累加使用 FP32，最后转为输入 dtype。
- `prepare(..., query_lengths=[...], key_lengths=[...])` 在计时前将经检查的 Python 长度列表准备为设备元数据。长度不能超出分配范围；不指定时使用完整长度。
- 因果位置为 `klen-qlen+i`，使用每个样本的有效长度。无效查询行、整行无可见键、零键长度均输出零；零查询长度输出为空。
- 实验输入限定为有限、不会使 FP32 点积溢出的数值，不包含 dropout、窗口、位置偏置或 softcap。错误尺寸、dtype、步长、GQA 分组、长度和工作空间会被接口拒绝。

变长数据在本实验中使用带有效长度的连续缓冲，并非 packed 接口或页表缓存。主机元数据和工作空间先准备，不能把这些准备成本混进单个 kernel 的计时。

## 三个可对照版本

| 版本 | 数据流 | 显存中的分数临时空间 |
| --- | --- | --- |
| split | 计算 QK → 原地 Softmax → 加权 V，三个 kernel | FP32 的 B×Hq×Lq×Lk |
| online | 每块一个查询行，逐键更新 m/l/u | 无完整分数矩阵 |
| tiled | 每块四条查询、每次 32 个键，共享 K/V 并更新 m/l/u | 无完整分数矩阵 |

这里 `split` 表示分步计算，**不是沿 K/V 分段并行的 split-KV**。tiled 为普通 CUDA SIMT 教学实现，尚未使用 Tensor Core、TMA 或 warp specialization，也不是上游 FlashAttention 的复现。

[attention.cu](attention.cu)中，tiled 的共享 K 按特征×键存储，让同一 warp 的不同键读取同一特征时地址连续；V 则按键×特征存储，便于输出线程读取相邻特征。每个 warp 负责一条查询，四个 warp 在覆盖共享 K/V 前共同经过屏障。一个线程保留最多四个输出累加值。

## 运行与验证

```bash
python3 tools/check_gpu.py --suite attention
python3 tools/check_gpu.py --suite attention --sanitizer memcheck
python3 tools/check_gpu.py --suite attention --sanitizer racecheck
python3 tools/check_gpu.py --suite attention --sanitizer synccheck
python3 -m kernels.attention.forward.benchmark --output results/local/attention.json
python3 tools/profile_sdpa.py --output results/local/sdpa-dispatch.json
```

[测试](test_attention.py)用 FP64 矩阵乘法、独立构造的掩码与 Softmax 检查结果，再转为输出 dtype。覆盖 D/Dv 不同、非整齐尺寸、Lq>Lk 的整行屏蔽、GQA、变长批次、空序列、重复与大分数、输出哨兵及非默认 stream。通常 FP32 使用 atol/rtol=2e-5，FP16 为 2e-3；大分数例子使用显式 2e-4。容差与每种计时输入一同保存。

计时比较使用相同有效键、位置约定和输入/输出 dtype。非方阵 causal 不能直接照搬 PyTorch 的 `is_causal=True`：一般情况传入明确的右下对齐布尔掩码；完整 Decode 的唯一查询可看全部 K，因而不再设置额外掩码。

## H20 实测

以下 B=1、D=Dv=64，时间为 7 轮中位数，单位微秒；全部样本见 [attention.json](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/attention.json)。

| 精度与 Hq/Hkv/Lq/Lk | split | online | tiled | torch SDPA |
| --- | --- | --- | --- | --- |
| FP32，4/4/64/64，无因果掩码 | 16.292 | 38.144 | 12.656 | 13.287 |
| FP32，4/2/129/131，causal | 32.735 | 76.198 | 30.924 | 39.312 |
| FP32，8/2/1/1024，Decode | 93.859 | 563.919 | 172.561 | 157.838 |
| FP32，4/4/256/256，causal | 88.361 | 161.355 | 68.524 | 42.575 |
| FP16，4/4/64/64，无因果掩码 | 18.122 | 41.469 | 12.969 | 7.502 |
| FP16，4/2/129/131，causal | 36.526 | 83.328 | 31.249 | 19.726 |
| FP16，8/2/1/1024，Decode | 122.119 | 621.448 | 176.840 | 5.040 |
| FP16，4/4/256/256，causal | 102.018 | 173.799 | 68.800 | 9.692 |

逐键 online 节省显存中的分数矩阵，却引入大量归约和同步，速度最慢。tiled 在本次 Prefill 输入上优于 split，但 Decode 只有很少查询块，不能充分分散工作。FP16 的库对照明显更快，后续应研究矩阵硬件与 Decode 分段调度。

不能把这里的 SDPA 对照直接称作 FlashAttention。对同一组输入，[实际 operator 分派记录](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/sdpa-dispatch.json)显示：本环境 FP32 走 efficient attention，FP16 走 cuDNN attention。记录来自 PyTorch profiler 的 CPU operator 事件，用于确认分派，不用于替代 CUDA 计时。

## 后续扩展边界

GPU 反向、dropout、packed/paged KV、split-KV 合并、Hopper/SM100 特化与固定上游版本性能复现尚未实现。本实验已经实际验证的范围以本页和原始检查记录为准；相关[理论章节](../../../lessons/04-attention/README.md)仍可独立阅读。
