# 进阶 Attention：反向、dropout 与真实 KV 地址

状态：2026-10-23 在 H20 上通过 36 个 GPU 测试、memcheck、racecheck、synccheck，并保存[原始计时](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23/attention-advanced.json)。本实验使用 FP32，侧重能逐项验证的索引与公式。

先试[离线交互演示](interactive/index.html)：用浏览器打开文件，逐片查看 m/l/u、屏蔽键、逆序合并及巨大公共分数的 3+1 回归；无需 Python 或 GPU。JavaScript 数学核对覆盖 256 种分片形状，浏览器已手动验证预设、全屏蔽、非法输入与合并结果。它不输出性能成绩。

从仓库根目录运行：

```bash
python3 tools/check_gpu.py --suite attention-advanced
python3 tools/check_gpu.py --suite attention-advanced --sanitizer memcheck
python3 tools/check_gpu.py --suite attention-advanced --sanitizer racecheck
python3 tools/check_gpu.py --suite attention-advanced --sanitizer synccheck
GKL_BASE_COMMIT=$(git rev-parse HEAD) python3 -m kernels.attention.advanced.benchmark --output results/local/attention-advanced.json
```

## 前向与反向

[`training.cu`](training.cu) 接收连续 Q `[B,Hq,Lq,D]`、K `[B,Hkv,Lk,D]`、V `[B,Hkv,Lk,Dv]`。`Hq` 必须整除为 `Hkv` 的完整组；`D,Dv` 为 1..128，其余尺寸遵循[前向限制](../forward/README.md)。FP16/BF16、非连续布局与自动求导集成不在此实现范围。通过 [`training.py`](training.py) 显式调用 `forward`、`backward`。

令 `P=softmax(QKᵀ/√D)`，dropout 的乘数为 `R=keep/(1-p)`，则 `O=(P⊙R)V`。反向依次计算：

```text
dP = (dO Vᵀ) ⊙ R
dS = P ⊙ (dP - rowsum(P ⊙ dP)) / √D
dQ = dS K
dK = dSᵀ Q
dV = (P ⊙ R)ᵀ dO
```

`dK,dV` 对共享该 KV 头的所有查询头求和。每个 KV 行由一个 CTA 独占，遍历贡献者，无需原子加。代价是串行工作较多。`backward` 每次重新计算 P，不依赖前向保存的内容；workspace 只复用分配，不能跨 stream 并发复用。

dropout 接受调用者生成的 CUDA uint8 `keep[B,Hq,Lq,Lk]`，0 表示丢弃、非 0 表示保留，`0<p<1`。本实验没有实现随机数生成、Philox 状态或与 PyTorch 默认随机序列对齐。测试让 FP64 autograd reference 使用同一 mask，分别核对输出和全部三个梯度；不能直接对照另一次独立随机 dropout 调用。

causal 使用右下对齐 `j <= Lk-Lq+i`，全屏蔽行的输出及梯度为 0。测试含 GQA、矩形 causal、空 Q/K、不同 D/Dv、宽度 128 和固定 dropout。输出容差 `atol=rtol=3e-5`，梯度 `6e-5`，输入先转 FP64 再计算独立参考。

## Packed、Paged 与 Split-KV

[`ragged.cu`](ragged.cu) 直接读取这两种存储，没有在 Python 中还原成 padded dense KV：

| 输入 | 布局 | 定位方式 |
| --- | --- | --- |
| Q | `[total_q,Hq,D]` | `query_offsets[B+1]` 划分序列，允许相邻 offset 相同 |
| Packed K/V | `[total_k,Hkv,D或Dv]` | `key_offsets[b]+j` |
| Paged K/V | `[physical_pages,page_size,Hkv,D或Dv]` | `pages[b,j//page_size]*page_size+j%page_size` |

[`ragged.prepare`](ragged.py) 在 CPU 检查 offsets、页表和有效长度，复制 int32 元数据并分配 scratch。最多 64 个序列、1..64 个分片、32 位元素偏移；形状、FP32 连续布局、GQA 与特征宽度由接口检查。只检查实际使用的页表项，未使用项可填 -1。该 metadata 绑定本次形状与逻辑序列；调用前的 CPU 准备不计入设备时间。

每个 `(query,head,split)` CTA 独立读取一段 KV，保存 `(m,l,u)`：局部最大值、相对该最大值的分母、未归一化加权向量。第二个 kernel 取全局最大值 M，将每段乘以 `exp(m-M)` 后相加，最后除以合并分母。空分片的 l=0，不参与缩放；全空输出为 0。先做最大值差，避免巨大公共分数让绝对 logsumexp 丢失分母信息。

这里的 split-KV 与前向实验的 `version="split"` 不同：后者只是把 QK、Softmax、PV 拆成三个 kernel。本实验真正把 KV 轴分给多个 CTA。

测试用打乱的物理页、NaN 填充未使用位置、奇数尾块、0 长序列与输出哨兵发现越界和错页；还包含分数 `1e20` 下 3+1 不均匀分片的合并回归。

## H20 结果

CUDA Graph 设备时间中位数，单位 µs，预热 20 次、每图 32 次调用、每轮重放 10 次、7 轮。FP32、`B=1,Hq=8,Hkv=2,Lq=1,D=Dv=64`：

| Lk | packed 1 分片 | packed 4 分片 | packed 16 分片 | paged 16 分片 | PyTorch SDPA |
| --- | --- | --- | --- | --- | --- |
| 131 | 99.493 | 27.642 | 12.009 | 13.001 | 31.258 |
| 1024 | 753.315 | 193.369 | 53.802 | 60.016 | 158.827 |

单分片仍逐键计算，每个查询头一个 CTA，8 个 CTA 无法填满 H20 的 78 个 SM。增加分片提高并行度；两次启动、scratch 和 merge 也有成本，不能推断分片越多越快。paged 多一次地址映射，这两组输入比对应 packed 慢。FP32 的 SDPA 结果不代表 FP16/BF16 FlashAttention 的性能。

`Hq=4,Hkv=2,D=Dv=32` 的反向（包含重算 P）与 PyTorch 显式矩乘/Softmax/重复 KV 的前向加 autograd 反向对照：

| Lq×Lk | CUDA 重算+反向 | PyTorch 组合重算+反向 |
| --- | --- | --- |
| 33×35 | 19.634 | 43.496 |
| 128×128 | 75.171 | 52.474 |

基线不是融合 SDPA backward。该实现仍存储完整 P 和 dS，各占 `4*B*Hq*Lq*Lk` 字节；它验证数学与 GQA 梯度归属。下一节[低内存融合反向](../fused_training/README.md)已实现概率与 dropout 的设备重算，保留本版作为存储量和时间对照。
