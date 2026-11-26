# 不保存 P 的 Attention 前向与反向

H20 已验证 FP32/FP16/BF16、GQA、右下对齐 causal、正 stride 非连续输入和 GPU Philox dropout。**减少中间存储会增加重算；这里的教学实现比保存 P 的上一版更慢。** 正确性、计时与存储量见[本批原始数据](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23-completion/attention-fused.json)。

## 保存什么，重算什么

上一版 [training](../advanced/training.py) 保存 `P` 和 `dS` 两张 `[B,Hq,Lq,Lk]` FP32 数组，dropout 另需同尺寸 uint8 mask。本版只保存每个 query 行的最大值 m、归一化和 l、反向统计量 delta，以及正常输出 O：

```text
前向：Q,K → 逐键更新 m,l,u → O=u/l；保存 m,l,O
反向：dO,O → delta；Q,K,m,l → 重算 P；seed,位置 → 重算 dropout
      每个 query 行写 dQ → 每个 KV 行汇总共享 query 头，写 dK,dV
```

辅助数组是 **12×B×Hq×Lq 字节**，与 Lk 无关；不含输入、正常输出和最终梯度。forward 使用 m/l，delta 在 backward 写入。`prepare` 不分配 P、dS 或 mask，源码中也没有隐藏的二次方临时数组。

每个 CTA 128 个线程，一行 query 逐键处理，线程沿 D/Dv 分工。前向保持 Softmax 的稳定更新：

```text
m' = max(m,s_j)
l' = exp(m-m')×l + exp(s_j-m')
u' = exp(m-m')×u + exp(s_j-m')×R_j×V_j
```

空行单独令输出为零，避免 `-inf-(-inf)`。保存 m 和 l，而非只保存单精度 `m+log(l)`，能保留大公共分数下的归一化信息。R 是 dropout 保留时的 `1/(1-p)`，否则为零；分母 l 不使用 R。

## 反向如何融合

令 `s=QKᵀ/√D`、`P=softmax(s)`、`O=(P⊙R)V`。两次 kernel 启动完成反向：

1. 一 CTA 负责一条 query：`delta_i=Σc dO_ic×O_ic`，重新计算 `P_ij=exp(s_ij-m_i)/l_i` 和 `dP_ij=(dO_i·V_j)R_ij`，直接累加 `dQ_i=Σj P_ij(dP_ij-delta_i)K_j/√D`。
2. 一 CTA 负责一条 KV：遍历共享该 KV 头的 query 头及其行，再次重算概率，直接累加 `dK_j=Σi dS_ij Q_i/√D`、`dV_j=Σi P_ij R_ij dO_i`。

第二步用 gather 分工，每条 KV 只有一个写入 CTA，因此不需要原子操作；代价是重读和重复计算。它验证低内存反向的数学与数据流，没有实现 FlashAttention 的高吞吐 Tensor Core 分块流水线。

dropout 的逻辑 draw 编号固定为 `offset+(((b×Hq+h)×Lq+i)×Lk+j)`，包括被 causal 屏蔽的位置。GQA、物理 stride、线程分工和前后向均使用这条规则；不存储 mask。[Philox 实验](../../operators/dropout_philox/README.md)逐字对照 cuRAND。

## 接口与边界

```python
from kernels.attention.fused_training.run import forward, backward, prepare

workspace = prepare(q, k, v)
out, state = forward(
    q, k, v, causal=True, dropout_p=0.2, seed=123, offset=0, workspace=workspace
)
dq, dk, dv = backward(q, k, v, dout, state)
```

- Q `[B,Hq,Lq,D]`，K `[B,Hkv,Lk,D]`，V `[B,Hkv,Lk,Dv]`；B/头数为正、`Hq%Hkv=0`、D/Dv 在 1..128，支持空 Lq/Lk 与任意尾部。
- 输入同设备、同 dtype，限 FP32/FP16/BF16，接受连续、BSHD 转置及 feature 间隔切片等正 stride 非重叠布局。通过 stride 排序和存储跨度保守拒绝重叠布局；不偷偷转连续。
- **输出、dout 和所有梯度均为连续 FP32**，累加为 FP32；这是显式手写反向 API，没有注册 PyTorch autograd。低精度测试的 FP64 参考使用量化后的同一输入值。
- causal 可见条件是 `j≤i+Lk-Lq`。整行不可见时，输出和该行 dQ 为零；空 query 对应的 dK/dV 为零。
- seed/offset/p 的范围与 Philox 模块相同。相同 seed/offset 的 Graph 重放复用随机序列，调用者负责 offset 推进。
- 各输入、输出的逻辑元素数小于 `2^31`，输入寻址使用 int64 stride；有限输入且分数/结果不溢出 FP32。不承诺 NaN、无穷输入的传播语义。
- forward 与 backward 之间不要修改输入或 state 数组；接口检查 PyTorch version 和输入签名。ctypes/device 原地写入无法由 PyTorch version 追踪。跨 stream 使用者须建立 event/wait 依赖。
- 可复用 workspace 和 `gradients=(dq,dk,dv)` 进行无设备分配的计时。state 属于最近一次 forward，不能在覆盖后拿来反向另一批输入。

## 验证与实测

45 项 GPU 测试对照独立 FP64 PyTorch 组合式 autograd，覆盖三种精度×三种布局、GQA、dropout、不同 D/Dv、空行/空序列、右下 causal、Graph/非默认 stream、非法参数和逻辑 RNG 的布局不变性。常规输出容差 `3e-5`，梯度 `5e-5`（绝对/相对）；较大边界为 `5e-5/8e-5`。大公共分数样例输出精确，但大梯度项相消会放大 FP32 绝对误差，另按项规模检查误差，不宣称零梯度逐位精确。

```bash
python3 tools/check_gpu.py --suite attention-fused
python3 tools/check_gpu.py --suite attention-fused --sanitizer memcheck
python3 tools/check_gpu.py --suite attention-fused --sanitizer racecheck
python3 tools/check_gpu.py --suite attention-fused --sanitizer synccheck
GKL_BASE_COMMIT=$(git rev-parse HEAD) python3 -m kernels.attention.fused_training.benchmark --output results/local/attention-fused.json
```

基准使用预分配 CUDA 输出和梯度，分别测前向、反向及二者之和；上一版也测 forward+backward，使用同一张逻辑 dropout mask。PyTorch SDPA 仅提供标明的前向比较，并返回输入 dtype。CUDA Graph 捕获不包含构建、分配、mask 准备、FP64 参考或主机派发。原始 JSON 保留七轮样本、源文件 SHA-256、逻辑辅助字节数与包含输出的 allocator 实测字节数。
