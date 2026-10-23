# 04 Attention

状态：理论 v1、[三阶段前向](../../kernels/attention/forward/README.md)、[反向/分页/split-KV](../../kernels/attention/advanced/README.md)及[低内存融合反向](../../kernels/attention/fused_training/README.md)均已完成 H20 验证。融合反向支持 FP32/FP16/BF16、非连续布局和设备 Philox dropout，分页路径限定 FP32。另有[固定 FlashAttention-3 Hopper 前向](../../case_studies/h20-reproduction.md)。B 系列实机验证本轮跳过。

1. [逐块 Softmax](01-online-softmax.md)：最大值变化时修正旧分母。
2. [分块融合 Attention](02-tiled-attention.md)：维护加权和，省去完整分数矩阵的存储。
3. [Prefill、Decode 与 GQA](03-prefill-decode-gqa.md)：理解查询数量、缓存与头共享。
4. [反向推导](04-backward.md)：把变化传回 Q、K、V，用数值方法检查导数。
5. [变长与分页](05-variable-length-and-pages.md)：分清逻辑位置、序列边界和物理地址。
6. [跨块合并](06-split-and-merge.md)：用统计量合并局部输出，处理空段。
7. [掩码、GQA 与 dropout 反向](07-masked-gqa-backward.md)：共享梯度相加，固定随机标记验证。
8. [FlashAttention 固定版本阅读](../../case_studies/flash_attention/README.md)：找到 m、l、u 的源码对应。

完成标准：手算分块结果，解释分子分母的缩放，正确处理屏蔽位置；理解最简反向计算。无需 GPU。

运行 `python3 tools/check_theory.py` 和 `python3 tools/check_attention_backward.py`，只需要 Python 标准库。检查通过不代表 CUDA 正确性验证。

进阶数学检查：`python3 tools/check_advanced_attention.py`。理解 [Hopper](../../docs/hardware/hopper-pipeline.md) 与 [SM100](../../docs/hardware/blackwell-matmul.md) 后，完成 [架构源码阅读题](../../case_studies/architecture-walkthrough.md)。
