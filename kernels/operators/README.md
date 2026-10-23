# 经典算子实验

[Triton Softmax 对照](triton_softmax/README.md)已在 H20 验证 FP32/FP16/BF16 与非连续输入，共 35 个 GPU 测试、三种 Sanitizer 和 12 组计时，包含大物理 stride 的 int64 寻址回归。

状态：[首批经典算子](classic/README.md) 已在 H20 完成编译、正确性、三种 Sanitizer 和代表性计时。

已提供转置、行求和、Softmax、LayerNorm、RMSNorm、短行前缀和、RoPE、对称 INT8 量化和融合。经典 CUDA 版本限定连续 FP32，低精度/stride 对照见 Triton 与 Attention 实验；长向量扫描及其他经典算子的精度变体不在本节实现范围。转置、归约、Softmax 在 GEMM/Attention 实验前先学习。

理论入口：[计算方式](../../lessons/02-hardware-and-profiling/operator-patterns.md)、[归约与前缀和](../../lessons/02-hardware-and-profiling/reduction-and-scan.md)、[RoPE](../../lessons/02-hardware-and-profiling/rope.md)、[量化与缩放](../../lessons/03-gemm/04-low-precision.md)。实现范围和原始结果见实验说明。

[Philox dropout](dropout_philox/README.md)提供可重算的设备随机数与 uint8 mask，逐字对照 cuRAND，24 个测试和三种 Sanitizer 通过；支持分段生成、seed/offset、Graph 与非默认 stream。
