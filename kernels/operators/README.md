# 经典算子实验

[Triton Softmax 对照](triton_softmax/README.md)已在 H20 验证 FP32/FP16/BF16 与非连续输入，共 34 个 GPU 测试、三种 Sanitizer 和 12 组计时。

状态：[首批经典算子](classic/README.md) 已在 H20 完成编译、正确性、三种 Sanitizer 和代表性计时。

已提供转置、行求和、Softmax、LayerNorm、RMSNorm、短行前缀和、RoPE、对称 INT8 量化和融合。当前支持连续 FP32；长向量扫描、FP8、其他精度及更多布局待扩展。转置、归约、Softmax 在 GEMM/Attention 实验前先学习。

理论入口：[计算方式](../../lessons/02-hardware-and-profiling/operator-patterns.md)、[归约与前缀和](../../lessons/02-hardware-and-profiling/reduction-and-scan.md)、[RoPE](../../lessons/02-hardware-and-profiling/rope.md)、[量化与缩放](../../lessons/03-gemm/04-low-precision.md)。实现范围和原始结果见实验说明。
