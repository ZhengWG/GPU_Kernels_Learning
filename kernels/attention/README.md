# Attention 实验

状态：[前向实验](forward/README.md)已在 H20 完成 94 个测试、三种 Sanitizer 与代表性计时。

已保留分步、逐键 online 和分块融合三个 CUDA 版本，支持 FP32/FP16、GQA、变长有效范围与右下对齐 causal，并对照实际分派后的 PyTorch SDPA。

[进阶实验](advanced/README.md)另提供 FP32 手写反向、固定 dropout mask、真实 packed/paged KV 寻址与 split-KV 合并，已通过 H20 的 36 个测试、三种 Sanitizer 和计时。[低内存融合反向](fused_training/README.md)再提供 FP32/FP16/BF16、正 stride 非连续布局、设备 Philox dropout、GQA 与 causal，45 个测试和三种 Sanitizer 通过；辅助存储按 query 行数线性增长，保留重算更慢的实测。[固定 FlashAttention-3](../../case_studies/h20-reproduction.md)补充 Hopper FP16/BF16 前向实测。B 系列实机验证本轮跳过。
