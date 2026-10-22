# Attention 实验

状态：[前向实验](forward/README.md)已在 H20 完成 94 个测试、三种 Sanitizer 与代表性计时。

已保留分步、逐键 online 和分块融合三个 CUDA 版本，支持 FP32/FP16、GQA、变长有效范围与右下对齐 causal，并对照实际分派后的 PyTorch SDPA。反向、paged/packed、split-KV、dropout、Hopper/SM100 特化和上游性能复现仍待补充。
