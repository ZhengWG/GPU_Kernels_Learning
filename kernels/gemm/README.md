# GEMM 实验

[高级调度实验](scheduling/README.md)已在 H20 验证 grouped、persistent、M 轴分组 tile 顺序与 split-K，保留变慢的结果。21 个 GPU 测试及三种 Sanitizer 通过，代码采用 FP32 共享内存分块。

状态：[五阶段 CUDA 实验](stages/README.md) 已在 H20 完成编译、正确性、三种 Sanitizer 和性能测量。

已保留直接计算、共享内存、寄存器复用、异步双缓冲和 FP16 WMMA，支持尾块并按相同输入/输出精度对照 torch.mm。[独立 Hopper 实验](hopper/README.md)对照同步搬运与 TMA 的同一 WGMMA 计算，12 个测试、三种 Sanitizer、计时及实际二进制指令检查通过；限定对齐 FP16 NT 布局。[固定 DeepGEMM H20 复现](../../case_studies/h20-reproduction.md)另提供 FP8/BF16 上游路径，不与教学实现混为一谈。
