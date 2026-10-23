# GEMM 实验

[高级调度实验](scheduling/README.md)已在 H20 验证 grouped、persistent、M 轴分组 tile 顺序与 split-K，保留变慢的结果。21 个 GPU 测试及三种 Sanitizer 通过，代码采用 FP32 共享内存分块。

状态：[五阶段 CUDA 实验](stages/README.md) 已在 H20 完成编译、正确性、三种 Sanitizer 和性能测量。

已保留直接计算、共享内存、寄存器复用、异步双缓冲和 FP16 WMMA，支持尾块并按相同输入/输出精度对照 torch.mm。布局进一步优化、TMA/WGMMA、高级调度与上游复现仍待补充。
