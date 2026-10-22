# GEMM 实验

状态：[五阶段 CUDA 实验](stages/README.md) 已在 H20 完成编译、正确性、三种 Sanitizer 和性能测量。

已保留直接计算、共享内存、寄存器复用、异步双缓冲和 FP16 WMMA，支持尾块并按相同输入/输出精度对照 torch.mm。布局进一步优化、TMA/WGMMA、高级调度与上游复现仍待补充。
