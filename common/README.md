# 公共辅助代码

已提供 [gpu.py](gpu.py)：按源码和编译器摘要缓存 CUDA C++ 共享库，传递当前 stream，检查张量约定，使用 CUDA Graph 和 CUDA Events 计时并保存原始样本。

[cuda_helpers.cuh](cuda_helpers.cuh) 提供整 warp 参与的块内求和/最大值。共享缓冲在读取和复用之间包含屏障；这些辅助函数要求块内所有线程参与，线程数为 32 的整数倍。

入门课仍展示完整 C++ 调用过程；公共 Python 代码仅用于复用实验验证和测量，不属于 GPU 热路径本身。

[philox.cuh](philox.cuh) 实现按 seed 和逻辑 draw 编号随机访问的 Philox4x32-10，供 dropout mask 和低内存 Attention 重算共享；已在 H20 与 cuRAND 逐字对照。CUDA 编译缓存默认检测当前设备，独立 Hopper 实验显式选择 `compute_90a → sm_90a`，该目标也计入摘要。
