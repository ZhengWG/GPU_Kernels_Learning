# 第一个完整 GPU 实验：向量相加

状态：2026-10-22 在一张 NVIDIA H20 上完成编译、正确性验证、内存检查和性能测量。对应理论见[线程覆盖推导](../../../lessons/01-cuda-basics/vector-add.md)。

输入是同一 CUDA 设备上、连续存储、等长的一维 FP32 张量，输出使用独立存储。计算 `y[i]=x[i]+z[i]`；空输入返回空输出，不启动零块 kernel。CPU、其他 dtype、非连续输入、尺寸错误和输出别名会被 Python 接口拒绝。示例不提供自动求导。

## 先运行完整 C++ 程序

在仓库根目录、已配置 CUDA Toolkit 的 GPU 环境执行：

```bash
cmake -S . -B build/cmake -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake -j4
./build/cmake/vector_add 1000
compute-sanitizer --tool memcheck --error-exitcode 1 ./build/cmake/vector_add 1048583
```

[vector_add.cu](vector_add.cu) 的 `GKL_STANDALONE` 部分展示主机输入、`cudaMalloc`、主机到设备拷贝、kernel 启动、错误与完成检查、取回结果和 `cudaFree`，可以从 `main` 顺序阅读。没有使用 PyTorch 隐藏这些步骤。

## 再从 Python 调用

```bash
python3 -m kernels.basics.vector_add.run
python3 -m pytest kernels/basics/vector_add -q
python3 -m kernels.basics.vector_add.benchmark --output results/local/vector_add.json
```

[run.py](run.py) 让 PyTorch 管理设备张量，用标准库 ctypes 调用本实验编译出的 CUDA C++ 共享库。指针和当前 CUDA stream 显式传给 C 接口；没有加载 PyTorch C++ 扩展，也不会把张量搬回 CPU。首次调用通过 nvcc 编译，产物和命令保存在 `build/gpu/`，不计入 kernel 时间。

## 两个版本各改变了什么

| 版本 | 工作分配 | 代价 |
| --- | --- | --- |
| direct | 一个线程处理一个元素 | 大数组产生更多线程块 |
| loop | 最多 1024 个块，线程按网格跨度循环 | 增加循环与索引指令 |

[测试](test_vector_add.py) 检查 0、1、warp/block 边界、不能整齐分块和百万元素尾部；输出前后放置哨兵，并验证输入拒绝和非默认 stream。21 个测试通过；与 `torch.add` 对比要求逐位相等。内存检查另由 Compute Sanitizer 执行。

## H20 实测

以下为 7 轮中位数，单位微秒。原始样本见 [vector_add.json](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/vector_add.json)，环境见[设备记录](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/environment.json)。

| 元素数 | direct | loop | torch.add |
| --- | --- | --- | --- |
| 1,000 | 0.948 | 1.098 | 1.266 |
| 1,048,583 | 3.707 | 3.659 | 2.374 |
| 16,777,216 | 90.333 | 83.120 | 56.031 |

小输入下，增加循环没有收益；大输入下，loop 比本实验 direct 快，两个教学版本都慢于 PyTorch。它们尚未采用向量化读写等进一步优化。

计时使用相同的 CUDA Graph + CUDA Events 流程，预热后每图 32 次调用、每轮 10 次重放、7 轮交错顺序。排除编译、分配、CPU 调用与主机传输；它不代表普通 Python 调用的端到端延迟。`torch_aa` 是同一 PyTorch 实现的重复对照，原始文件同时保留波动范围。重复访问的数据可能命中 L2；逻辑 GB/s 不能直接解释为 HBM 带宽。节点有其他 GPU 使用者，未锁定频率，本记录不是性能回归阈值。
