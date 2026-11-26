# CUDA 编译原理

**一份 CUDA C++ 源文件可以同时包含 CPU 上的控制逻辑和 GPU 上的计算。** 两部分各自编译成对应处理器的代码。最终程序可以同时携带它们，所以一次函数调用能从 CPU 发起，再由 GPU 完成计算。

## 一份源码，两条编译路径

以向量相加为例，CPU 上的 `gkl_add` 决定启动多少个线程块，再启动 GPU 上的 `add_direct`。后者是一个 kernel，也就是交给许多 GPU 线程并行执行的函数。两者在同一个 `.cu` 文件里，职责在写源码时就已经分清。[向量相加源码](../../kernels/basics/vector_add/vector_add.cu)

![同一份 CUDA 源码经过主机编译和设备编译。主机代码负责启动 kernel，设备代码负责执行计算。最终程序可以一并携带两类代码。](figures/readme-01.svg)

[图源](figures/readme-01.mmd)

**`nvcc` 负责协调这两条编译路径。** 主机部分由 C++ 编译器生成 CPU 代码，kernel 启动语法会被转换成主机端调用。设备部分由 CUDA 编译工具处理，生成的设备代码随主机程序一起打包。运行时，主机端调用经 CUDA 运行时和驱动启动 GPU 上的 kernel。[NVIDIA CUDA C++ 入门](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html) · [NVIDIA NVCC 编译流程](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#the-cuda-compilation-trajectory)

## 从 PTX 到 cubin

**PTX 是面向虚拟 GPU 架构的中间指令。** 虚拟架构规定了设备代码可以用哪些指令和硬件能力。以向量相加为例，编译器可以先用 PTX 表达读取、加法和写回，再针对不同的兼容 GPU 架构，分别生成对应的机器指令。这样，同一份 PTX 可以作为多个设备目标的共同起点。[NVIDIA PTX 指令集](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#goals-of-ptx)

**cubin 是包含 GPU 机器码的设备二进制。** 编译器以 GPU 架构为目标，同一份 cubin 可以在兼容的 GPU 上使用。[NVIDIA Hopper 兼容性指南](https://docs.nvidia.com/cuda/hopper-compatibility-guide/)

拿课程使用的 H20 举例，`compute_90` 指定生成 PTX 时可以使用哪些特性，`sm_90` 指定生成 cubin 时采用哪套 GPU 机器指令。[NVIDIA NVCC 指南](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/nvcc.html)

## cubin 可以在什么时候生成

PTX 到 cubin 的编译可以在构建时完成，也可以留到运行时。程序可以同时携带 cubin 和 PTX。[NVIDIA Hopper 兼容性指南](https://docs.nvidia.com/cuda/hopper-compatibility-guide/)

![构建时可以生成 cubin，也可以保留 PTX 让驱动在运行时生成 cubin。两条路径都加载兼容的 cubin，再由 GPU 执行其中的机器码。](figures/readme-02.svg)

[图源](figures/readme-02.mmd)

- **提前编译。** 对 kernel 的设备代码，兼容的 cubin 已经足够。驱动直接加载它，GPU 执行其中的机器码。
- **即时编译（JIT）。** 找不到兼容的 cubin 时，如果程序保留了兼容的 PTX，且驱动能识别该 PTX 版本，驱动可以为目标 GPU 架构生成 cubin，再加载它。这让程序有机会支持后续架构，也可能增加首次加载设备代码的开销。

兼容范围取决于编译目标。比如，Hopper 的 WGMMA 矩阵乘加指令需要架构专用目标 `sm_90a`，对应的 `compute_90a` PTX 也受该架构约束。[NVIDIA Hopper 兼容性指南](https://docs.nvidia.com/cuda/hopper-compatibility-guide/) · [Hopper GEMM 实验](../../kernels/gemm/hopper/README.md)

## 自测

旧程序在新 GPU 上找不到兼容的 cubin，在哪种情况下仍能运行？

<details>
<summary>查看答案</summary>

程序还携带可用于目标 GPU 的 PTX，而且当前驱动能够读取这份 PTX 并为该 GPU 生成兼容的 cubin。

</details>

想亲手编译第一份 `.cu`，可以接着做[向量相加实验](../../kernels/basics/vector_add/README.md)。工具链配置见[环境说明](../setup/README.md)。
