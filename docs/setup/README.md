# 环境配置

状态：2026-10-22 已在实际 H20 容器完成编译、Python 调用、正确性、计时及内存检查；全新主机安装流程仍待验证。

Mac 可作为编辑与远程连接端；以下命令在 Linux NVIDIA GPU 容器中运行。已测软件为 Python 3.12.3、PyTorch 2.14.1+cu130、CUDA Toolkit 13.0.48、GCC 13.3.0、驱动 570.124.06、pytest 9.1.1，GPU 编译目标为 sm_90。完整查询结果见[环境快照](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/environment.json)，主机编译器见[CMake 记录](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/build-vector.txt)。

## 最短运行路径

先选择实际分配给自己的 GPU，再从仓库根目录运行：

```bash
python3 tools/probe_gpu.py --output results/local/environment.json
python3 -m kernels.basics.vector_add.run
python3 tools/check_gpu.py --suite basics
python3 -m kernels.basics.vector_add.benchmark --output results/local/vector_add.json
```

需要可用的 CUDA 驱动、GPU 版 PyTorch、nvcc、g++ 和 pytest。共享库使用 CUDA C ABI 与标准库 ctypes，不需要安装 ninja 或 PyTorch C++ 头文件。首次编译会写入 `build/`；CUDA Graph 基准排除编译和输入准备。

纯 C++ 路径和 CMake 构建命令见[首个实验](../../kernels/basics/vector_add/README.md)。CPU 理论检查仍使用 `python3 tools/check_all.py`，不自动触发 GPU 实验。

全部实验使用 `python3 tools/check_gpu.py --suite all`，2026-10-23 最终回归为 393 个测试；全量运行需要 H20/SM90a、Triton（实测 3.8.0）及约 5 GiB 空闲显存，以运行大物理 stride 回归。独立 Hopper 实验使用 `compute_90a → sm_90a`，其他 CUDA 实验默认 sm_90；不必安装 CUTLASS 或上游包。可按 `--suite` 单独选择实验。各实验说明分别提供 benchmark 和 Sanitizer 命令。GPU Python 实验使用 Python 3.10+ 语法，实测环境为 3.12.3；CPU 理论检查保持 Python 3.8+。

DeepGEMM 与 FlashAttention-3 使用[单独的固定版本构建目录](../../environments/upstream-h20/README.md)，不替换基础环境的预装包。代表性 H20 复现包含 FP8/BF16 GEMM 和 FP16/BF16 Hopper Attention；完整上游测试矩阵与空白系统安装未验证。

## 本次容器与复现边界

参考镜像标签为 `sglang/deepep-base:2d840b26-20261008145719`，实际镜像摘要为 `sha256:3d76f74bb16d0b385530c59dc3a757c2df01b31021f60f270d90726cc541bd65`。镜像来自本次可用的集群环境，不是课程长期推荐镜像；完整仓库地址和执行记录见[本次运行](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-22/README.md)。镜像已经预装上述组件，本次没有验证从空白系统重新安装所有依赖。

调试 Pod 仅绑定一张空闲 H20，借卡模式不消耗调度器 GPU 配额，因此设备实测占用与调度账面分开核对。容器内 `nvidia-smi` 可以显示整机设备；实验使用的卡由 CUDA_VISIBLE_DEVICES 和设备 UUID 确定。结束后删除本次创建的 Model 和 ModelDeployStrategy，不能删除参考 Pod 或其他任务。

遇到问题先分别检查 `nvidia-smi`、`nvcc --version` 和 `python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'`。能运行预编译 PyTorch 不表示 nvcc 已安装；多卡机器上的输入张量、当前设备和 stream 也必须一致。
