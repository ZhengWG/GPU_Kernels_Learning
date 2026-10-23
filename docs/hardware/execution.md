# 线程与 GPU 执行：分好的任务，硬件分批来跑

**程序可以一次创建很多线程。GPU 上同时执行的位置有限，其余线程排队，谁先跑通常没有保证。**

![原理图：execution，第 1 幅](figures/execution-01.svg)

[图源](figures/execution-01.mmd)

原理示意。图中一次启动的全部块叫做 grid，每块 64 个线程。[NVIDIA 编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)

| 名字 | 是什么 | 数量由谁决定 |
| --- | --- | --- |
| grid | 一次 kernel 启动里的全部块 | 启动时的块数 |
| block | 一起被放到同一处执行的一组线程 | 启动参数；一块处理哪段数据由索引决定 |
| warp | 块内连续 32 个线程，一起取指令 | 硬件按 32 个一组划分。图中块 0 有两段：0–31 和 32–63 |
| SM | 执行这些块的硬件单元 | 这张 GPU 固定有多少个 |

一个块的线程放在同一个 SM 上。寄存器和共享内存还够时，这个 SM 可以同时再放别的块。块比空位多时，后来的块等有空位再上去。

## 每个线程用编号找到自己的元素

下标仍是 [向量相加里的公式](../prerequisites/01-python-to-cpp.md)：`i = blockIdx.x * blockDim.x + threadIdx.x`。按图里的每块 64 个线程，块 2 的第 5 号线程得到

```text
i = 2 × 64 + 5 = 133
```

它负责第 133 个元素。二维矩阵先分别算出行号和列号，再按张量步长换成内存位置。

线程是程序分出去的一份工作。SM 在多个线程之间切换，某颗计算核心不会被一个线程一直占住。SM 的个数是机器固定的；块的个数由这次启动决定，可以比 SM 多。

## 线程很多，为什么还会等

```text
原理示意：一个 SM 上有多组 warp，哪组数据到了就先做哪组

warp A：发起读取 → 等数据从显存回来 ──→ 使用数据
warp B：             这段时间可以计算
warp C：                              这段时间可以计算
```

读显存要等。等待时，SM 可以转去执行数据已经准备好的其他 warp。能这样切换的 warp 越多，等待越容易被别的计算盖住。

每个块都要占寄存器和共享内存。一个线程保存的变量越多，一块用的共享内存越大，同一个 SM 上能同时留下的块就越少，能拿来填等待的 warp 也越少。

occupancy 是此刻留在 SM 上的 warp 数，除以这个 SM 最多能放的 warp 数，表示这些位子占得满不满。算得快不快，还要看同一份数据会不会被反复使用、下一条指令要不要等上一条算完，以及实测花了多久。[NVIDIA 性能实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#occupancy)

例如，假设某个 SM 最多放 64 个 warp，目前驻留 16 个，occupancy 就是 `16/64=25%`。这 16 个里可能只有少数已经准备好执行下一条指令，其余还在等数据。“驻留”说明资源已经分配，“可执行”说明此刻满足执行条件；两者数量可以不同。这个例子只用于算比例，不是 H20 的实测利用率。

## 一个 warp 里，有的线程进了 if，有的没有

```text
原理示意：下面只画 8 个线程，一个 warp 实际有 32 个

线程：  0  1  2  3  4  5  6  7
路径 A： ✓  ✓  ✓  ✓  ·  ·  ·  ·
路径 B： ·  ·  ·  ·  ✓  ✓  ✓  ✓
```

一条 warp 指令由当前参与的线程执行，未参与的线程被屏蔽。图里前一半走路径 A，后一半走路径 B：执行 A 的指令时，后一半不执行这些指令；执行 B 时也是如此。这叫分支分歧。图只说明哪些线程参与，不规定两条路径的执行先后；编译器也可能改写短分支。

这 32 个线程的条件相同，就一起走一条路径，没有这半截空转。要看的是 warp 内部是否分成了不同分支。[NVIDIA 编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html#warps-and-simt)

线程属于同一个 warp，也不能据此省掉数据交换所需的同步。H20 支持独立线程调度，线程可以在不同指令位置等待；需要协作时，使用适当的 warp 或 block 同步，[同步与异步](../prerequisites/05-synchronization.md)会继续说明。[NVIDIA 独立线程调度](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#independent-thread-scheduling)

## 自测

一个 GPU 有若干 SM，能否启动比 SM 数量更多的块？

可以。多出来的块等 SM 有空位再执行。程序一次把全部块交给这次启动，不用自己按 SM 个数分成几批。

如果两个 kernel 的 occupancy 都是 50%，能否判断它们一样快？不能。比例相同也可能有不同的数据复用、指令依赖和等待时间，需要对照实际耗时。

下一篇：[存储与数据访问](memory.md)。
