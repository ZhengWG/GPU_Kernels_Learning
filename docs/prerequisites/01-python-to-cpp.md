# 从 Python 到 C++：先学能看懂 kernel 的部分

**算法可以不变，先把类型、内存和执行位置写清楚。**

## 同一个循环

Python 中，假设 `a`、`b` 是等长列表，`c` 已分配：

```python
for i in range(n):
    c[i] = a[i] + b[i]
```

C++ 中，假设三个指针都指向至少 `n` 个有效的 `float` 元素：

```cpp
for (int i = 0; i < n; ++i) {
    c[i] = a[i] + b[i];
}
```

| 写法 | 白话解释 |
| --- | --- |
| `int i = 0` | 建立整数变量，初值为 0 |
| `float x` | 单精度浮点数；不是 Python 默认浮点精度 |
| `++i` | `i` 增加 1 |
| `{ ... }` | 用大括号围住代码范围 |
| `;` | 结束一条语句 |
| `const float* a` | 通过这个指针读取浮点数，不能通过它修改元素 |

## 指针记录位置，不记录长度

```text
原理示意：每格一个 float

指针 a ──→ [ 2.0 ][ 4.0 ][ 6.0 ][ 8.0 ]
元素索引       0      1      2      3
字节偏移       0      4      8     12

a + 2 指向第三格，*(a + 2) 与 a[2] 表示同一个元素。
```

`float*` 是指针类型，`*p` 是读取指针所指的值，`&x` 是取得变量 `x` 的地址。指针本身不告诉你可以读取多少个元素，因此函数通常还需要 `n`。越界访问不像 Python 列表那样保证给出清晰的索引异常。

`sizeof(float)` 给出一个元素的字节数；分配 `n` 个元素需要 `n * sizeof(float)`。`sizeof(a)` 若作用于指针，只得到指针本身的大小。

还要追问地址属于哪里：普通 CPU 代码不能把 `cudaMalloc` 得到的设备指针当作普通 CPU 数组直接读取。统一内存等其他分配方式后续再学。

## 把循环分给线程

下面只展示 kernel 和启动方式，不是完整程序：

```cpp
__global__ void add(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// a、b、c 必须已经指向设备上的有效内存；此例只讨论小尺寸输入。
// n == 0 时跳过启动。
if (n > 0) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    add<<<blocks, threads>>>(a, b, c, n);
}
```

`__global__` 表示这份函数在 GPU 上执行；这里由主机启动。`<<<blocks, threads>>>` 的第一个数是块的个数，第二个数是每块线程数。每个线程都跑同一份函数体，通过内置变量取得自己的位置，不用把编号写进参数：

| 变量 | 白话 |
| --- | --- |
| `blockIdx.x` | 当前线程在第几块，从 0 计 |
| `blockDim.x` | 每块有多少线程，等于上面的 `threads` |
| `threadIdx.x` | 当前线程在块内的编号，从 0 计到 `blockDim.x - 1` |

同一块内的线程有相同的 `blockIdx.x`，各自的 `threadIdx.x` 不同。下一块的 `threadIdx.x` 又从 0 开始；本次启动中各块的 `blockDim.x` 相同。

因此 `i = blockIdx.x * blockDim.x + threadIdx.x`：先跳过前面整块占掉的下标，再加上自己在块里的位置，得到要处理的元素。`.x` 取第一维；这次启动只设置了这一维。

```text
原理示意：10 个元素，每块 4 个线程，公式与上文相同

块 0：i = 0×4 + threadIdx.x → 0, 1, 2, 3
块 1：i = 1×4 + threadIdx.x → 4, 5, 6, 7
块 2：i = 2×4 + threadIdx.x → 8, 9, 10, 11
10 和 11 不小于 n，这两个线程不读写。
```

`(n + threads - 1) / threads` 是整数除法做的向上取整。10 个元素、每块 4 线程得到 3 块，一共 12 个线程；最后一块多出来的线程用 `i < n` 跳过。启动那一行返回时，kernel 通常还没算完。语法与执行规则见 [NVIDIA CUDA C++ 入门](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/intro-to-cuda-cpp.html)。

这里的 `int` 例子限定小尺寸。输入变大时，也要检查编号乘法、向上取整和 stride 乘法的中间结果能否装下；只把最后接收结果的变量换成 64 位还不够。[Triton Softmax 的大偏移回归](../../kernels/operators/triton_softmax/README.md)展示了仅 51 个逻辑元素也会超出 32 位寻址范围的实际例子。

## 暂时只认识这些进阶写法

| 写法 | 何时学 | 用途 |
| --- | --- | --- |
| `__device__` | 抽取 GPU 辅助函数时 | 供 GPU 代码调用 |
| `__shared__` | 线程交换数据时 | 声明块内共享存储 |
| `template<int TILE>` | 分块 GEMM 时 | 编译时选择分块大小 |
| `constexpr` | 需要编译期常量时 | 让编译器提前知道某个值 |

## 自测

1. 四个 `float` 占多少字节？`a[4]` 是否有效？
2. `n = 1000`、每块 256 个线程，需要几个块？为什么还需要 `i < n`？
3. 块 0 和块 1 能否都有 `threadIdx.x == 5` 的线程？它们如何区别自己负责的元素？

<details>
<summary>参考答案</summary>

1. 16 字节；四元素数组的有效索引是 0 到 3。
2. 四个块，共 1024 个线程；最后 24 个线程不能访问数组。
3. 可以。各块的块内编号从 0 重复计数，公式还要乘上不同的 `blockIdx.x`，两者的全局元素编号不同。

</details>

下一篇：[张量与内存布局](02-tensors-and-layout.md)。
