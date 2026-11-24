# 同步与异步：先明确在等谁

**发出任务、任务开始、任务完成，是三个不同时间点。**

![原理图：05-synchronization，第 1 幅](figures/05-synchronization-01.svg)

[图源](figures/05-synchronization-01.mmd)

原理示意。下面用[向量相加](../../kernels/basics/vector_add/vector_add.cu)把这四步落到具体数组上：`x[i] = i`，`z[i] = 0.5f`，主机数组 `y` 的初值是 0。设备上的 `dy` 和主机上的 `y` 是两块内存。

```cpp
gkl_add(dx, dz, dy, n, nullptr, 0);   // 启动已提交，主机 y 仍是 0, 0, 0, ...
cudaDeviceSynchronize();               // 返回时，设备上的 dy 已经写完
cudaMemcpy(y, dy, bytes, cudaMemcpyDeviceToHost);
// 这里 y[0]、y[1]、y[2] 才是 0.5、1.5、2.5
```

`gkl_add` 里的 `<<<...>>>` 返回后，主机会接着执行后面的 C++。计时终点放在这次同步返回之后，测到的时间才包含这批加法做完。`CUDA_LAUNCH_BLOCKING=1` 会让启动调用本身等到 kernel 结束，计时口径就变了。只量 GPU 上的一段时间时，用下一篇的 CUDA event。[NVIDIA 异步执行](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)

## 三种等待别混淆

| 范围 | 典型方式 | 解决的问题 |
| --- | --- | --- |
| 一个线程块 | `__syncthreads()` | 等块内线程把共享数据准备好 |
| 同一 GPU 的任务队列 | stream 顺序、event 依赖 | 后一个操作等待需要的前一个操作 |
| CPU 等待 GPU | `cudaStreamSynchronize` 等 | CPU 确认 GPU 工作已完成 |

### 同一条队列里，后一步看见前一步

原理示意。这三步都提交到 `stream`：先把主机数组拷进设备，再做加法，再把 `dy` 拷回 `y`。

```cpp
cudaMemcpyAsync(dx, x, bytes, cudaMemcpyHostToDevice, stream);
add<<<blocks, 256, 0, stream>>>(dx, dz, dy, n);
cudaMemcpyAsync(y, dy, bytes, cudaMemcpyDeviceToHost, stream);
cudaStreamSynchronize(stream);   // 返回后，主机 y 里是这次加法的结果
```

队列保证 kernel 写完 `dy` 之后才开始往主机拷。`cudaStreamSynchronize` 返回，表示这三步都已完成。`y` 若是普通页内存，Device→Host 的异步拷贝仍可能让 CPU 停到拷贝结束。

第二条队列要读 `dy` 时，依赖写成 event。`scale` 表示把 `dy` 的每个元素乘 2：

```cpp
add<<<blocks, 256, 0, stream_a>>>(dx, dz, dy, n);   // 写 dy
cudaEventRecord(done, stream_a);
cudaStreamWaitEvent(stream_b, done, 0);             // stream_b 等到这条加法结束
scale<<<blocks, 256, 0, stream_b>>>(dy, n);         // 再读 dy
```

没有这个 event 时，`stream_b` 可能在 `dy` 还是旧值时就开始读。两条队列没有数据依赖时可以重叠，运行时仍可能把它们排成一前一后。空指针是默认 stream；实验传入明确的 stream，并用 event 写下跨 stream 的依赖，不用默认 stream 的隐含等待来解释结果。[NVIDIA 异步执行](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)

## 块内共享数据的正确顺序

```text
原理示意：共享缓冲区被重复使用时

各线程写自己的位置 → 块内等待 → 读取别人写的数据
                                      ↓
下一轮覆盖同一缓冲区 ← 块内等待所有读取完成
```

下面把块缩成 4 个线程，只走[前缀和](../../kernels/operators/classic/classic.cu) `scan_small` 的第一轮。输入是 `[1, 2, 3, 4]`，共享数组初值全是 0，`t` 是 `threadIdx.x`：

```cpp
__shared__ float tile[4];
tile[t] = x[t];                              // 四个线程分别写入 1, 2, 3, 4
__syncthreads();
float previous = t >= 1 ? tile[t - 1] : 0;   // 邻居应是 0, 1, 2, 3
__syncthreads();                             // 都读完，再改 tile
tile[t] += previous;                         // 变成 1, 3, 5, 7
__syncthreads();
```

第一次屏障之前，线程 0 读 `tile[3]` 时，可能还看不见线程 3 的写入，读到的仍是初值 0。屏障之后，四个格子是 1、2、3、4，线程 2 从 `tile[1]` 读到 2。

中间的屏障保证这一轮读到的是旧值。线程 1 若已经把 `tile[1]` 改成 3，线程 2 再去读就会拿到 3，加出来也不再是 5。这一轮结束前再等一次，下一轮才从 `[1, 3, 5, 7]` 接着算；同样先读后写，得到 `[1, 3, 6, 10]`。

仓库里的块有 256 个线程。有效长度 `d = 3` 时，线程 3 到 255 也要走到屏障，并在自己的格子写入 0：

```cpp
tile[t] = t < d ? x[t] : 0.0f;   // 线程 0、1、2 写入输入，其余写入 0
__syncthreads();                 // 256 个线程都到达
```

屏障放在 `if (t < d)` 里面时，线程 3 到 255 到不了，这一块的同步就立不住。`scan_small` 就是先按是否越界写入，再让整个块一起过屏障。`__syncthreads()` 只集合当前这一个块。[NVIDIA 线程同步说明](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)

[`block_sum`](../../common/cuda_helpers.cuh) 也是这个等待：256 个线程分成 8 个 warp，每个 warp 的 0 号线程把部分和写入 `partials[warp]`，屏障之后 0 号 warp 的前 8 个线程才读这 8 个数。

## 同时写一个结果

`sum` 初值是 0。线程 A 要加 1，线程 B 要加 2。普通的 `sum += x` 会先读后写：

| 实际顺序 | 最后的 sum |
| --- | --- |
| 两边都读到 0，A 写回 1，B 再写回 2 | 2 |
| 两边都读到 0，B 写回 2，A 再写回 1 | 1 |

两种顺序里，后写入的数留下，先写入的数被盖掉。`atomicAdd(&sum, 1)` 和 `atomicAdd(&sum, 2)` 让这个地址上的一次更新做完再做下一次，结果是 3。块内其他线程要读这个总和时，仍然先让所有 `atomicAdd` 做完，再过 `__syncthreads()`。很多次浮点 `atomicAdd` 谁先完成，会改变舍入；比较方法见[浮点数与误差](04-floating-point.md)。

## 如何排查

```cpp
add<<<blocks, 256, 0, stream>>>(dx, dz, dy, n);
cudaError_t launch = cudaGetLastError();           // 块大小、共享内存等启动参数是否被接受
cudaError_t done = cudaStreamSynchronize(stream);  // 执行过程中的错误在同步时返回
```

`gkl_add` 的返回值是前一种检查。独立示例在拷回主机之前调用 `cudaDeviceSynchronize()`，是后一种。Compute Sanitizer 的 `memcheck` 用于内存访问问题，`racecheck` 用于共享内存竞争，`synccheck` 用于同步用法；某项检查通过不等于数学结果正确。[Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)

## 自测

1. `gkl_add` 刚返回时，主机上的 `y[0]` 是 `0.5` 吗？
2. 四个线程把 `1, 2, 3, 4` 写入 `tile` 后，线程 0 在屏障前读 `tile[3]`，可能读到什么？
3. 256 个线程、有效长度 3，把 `__syncthreads()` 放进 `if (t < 3)` 时，谁到不了屏障？
4. `sum` 从 0 开始，两个线程用普通 `+=` 分别加 1 和 2，可能得到什么？换成 `atomicAdd` 呢？

<details>
<summary>参考答案</summary>

1. 还不是。主机 `y` 仍是初值 0；同步返回并把 `dy` 拷回之后，`y[0]` 才是 `0.5`。
2. 可能仍是初值 0。屏障之后读到的才保证是线程 3 写入的 4。
3. 线程 3 到 255。屏障要放在整个块都会执行到的位置，越界线程写入 0 后再一起到达。
4. 可能得到 1 或 2。两次 `atomicAdd` 都完成后是 3；其他线程读取前还要再做一次块内同步。

</details>

下一篇：[性能判断](../methodology/performance-basics.md)。
