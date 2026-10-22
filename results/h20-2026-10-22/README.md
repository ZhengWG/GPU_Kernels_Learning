# H20 实测记录：2026-10-22

本目录保存课程首次实际 GPU 验证。环境、命令、原始样本与结论一起提交；没有将 CPU 教学检查计为 CUDA 验证。

![实际测量概览](figures/overview.svg)

[读图与报告分析](../../docs/methodology/h20-worked-profile.md)解释各面板、库基线和测量口径。[绘图输入摘要](figures/overview.json)对应四份原始 JSON，误差线为最小/最大值。

## 环境与资源

| 项目 | 本次记录 |
| --- | --- |
| GPU | NVIDIA H20，计算能力 9.0，78 SM |
| 设备 UUID | GPU-d4dfec14-42a9-c995-53c7-2348fa6009b1 |
| 设备内存 | CUDA 查询 102,096,961,536 字节；nvidia-smi 显示 97,871 MiB |
| context / namespace | default / aicloud |
| 节点 | gpulingjun010013003163.et117，10.13.3.163 |
| Model / ModelDeployStrategy | debug-pengyu-kernels-1022 |
| Pod / 容器 | debug-pengyu-kernels-1022-4054-default-0 / main |
| 资源模式 | borrow，1 张 GPU；card-num=0，nvidia.com/H20=0，按 UUID 限制可见设备 |
| CPU / 内存 / 临时磁盘 | 8 核 / 32 GiB / 30 GiB |
| 镜像 | acr-sh-ant-registry-vpc.cn-shanghai.cr.aliyuncs.com/sglang/deepep-base:2d840b26-20261008145719 |
| 实际镜像摘要 | sha256:3d76f74bb16d0b385530c59dc3a757c2df01b31021f60f270d90726cc541bd65 |
| 创建后的状态 | 0/1 Running，exec 成功；sleep 模式没有提供业务健康端点 |

创建前从节点 Pod 环境变量中核对固定 UUID 借卡配置，并检查设备显存和计算进程。所选卡为 4 MiB、无计算进程；见[环境快照](environment.json)。同节点其他卡有任务，调度账面不能代表实际可用卡数。实验不承诺长期独占；计时期间未人为锁定频率或修改功率限制。

软件和实际设备参数由 [probe_gpu.py](../../tools/probe_gpu.py) 与 CUDA Runtime 查询取得。快照分别记录 Toolkit、PyTorch CUDA 构建版本和驱动，不能只凭其中一个数字判断兼容性。

## 首批实验与命令

工作目录为 `/workspace/GPU_Kernels_Learning`。代码从本地传入本次 Pod 的独立 emptyDir；未写参考 Pod、他人模型目录或共享 NAS。

```bash
python3 tools/probe_gpu.py --output results/h20-2026-10-22/environment.json
python3 tools/check_gpu.py --suite basics --output-dir results/h20-2026-10-22
cmake -S . -B build/cmake -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake -j4
./build/cmake/vector_add 1000
compute-sanitizer --tool memcheck --error-exitcode 1 ./build/cmake/vector_add 1048583
GKL_BASE_COMMIT=fe78368 python3 -m kernels.basics.vector_add.benchmark --output results/h20-2026-10-22/vector_add.json
```

- [vector_add.json](vector_add.json)：7 轮原始计时、A/A 对照、输入尺寸、精度、代码基础提交和逐文件 SHA-256。
- [build-vector.txt](build-vector.txt)：CMake 编译记录。
- [vector-memcheck.txt](vector-memcheck.txt)：百万元素尾部检查，0 个内存错误。

基础提交号标识一次运行的开发起点；尚未提交的实际实现由 JSON 中的源码摘要标识。首次分批开发从 3a04252 开始，最终四份基准以 fe78368 为基础重新运行，过滤传输中的隐藏归档元数据，28 项源码摘要全部与最终实验文件相符。历史各次结果保留在对应 Git 提交中，不把提交名代替实际源码版本。

## 第二批：经典算子

```bash
python3 tools/check_gpu.py --suite classic --output-dir results/h20-2026-10-22
python3 tools/check_gpu.py --suite classic --sanitizer memcheck --output-dir results/h20-2026-10-22
python3 tools/check_gpu.py --suite classic --sanitizer racecheck --output-dir results/h20-2026-10-22
python3 tools/check_gpu.py --suite classic --sanitizer synccheck --output-dir results/h20-2026-10-22
GKL_BASE_COMMIT=fe78368 python3 -m kernels.operators.classic.benchmark --output results/h20-2026-10-22/classic.json
```

54 个测试通过，三种 Sanitizer 均无错误或竞争报告。各次命令、退出码和输出分别存于 `classic-pytest`、`classic-memcheck`、`classic-racecheck`、`classic-synccheck` 的 JSON/TXT 文件；[classic.json](classic.json) 保存完整计时。[实验说明](../../kernels/operators/classic/README.md)解释支持范围、参考精度和各版本的取舍。

## 第三批：GEMM

第三批 [GEMM](../../kernels/gemm/stages/README.md)：51 个测试通过，三种 Sanitizer 无错误或竞争。`gemm-pytest`、`gemm-memcheck`、`gemm-racecheck`、`gemm-synccheck` 的 JSON/TXT 记录检查命令与结果；[gemm.json](gemm.json)记录五版实测，FP32/FP16 分组对照。复现命令为：

```bash
python3 tools/check_gpu.py --suite gemm --output-dir results/h20-2026-10-22
python3 tools/check_gpu.py --suite gemm --sanitizer memcheck --output-dir results/h20-2026-10-22
python3 tools/check_gpu.py --suite gemm --sanitizer racecheck --output-dir results/h20-2026-10-22
python3 tools/check_gpu.py --suite gemm --sanitizer synccheck --output-dir results/h20-2026-10-22
GKL_BASE_COMMIT=fe78368 python3 -m kernels.gemm.stages.benchmark --output results/h20-2026-10-22/gemm.json
nvcc -std=c++17 -O3 -lineinfo -arch=sm_90 -I . -c kernels/gemm/stages/gemm.cu --ptxas-options=-v -o build/gemm-resources.o
cuobjdump --dump-sass build/gemm-resources.o
```

[gemm-resources.txt](gemm-resources.txt)和[gemm-instructions.json](gemm-instructions.json)分别保存资源报告和反汇编摘要。

## 第四批：Attention 前向

```bash
python3 tools/check_gpu.py --suite attention --output-dir results/h20-2026-10-22
python3 tools/check_gpu.py --suite attention --sanitizer memcheck --output-dir results/h20-2026-10-22
python3 tools/check_gpu.py --suite attention --sanitizer racecheck --output-dir results/h20-2026-10-22
python3 tools/check_gpu.py --suite attention --sanitizer synccheck --output-dir results/h20-2026-10-22
GKL_BASE_COMMIT=fe78368 python3 -m kernels.attention.forward.benchmark --output results/h20-2026-10-22/attention.json
python3 tools/profile_sdpa.py --output results/h20-2026-10-22/sdpa-dispatch.json
```

94 个测试及三种 Sanitizer 通过，对应 `attention-pytest`、`attention-memcheck`、`attention-racecheck`、`attention-synccheck` 的 JSON/TXT 文件。[attention.json](attention.json)保存 FP32/FP16 的分步、online、tiled 与 SDPA 比较；[sdpa-dispatch.json](sdpa-dispatch.json)确认本次库后端为 efficient 或 cuDNN，而非直接宣称上游 FlashAttention 已复现。支持范围和退步分析见[实验说明](../../kernels/attention/forward/README.md)。

## 如何解释时间

CUDA Graph 在计时前捕获并预留所需输出/工作空间。CUDA Events 测量重放中的设备工作，除以调用次数，排除编译、分配、主机传输和 Python 提交。每图 32 次调用、每轮 10 次重放、7 轮交错执行各版本；所有样本与极值保留在 JSON 中。普通 Python 调用的端到端开销需要另外测量。

重复数据可能命中缓存，逻辑流量除以时间不等于 HBM 实际带宽。Nsight 采集与正常计时分开；本次数据适用于记录的设备、输入与软件配置，不能当作整个型号的普遍性能保证。

## 实际分析工具记录

```bash
ncu --kernel-name regex:add_direct --launch-count 1 --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__warps_active.avg.pct_of_peak_sustained_active --page raw --csv --log-file results/h20-2026-10-22/vector-ncu.csv ./build/cmake/vector_add 16777216
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true -o results/local/vector_add ./build/cmake/vector_add 1048583
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum --format csv results/local/vector_add.nsys-rep
```

[Nsight Compute CSV](vector-ncu.csv)保存 16,777,216 元素 direct kernel 的实际计数器；[Nsight Systems 输出](vector-nsys.txt)保存百万元素独立程序的 kernel 与主机传输统计。后者单次 kernel 为 5.056 微秒，两次 H2D 合计约 707.714 微秒，一次 D2H 约 287.649 微秒，说明只报告 kernel 时间会漏掉大量传输成本。它包含分析器影响、一次调用和不同缓存条件，不用于替代预热后的 CUDA Graph 基准。

## 资源清理

仅本次创建的对象可使用以下命令清理，mds 为集群级对象：

```bash
kubectl --request-timeout=60s -n aicloud delete model debug-pengyu-kernels-1022
kubectl --request-timeout=60s delete mds debug-pengyu-kernels-1022
kubectl --request-timeout=60s -n aicloud get pods -l model.infernex.io/modeldeploystrategy=debug-pengyu-kernels-1022
```

结束前的[环境快照](environment-after.json)确认所选卡回到 4 MiB、无计算进程。四组汇总运行共 220 个测试通过，见[汇总日志](all-pytest.txt)和[执行命令](all-pytest.json)；vector add 的完整 21 项测试另经 [memcheck](basics-memcheck.txt)，覆盖两个版本而不限于 C++ 示例的 direct。

本次 Model、ModelDeployStrategy 和 Pod 已清理，回查匹配 Pod 数为 0。[执行与清理记录](execution.json)保存对象 UID、实际命令、退出码和完成时间；删除前逐一确认 UID 与本次创建的资源一致。
