# H20 第二批实测：2026-10-23

GPU 为 NVIDIA H20，SM90、78 SM；CUDA 13.0.48、驱动 570.124.06、Python 3.12.3、PyTorch 2.14.1+cu130。与[首批](../h20-2026-10-22/README.md)使用相同镜像摘要，但重新检查空闲卡、创建临时 Pod 和查询环境。B 系列本轮跳过。

运行在 kubectl context `default`、namespace `aicloud`、节点 `gpulingjun010013003163.et117`。只借用 UUID `GPU-d4dfec14-42a9-c995-53c7-2348fa6009b1`，两条 visible-device env 均限定此 UUID，调度 GPU 数量为 0；借卡模式不代表通过调度器独占。开始时该卡 4 MiB、无计算进程，其他卡上的业务保持运行。未锁频/功率，结果仅适用于记录的输入与设备条件。

资源名、UID、镜像摘要与已完成的清理状态见 [execution.json](execution.json)，初始环境见 [environment.json](environment.json)，结束快照见 [environment-after.json](environment-after.json)。只删除本次创建且核对 UID 的 Model/mds，并回查两者及 Pod 均不存在。

## 最终回归与上游复现

`all-pytest.txt` 与同名 JSON 记录最终回归：**311 passed**。其中第二批新增 91 个测试，七组实验的基准和正确性范围分别声明。

[上游分析](../../case_studies/h20-reproduction.md)与[独立构建命令](../../environments/upstream-h20/README.md)对应下列证据：

| 文件 | 内容 |
| --- | --- |
| deepgemm-build-initial.txt / deepgemm-deps.txt / deepgemm-build.txt | 缺少 libdw 头文件的初次失败、安装依赖、成功源码构建 |
| deepgemm-build.json / flash3-build.json / flash3-build.txt | 构建命令、flags、commit 与退出码 |
| deepgemm.json / deepgemm-run.txt | 4 组 FP8/BF16 NT，独立精度参考、源码/二进制 hash、编译加载日志与 7 轮计时 |
| flash3.json / flash3-run.txt | 8 组 FP16/BF16 前向，含 Decode 1/16 分片与 SDPA 对照 |
| deepgemm-instructions.json | 进程退出后读取完整 JIT cache，TMA/WGMMA/mbarrier 静态位置及 PTX/CUBIN 摘要 |
| deepgemm-memcheck.* / flash3-memcheck.* / upstream-checks.json | 上游各组独立正确性检查、memcheck 0 errors、命令与退出码 |

两套上游环境通过 `PYTHONPATH` 指向各自 `pip --target` 目录；没有修改预装 PyTorch 或替换基础镜像中的包。上游共 12 组输入的检查不计入 311 个 pytest，也不代表通过全部上游测试。

## Triton Softmax

[实验说明](../../kernels/operators/triton_softmax/README.md)，34 个 GPU 测试，三种 Sanitizer 均为 0 错误，racecheck 为 0 warnings。`triton-softmax-{pytest,memcheck,racecheck,synccheck}` 保存命令与日志；[`triton-softmax.json`](triton-softmax.json) 保存 12 组形状/dtype/stride 的完整计时、容差与源码 hash。

## GEMM 调度

[实验说明](../../kernels/gemm/scheduling/README.md)，21 个 GPU 测试，三种 Sanitizer 均为 0 错误，racecheck 为 0 warnings。`gemm-scheduling-{pytest,memcheck,racecheck,synccheck}` 保存命令与日志；[`gemm-scheduling.json`](gemm-scheduling.json) 保存各策略的全部计时与源码 hash。复现入口为 `tools/check_gpu.py --suite gemm-scheduling` 和 `python3 -m kernels.gemm.scheduling.benchmark --output results/local/gemm-scheduling.json`。

## Attention

[实验说明与复现命令](../../kernels/attention/advanced/README.md)。36 个 GPU 测试对照独立 FP64 reference，覆盖手写反向、显式 dropout、GQA、causal、packed/paged KV 和 split-KV。原始日志 `attention-advanced-{pytest,memcheck,racecheck,synccheck}.txt` 及同名 JSON 记录命令、UTC 和退出码。三种 Sanitizer 均为 0 错误，racecheck 为 0 warnings。cuBLAS 首次反向提示创建 primary context，是参考计算的初始化提示，保留在日志中。

[`attention-advanced.json`](attention-advanced.json) 保存每组全部 7 个样本、代码 SHA256、基准命令与基线范围。base commit 是该次运行前已有的提交，未提交源码以逐文件 hash 精确绑定。不要把 composed autograd 基线当作融合 SDPA backward。

```bash
python3 tools/probe_gpu.py --output results/local/environment.json
python3 tools/check_gpu.py --suite attention-advanced --output-dir results/local
python3 tools/check_gpu.py --suite attention-advanced --sanitizer memcheck --output-dir results/local
python3 tools/check_gpu.py --suite attention-advanced --sanitizer racecheck --output-dir results/local
python3 tools/check_gpu.py --suite attention-advanced --sanitizer synccheck --output-dir results/local
GKL_BASE_COMMIT=$(git rev-parse HEAD) python3 -m kernels.attention.advanced.benchmark --output results/local/attention-advanced.json
```
